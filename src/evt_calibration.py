"""EVT 后处理校准：类条件经验分布 + Weibull 尾部（复用已有 checkpoint，不重训）。

方法定位
--------
这是**后处理校准**，不是严格复现 OpenMax，也不是新方法：在冻结的编码器与
原型上，为每个已知类建立"到本类原型的距离"的一维分布模型，并用
``s(x) = 1 - max_c r_c(x)`` 作为未知分数。

距离约定
--------
全流程使用**欧氏距离** ``d = ||z - mu_c||_2``（不是平方欧氏距离），
``z`` 与 ``mu_c`` 均为 L2 归一化向量，因此 ``d in [0, 2]``。
距离用逐元素相减再平方求和计算，不走 ``torch.cdist`` 的矩阵乘法路径；
并在随机子集上用 FP64 复核。

尾部模型
--------
对类 c 的训练距离取上尾（默认最高 10%，且至少 ``min_tail_samples`` 条），
设阈值 u 为尾部分界，``y = d - u > 0`` 拟合两参数 Weibull（``floc=0``）：

    S_tail(d) = exp( -((d - u) / scale) ** shape ),  d > u
    S(d)      = (n_tail / n) * S_tail(d),            d > u
    S(d)      = #{D > d} / n,                        d <= u

在 d = u 处两支相等（均等于 n_tail/n），因此分布连续；这避免了"把尾
部拟合的 CDF 当成整类 CDF"的错误。拟合失败（样本不足、尾部取值退化、
不收敛、参数非有限）时回退到经验分布，并在诊断表中写明原因。

分数
----
``r_c(x) = S_c(d_c(x))`` 是"与类 c 距离分布兼容"的分数，取值 (0, 1]，
距离越大 r 越小；它不是后验概率，也没有有限样本 p-value 保证。
未知分数 ``s(x) = 1 - max_c r_c(x)``，越大越可能未知；阈值只用已知验证集
的 95% 分位，严格大于阈值才拒判。

用法
----
    python evt_calibration.py --dataset CICIDS2018 \
        --data-dir /root/autodl-tmp/PGE-ProtoNet/data/raw \
        --protocol A --split-strategy group --group-time-bin-seconds 30 \
        --seeds 42 --device cuda --batch-size 4096 --no-figures
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from cli_common import add_common_arguments, build_config_and_paths
from dataset import CICIDSDataModule
from engine import load_checkpoint, save_json
from model import PGEMiTAProtoNet
from utils import configure_console_utf8, configure_logger, resolve_device, seed_everything

SCORERS = ("raw_distance", "empirical", "weibull")


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EVTConfig:
    """尾部拟合的预设参数；不得根据未知测试结果调整。"""

    tail_fraction: float = 0.10
    min_tail_samples: int = 200
    min_tail_unique: int = 20
    weibull_floc: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < self.tail_fraction < 1.0):
            raise ValueError("tail_fraction 必须位于 (0,1)。")
        if self.min_tail_samples < 10:
            raise ValueError("min_tail_samples 至少为 10。")
        if self.min_tail_unique < 2:
            raise ValueError("min_tail_unique 至少为 2。")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tail_fraction": self.tail_fraction,
            "min_tail_samples": self.min_tail_samples,
            "min_tail_unique": self.min_tail_unique,
            "weibull_floc": self.weibull_floc,
            "distance": "euclidean_l2_normalized_embeddings",
            "fit_scope": "conditional_tail_above_threshold_u",
        }


# ---------------------------------------------------------------------------
# 校准器
# ---------------------------------------------------------------------------


@dataclass
class EmpiricalCalibrator:
    """类条件经验生存函数 S(d) = #{D > d} / n。"""

    unique: np.ndarray
    survival: np.ndarray
    n: int
    class_index: int = -1

    def survival_at(self, distances: np.ndarray) -> np.ndarray:
        d = np.asarray(distances, dtype=np.float64)
        idx = np.searchsorted(self.unique, d, side="right") - 1
        out = np.ones_like(d, dtype=np.float64)
        valid = idx >= 0
        if np.any(valid):
            out[valid] = self.survival[idx[valid]]
        return out


@dataclass
class WeibullTailCalibrator:
    """经验主体 + 条件 Weibull 尾部，保证在阈值处连续。"""

    empirical: EmpiricalCalibrator
    threshold: float
    n_tail: int
    shape: float
    scale: float

    def survival_at(self, distances: np.ndarray) -> np.ndarray:
        d = np.asarray(distances, dtype=np.float64)
        out = self.empirical.survival_at(d)
        tail = d > self.threshold
        if np.any(tail):
            z = (d[tail] - self.threshold) / self.scale
            with np.errstate(over="ignore", invalid="ignore"):
                exponent = np.power(z, self.shape)
            exponent = np.clip(exponent, 0.0, 709.0)
            out[tail] = (self.n_tail / self.empirical.n) * np.exp(-exponent)
        return out


@dataclass
class ClassCalibration:
    class_index: int
    empirical: EmpiricalCalibrator
    weibull: WeibullTailCalibrator | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def fit_empirical(distances: np.ndarray, class_index: int = -1) -> EmpiricalCalibrator:
    d = np.sort(np.asarray(distances, dtype=np.float64).reshape(-1))
    if d.size == 0:
        raise ValueError("距离数组为空，无法拟合经验分布。")
    if not np.isfinite(d).all():
        raise ValueError("距离数组包含 NaN/Inf。")
    unique, counts = np.unique(d, return_counts=True)
    cumulative = np.cumsum(counts)
    survival = (d.size - cumulative) / float(d.size)
    return EmpiricalCalibrator(
        unique=np.asarray(unique, dtype=np.float64),
        survival=np.asarray(survival, dtype=np.float64),
        n=int(d.size),
        class_index=int(class_index),
    )


def fit_weibull_tail(
    distances: np.ndarray, config: EVTConfig, class_index: int = -1
) -> ClassCalibration:
    """拟合条件尾部；任何失败都回退到经验分布并记录原因。"""

    d = np.sort(np.asarray(distances, dtype=np.float64).reshape(-1))
    empirical = fit_empirical(d, class_index)
    diagnostics: dict[str, Any] = {
        "class_index": int(class_index),
        "n_train": int(d.size),
        "status": "fallback",
        "fallback_reason": "",
        "threshold_u": float("nan"),
        "n_tail": 0,
        "n_tail_unique": 0,
        "shape": float("nan"),
        "scale": float("nan"),
        "loglik": float("nan"),
        "ks_tail": float("nan"),
    }

    if d.size < max(config.min_tail_samples * 2, 50):
        diagnostics["fallback_reason"] = "insufficient_samples"
        return ClassCalibration(int(class_index), empirical, None, diagnostics)

    target = max(config.min_tail_samples, int(math.ceil(d.size * config.tail_fraction)))
    target = min(target, d.size - 1)
    unique = empirical.unique
    above = d.size - np.searchsorted(d, unique, side="right")
    eligible = above >= config.min_tail_samples
    if not np.any(eligible):
        diagnostics["fallback_reason"] = "tail_below_min_samples"
        return ClassCalibration(int(class_index), empirical, None, diagnostics)
    gap = np.abs(above[eligible] - target)
    chosen = np.flatnonzero(eligible)[int(np.argmin(gap))]
    threshold = float(unique[chosen])
    n_tail = int(above[chosen])
    tail = d[d > threshold] - threshold
    n_tail_unique = int(np.unique(tail).size)

    diagnostics.update(
        threshold_u=threshold,
        n_tail=n_tail,
        n_tail_unique=n_tail_unique,
    )
    if n_tail < config.min_tail_samples:
        diagnostics["fallback_reason"] = "tail_below_min_samples"
        return ClassCalibration(int(class_index), empirical, None, diagnostics)
    if n_tail_unique < config.min_tail_unique:
        diagnostics["fallback_reason"] = "tail_degenerate_ties"
        return ClassCalibration(int(class_index), empirical, None, diagnostics)
    if not np.all(tail > 0):
        diagnostics["fallback_reason"] = "non_positive_exceedance"
        return ClassCalibration(int(class_index), empirical, None, diagnostics)

    try:
        shape, _loc, scale = stats.weibull_min.fit(
            tail, floc=config.weibull_floc
        )
    except Exception as exc:  # noqa: BLE001 - 拟合失败必须回退而不是中断
        diagnostics["fallback_reason"] = f"fit_failed:{type(exc).__name__}"
        return ClassCalibration(int(class_index), empirical, None, diagnostics)

    if not (np.isfinite(shape) and np.isfinite(scale)) or shape <= 0 or scale <= 0:
        diagnostics["fallback_reason"] = "non_finite_or_non_positive_parameters"
        return ClassCalibration(int(class_index), empirical, None, diagnostics)

    loglik = float(np.sum(stats.weibull_min.logpdf(tail, shape, loc=0.0, scale=scale)))
    ks = float(stats.kstest(tail, lambda x: stats.weibull_min.cdf(x, shape, 0.0, scale)).statistic)
    if not np.isfinite(loglik):
        diagnostics["fallback_reason"] = "non_finite_loglik"
        return ClassCalibration(int(class_index), empirical, None, diagnostics)

    calibrator = WeibullTailCalibrator(
        empirical=empirical,
        threshold=threshold,
        n_tail=n_tail,
        shape=float(shape),
        scale=float(scale),
    )
    diagnostics.update(
        status="ok",
        fallback_reason="",
        shape=float(shape),
        scale=float(scale),
        loglik=loglik,
        ks_tail=ks,
    )
    return ClassCalibration(int(class_index), empirical, calibrator, diagnostics)


# ---------------------------------------------------------------------------
# 打分与指标
# ---------------------------------------------------------------------------


def compatibility_matrix(
    distances: np.ndarray,
    calibrations: Sequence[ClassCalibration],
    scorer: str,
) -> np.ndarray:
    """返回 [N,K] 的兼容性分数 r_c(x)，距离越大分数越小。"""

    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != len(calibrations):
        raise ValueError(f"距离矩阵形状 {d.shape} 与校准器数量 {len(calibrations)} 不匹配。")
    out = np.empty_like(d)
    for index, calibration in enumerate(calibrations):
        if scorer == "empirical":
            out[:, index] = calibration.empirical.survival_at(d[:, index])
        elif scorer == "weibull":
            model = calibration.weibull or calibration.empirical
            out[:, index] = model.survival_at(d[:, index])
        else:
            raise ValueError(f"未知 scorer：{scorer}")
    return out


def unknown_scores(
    distances: np.ndarray, calibrations: Sequence[ClassCalibration], scorer: str
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (未知分数, 最大兼容类别)。分数越大越可能未知。"""

    if scorer == "raw_distance":
        d = np.asarray(distances, dtype=np.float64)
        return d.min(axis=1), d.argmin(axis=1)
    compat = compatibility_matrix(distances, calibrations, scorer)
    best = compat.argmax(axis=1)
    return 1.0 - compat[np.arange(compat.shape[0]), best], best


def calibrate_threshold(known_validation_scores: np.ndarray, target_rejection: float) -> dict[str, Any]:
    """仅用已知验证集校准阈值；严格大于阈值才拒判。"""

    scores = np.asarray(known_validation_scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        raise ValueError("验证集分数为空。")
    if not np.isfinite(scores).all():
        raise ValueError("验证集分数包含 NaN/Inf。")
    if not (0.0 < target_rejection < 1.0):
        raise ValueError("target_rejection 必须位于 (0,1)。")
    threshold = float(np.quantile(scores, 1.0 - target_rejection))
    return {
        "threshold": threshold,
        "target_rejection": float(target_rejection),
        "actual_validation_rejection": float((scores > threshold).mean()),
        "validation_ties_at_threshold": int(np.sum(scores == threshold)),
        "n_validation": int(scores.size),
        "rule": "reject if score > threshold",
    }


def fast_oscr(
    known_scores: np.ndarray, known_correct: np.ndarray, unknown_scores_array: np.ndarray
) -> float:
    """O(n log n) 的 OSCR-AUC，与 eval_metrics.compute_oscr 定义一致。"""

    known = np.asarray(known_scores, dtype=np.float64).reshape(-1)
    unknown = np.asarray(unknown_scores_array, dtype=np.float64).reshape(-1)
    correct = np.asarray(known_correct, dtype=bool).reshape(-1)
    if known.size == 0 or unknown.size == 0:
        return float("nan")
    if correct.size != known.size:
        raise ValueError("known_correct 长度与 known_scores 不一致。")
    scores = np.concatenate([known, unknown])
    is_unknown = np.concatenate([np.zeros(known.size, bool), np.ones(unknown.size, bool)])
    is_correct = np.concatenate([correct, np.zeros(unknown.size, bool)])
    order = np.argsort(scores, kind="stable")
    scores, is_unknown, is_correct = scores[order], is_unknown[order], is_correct[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(scores)) + 1])
    group_unknown = np.add.reduceat(is_unknown.astype(np.int64), starts)
    group_correct = np.add.reduceat(is_correct.astype(np.int64), starts)
    fpr = np.concatenate([[0.0], np.cumsum(group_unknown) / unknown.size])
    ccr = np.concatenate([[0.0], np.cumsum(group_correct) / known.size])
    # 与 eval_metrics.compute_oscr 保持一致：同一 FPR 下取可达的最大 CCR
    # （阈值在该 FPR 内可自由选择），再对唯一 FPR 做梯形积分。
    unique_fpr, first = np.unique(fpr, return_index=True)
    envelope = np.maximum.reduceat(ccr, first)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(envelope, unique_fpr))
    return float(np.sum((unique_fpr[1:] - unique_fpr[:-1]) * (envelope[1:] + envelope[:-1]) / 2.0))


def detection_metrics(
    known_scores: np.ndarray,
    unknown_scores_array: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    known = np.asarray(known_scores, dtype=np.float64)
    unknown = np.asarray(unknown_scores_array, dtype=np.float64)
    y_true = np.concatenate([np.zeros(known.size, np.int8), np.ones(unknown.size, np.int8)])
    scores = np.concatenate([known, unknown])
    fpr, tpr, _ = roc_curve(y_true, scores, drop_intermediate=False)
    valid = fpr <= 0.05
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "tpr_at_5fpr": float(tpr[valid].max()) if valid.any() else float("nan"),
        "known_rejection_at_threshold": float((known > threshold).mean()),
        "unknown_detection_at_threshold": float((unknown > threshold).mean()),
        "known_ties_at_threshold": int(np.sum(known == threshold)),
        "unknown_ties_at_threshold": int(np.sum(unknown == threshold)),
    }


# ---------------------------------------------------------------------------
# 序列化
# ---------------------------------------------------------------------------


def save_calibrations(
    calibrations: Sequence[ClassCalibration], path: Path, config: EVTConfig
) -> None:
    payload: dict[str, np.ndarray] = {}
    meta: list[dict[str, Any]] = []
    for cal in calibrations:
        key = cal.class_index
        payload[f"unique_{key}"] = cal.empirical.unique
        payload[f"survival_{key}"] = cal.empirical.survival
        weibull = cal.weibull
        meta.append(
            {
                "class_index": int(key),
                "n": int(cal.empirical.n),
                "threshold_u": None if weibull is None else float(weibull.threshold),
                "n_tail": None if weibull is None else int(weibull.n_tail),
                "shape": None if weibull is None else float(weibull.shape),
                "scale": None if weibull is None else float(weibull.scale),
                "has_weibull": weibull is not None,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    save_json({"evt_config": config.to_dict(), "classes": meta}, path.with_suffix(".json"))


def load_calibrations(path: Path) -> list[ClassCalibration]:
    arrays = np.load(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    calibrations: list[ClassCalibration] = []
    for entry in sorted(meta["classes"], key=lambda item: item["class_index"]):
        key = entry["class_index"]
        empirical = EmpiricalCalibrator(
            unique=arrays[f"unique_{key}"],
            survival=arrays[f"survival_{key}"],
            n=int(entry["n"]),
            class_index=int(key),
        )
        weibull = None
        if entry["has_weibull"]:
            weibull = WeibullTailCalibrator(
                empirical=empirical,
                threshold=float(entry["threshold_u"]),
                n_tail=int(entry["n_tail"]),
                shape=float(entry["shape"]),
                scale=float(entry["scale"]),
            )
        calibrations.append(ClassCalibration(int(key), empirical, weibull, {}))
    return calibrations


# ---------------------------------------------------------------------------
# 距离提取
# ---------------------------------------------------------------------------


def _prototypes(model: PGEMiTAProtoNet) -> torch.Tensor:
    return model.prototype_layer.normalized_prototypes().detach().float()


def _batch_distances(embedding: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """欧氏距离，逐元素相减；返回 [B,K] float32。"""

    delta = embedding.unsqueeze(1) - prototypes.unsqueeze(0)
    return torch.sqrt(delta.square().sum(dim=-1).clamp_min(0.0))


@torch.no_grad()
def extract_distances(
    model: PGEMiTAProtoNet,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    prototypes = _prototypes(model)
    out = np.empty((features.shape[0], prototypes.shape[0]), dtype=np.float32)
    for start in range(0, features.shape[0], batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(features[start : start + batch_size]))
        batch = batch.to(device, non_blocking=True)
        outputs = model(batch, return_attention=False)
        out[start : start + batch.size(0)] = _batch_distances(
            outputs["embedding"].float(), prototypes
        ).cpu().numpy()
    return out


@torch.no_grad()
def extract_train_class_distances(
    model: PGEMiTAProtoNet,
    features: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    batch_size: int,
    num_classes: int,
) -> list[np.ndarray]:
    prototypes = _prototypes(model)
    collected: list[list[np.ndarray]] = [[] for _ in range(num_classes)]
    for start in range(0, features.shape[0], batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(features[start : start + batch_size]))
        batch = batch.to(device, non_blocking=True)
        outputs = model(batch, return_attention=False)
        distances = _batch_distances(outputs["embedding"].float(), prototypes).cpu().numpy()
        batch_labels = labels[start : start + batch.size(0)]
        own = distances[np.arange(batch.size(0)), batch_labels]
        for class_index in range(num_classes):
            mask = batch_labels == class_index
            if np.any(mask):
                collected[class_index].append(own[mask])
    return [np.concatenate(values) if values else np.empty(0) for values in collected]


def verify_distance_precision(
    model: PGEMiTAProtoNet,
    features: np.ndarray,
    device: torch.device,
    sample_size: int = 512,
    seed: int = 2026,
) -> dict[str, float]:
    """用 FP64 直接相减复核 FP32 距离，防止近零距离的相消误差。"""

    rng = np.random.default_rng(seed)
    take = rng.choice(features.shape[0], size=min(sample_size, features.shape[0]), replace=False)
    batch = torch.from_numpy(np.ascontiguousarray(features[take])).to(device)
    with torch.no_grad():
        outputs = model(batch, return_attention=False)
        embedding32 = outputs["embedding"].float()
        prototypes32 = _prototypes(model)
    distance32 = _batch_distances(embedding32, prototypes32).cpu().numpy().astype(np.float64)
    embedding64 = embedding32.double()
    prototypes64 = prototypes32.double()
    delta = embedding64.unsqueeze(1) - prototypes64.unsqueeze(0)
    distance64 = torch.sqrt(delta.square().sum(dim=-1).clamp_min(0.0)).cpu().numpy()
    abs_err = np.abs(distance32 - distance64)
    return {
        "max_abs_error": float(abs_err.max()),
        "mean_abs_error": float(abs_err.mean()),
        "max_rel_error": float((abs_err / np.maximum(distance64, 1e-12)).max()),
        "n_checked": int(take.size),
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EVT 后处理校准（经验分布 + Weibull 尾部），复用 checkpoint。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_arguments(parser)
    parser.add_argument("--checkpoints", nargs="+", default=["stage2_initialized", "model_best"])
    parser.add_argument("--tail-fraction", type=float, default=0.10)
    parser.add_argument("--min-tail-samples", type=int, default=200)
    parser.add_argument("--min-tail-unique", type=int, default=20)
    parser.add_argument("--output-tag", default="")
    return parser


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _verify_split_against_artifacts(
    prepared: Any, artifact_dir: Path, logger: Any
) -> dict[str, Any]:
    path = artifact_dir / "split_indices.npz"
    if not path.exists():
        logger.warning("未找到 split_indices.npz，仅按配置与 seed 重建划分。")
        return {"verified": False, "reason": "missing_split_indices"}
    stored = np.load(path)
    mismatches: dict[str, int] = {}
    for name, positions in prepared.split_positions.items():
        key = f"{name}_positions"
        if key not in stored:
            mismatches[name] = -1
            continue
        current = np.asarray(positions, dtype=np.int64)
        saved = np.asarray(stored[key], dtype=np.int64)
        if current.shape != saved.shape or not np.array_equal(current, saved):
            mismatches[name] = int(current.size)
    ok = not mismatches
    logger.info("划分核对：%s", "与保存索引完全一致" if ok else f"不一致 {mismatches}")
    return {"verified": ok, "mismatches": mismatches, "path": str(path)}


def _distance_stats(distances: np.ndarray) -> dict[str, float]:
    flat = np.asarray(distances, dtype=np.float64).reshape(-1)
    return {
        "min": float(flat.min()),
        "max": float(flat.max()),
        "mean": float(flat.mean()),
        "median": float(np.median(flat)),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_console_utf8()
    config, seeds, run_root = build_config_and_paths(args)
    if len(seeds) != 1:
        raise SystemExit("evt_calibration.py 一次只支持一个 seed。")
    device = resolve_device(config.device)
    seed_everything(config.seed, config.deterministic)
    batch_size = int(args.batch_size or 4096)

    out_root = Path(config.output_dir) / f"evt_calibration_{args.output_tag or _timestamp()}"
    out_root.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("pge.mita.evt", log_file=out_root / "run.log")
    evt_config = EVTConfig(
        tail_fraction=args.tail_fraction,
        min_tail_samples=args.min_tail_samples,
        min_tail_unique=args.min_tail_unique,
    )
    logger.info("EVT 后处理校准 | device=%s | batch=%d", device, batch_size)
    logger.info("EVT 配置：%s", evt_config.to_dict())
    logger.info("checkpoints：%s", args.checkpoints)
    logger.info("libMR 可用：%s", importlib.util.find_spec("libMR") is not None)

    timings: dict[str, float] = {}
    started = time.perf_counter()
    prepared = CICIDSDataModule(config, logger=logger).prepare()
    timings["data_preparation"] = time.perf_counter() - started
    logger.info(
        "数据就绪：train=%d val=%d known_test=%d unknown_test=%d (%.1fs)",
        prepared.X_train.shape[0],
        prepared.X_val.shape[0],
        prepared.X_known_test.shape[0],
        prepared.X_unknown_test.shape[0],
        timings["data_preparation"],
    )

    artifact_dir = run_root / "artifacts" / f"seed_{config.seed}"
    split_check = _verify_split_against_artifacts(prepared, artifact_dir, logger)

    known_names = list(prepared.known_classes)
    unknown_names = np.asarray(prepared.y_unknown_names, dtype=str)
    known_y = prepared.y_known_test.astype(np.int64)
    unknown_fraction = prepared.X_unknown_test.shape[0] / (
        prepared.X_unknown_test.shape[0] + prepared.X_known_test.shape[0]
    )

    comparison_rows: list[dict[str, Any]] = []
    unknown_rows: list[dict[str, Any]] = []
    known_rejection_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    checkpoint_meta: dict[str, Any] = {}

    checkpoint_dir = run_root / "checkpoints" / f"seed_{config.seed}"
    for tag in args.checkpoints:
        checkpoint_path = checkpoint_dir / f"{tag}.pt"
        logger.info("[%s] 加载 checkpoint：%s", tag, checkpoint_path)
        model = PGEMiTAProtoNet(
            group_dims=prepared.schema.group_dims,
            num_classes=prepared.num_classes,
            config=config,
        ).to(device)
        load_checkpoint(
            checkpoint_path, model, prepared, expected_known_classes=prepared.known_classes
        )
        model.eval()

        state_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

        t0 = time.perf_counter()
        precision = verify_distance_precision(model, prepared.X_train, device)
        train_distances = extract_train_class_distances(
            model, prepared.X_train, prepared.y_train.astype(np.int64),
            device, batch_size, prepared.num_classes,
        )
        timings[f"{tag}_train_embedding"] = time.perf_counter() - t0
        logger.info(
            "[%s] 训练集距离完成 %.1fs；FP64 复核 max_abs=%.3e",
            tag, timings[f"{tag}_train_embedding"], precision["max_abs_error"],
        )

        t0 = time.perf_counter()
        calibrations: list[ClassCalibration] = []
        for class_index, distances in enumerate(train_distances):
            cal = fit_weibull_tail(distances, evt_config, class_index)
            calibrations.append(cal)
            row = dict(cal.diagnostics)
            row["checkpoint"] = tag
            row["class_name"] = known_names[class_index]
            fit_rows.append(row)
            logger.info(
                "[%s] 类 %s：n=%d status=%s reason=%s u=%s n_tail=%d shape=%s scale=%s ks=%s",
                tag, known_names[class_index], row["n_train"], row["status"],
                row["fallback_reason"] or "-", f"{row['threshold_u']:.6f}"
                if np.isfinite(row["threshold_u"]) else "NaN",
                row["n_tail"],
                f"{row['shape']:.4f}" if np.isfinite(row["shape"]) else "NaN",
                f"{row['scale']:.6f}" if np.isfinite(row["scale"]) else "NaN",
                f"{row['ks_tail']:.4f}" if np.isfinite(row["ks_tail"]) else "NaN",
            )
        timings[f"{tag}_tail_fit"] = time.perf_counter() - t0

        save_calibrations(calibrations, out_root / f"calibration_{tag}.npz", evt_config)
        reloaded = load_calibrations(out_root / f"calibration_{tag}.npz")

        t0 = time.perf_counter()
        val_dist = extract_distances(model, prepared.X_val, device, batch_size)
        known_dist = extract_distances(model, prepared.X_known_test, device, batch_size)
        unknown_dist = extract_distances(model, prepared.X_unknown_test, device, batch_size)
        timings[f"{tag}_eval_embedding"] = time.perf_counter() - t0
        logger.info(
            "[%s] 验证/测试距离完成 %.1fs；known 距离统计 %s",
            tag, timings[f"{tag}_eval_embedding"], _distance_stats(known_dist),
        )

        original_pred = known_dist.argmin(axis=1)
        macro_f1 = float(f1_score(known_y, original_pred, average="macro"))
        known_correct = original_pred == known_y

        for scorer in SCORERS:
            t0 = time.perf_counter()
            val_scores, _ = unknown_scores(val_dist, calibrations, scorer)
            t1 = time.perf_counter()
            threshold_info = calibrate_threshold(val_scores, config.threshold_target)
            t2 = time.perf_counter()
            known_scores, known_compat = unknown_scores(known_dist, calibrations, scorer)
            unknown_scores_arr, _ = unknown_scores(unknown_dist, calibrations, scorer)
            t3 = time.perf_counter()

            metrics = detection_metrics(known_scores, unknown_scores_arr, threshold_info["threshold"])
            oscr = fast_oscr(known_scores, known_correct, unknown_scores_arr)
            disagreement = float((known_compat != original_pred).mean())

            comparison_rows.append(
                {
                    "checkpoint": tag,
                    "scorer": scorer,
                    "known_macro_f1": macro_f1,
                    "unknown_auroc": metrics["auroc"],
                    "unknown_average_precision": metrics["average_precision"],
                    "oscr_auc": oscr,
                    "tpr_at_5fpr_test_roc": metrics["tpr_at_5fpr"],
                    "validation_threshold": threshold_info["threshold"],
                    "validation_actual_rejection": threshold_info["actual_validation_rejection"],
                    "known_rejection_test": metrics["known_rejection_at_threshold"],
                    "unknown_detection_test": metrics["unknown_detection_at_threshold"],
                    "known_ties_at_threshold": metrics["known_ties_at_threshold"],
                    "unknown_ties_at_threshold": metrics["unknown_ties_at_threshold"],
                    "prediction_compatibility_disagreement": disagreement,
                    "unknown_fraction": unknown_fraction,
                    "score_time_seconds": t3 - t0,
                    "calibration_time_seconds": t2 - t1,
                }
            )

            for class_name in sorted(set(unknown_names.tolist())):
                mask = unknown_names == class_name
                scores_c = unknown_scores_arr[mask]
                y_true = np.concatenate([np.zeros(known_scores.size, np.int8), np.ones(scores_c.size, np.int8)])
                y_score = np.concatenate([known_scores, scores_c])
                unknown_rows.append(
                    {
                        "checkpoint": tag,
                        "scorer": scorer,
                        "unknown_class": class_name,
                        "n_samples": int(mask.sum()),
                        "auroc": float(roc_auc_score(y_true, y_score)),
                        "average_precision": float(average_precision_score(y_true, y_score)),
                        "detection_at_global_threshold": float(
                            (scores_c > threshold_info["threshold"]).mean()
                        ),
                    }
                )

            for class_index, class_name in enumerate(known_names):
                mask = known_y == class_index
                known_rejection_rows.append(
                    {
                        "checkpoint": tag,
                        "scorer": scorer,
                        "known_class": class_name,
                        "n_samples": int(mask.sum()),
                        "false_rejection_rate": float(
                            (known_scores[mask] > threshold_info["threshold"]).mean()
                        ) if mask.any() else float("nan"),
                    }
                )

            logger.info(
                "[%s][%s] AUROC=%.4f AP=%.4f OSCR=%.4f TPR@5%%=%.4f 阈值=%.6f 检出=%.4f 误拒=%.4f 不一致=%.4f",
                tag, scorer, metrics["auroc"], metrics["average_precision"], oscr,
                metrics["tpr_at_5fpr"], threshold_info["threshold"],
                metrics["unknown_detection_at_threshold"],
                metrics["known_rejection_at_threshold"], disagreement,
            )

        # 参数不变性核验
        for name, tensor in model.state_dict().items():
            if not torch.equal(tensor.detach(), state_before[name]):
                raise RuntimeError(f"[{tag}] 参数被修改：{name}")
        checkpoint_meta[tag] = {
            "precision_check": precision,
            "known_distance_stats": _distance_stats(known_dist),
            "reload_consistent": all(
                np.array_equal(a.empirical.unique, b.empirical.unique)
                for a, b in zip(calibrations, reloaded)
            ),
        }
        del model, val_dist, known_dist, unknown_dist, calibrations, reloaded, state_before
        if device.type == "cuda":
            torch.cuda.empty_cache()

    comparison = pd.DataFrame(comparison_rows)
    unknown_table = pd.DataFrame(unknown_rows)
    known_table = pd.DataFrame(known_rejection_rows)
    fit_table = pd.DataFrame(fit_rows)
    comparison.to_csv(out_root / "score_comparison.csv", index=False)
    unknown_table.to_csv(out_root / "unknown_per_class.csv", index=False)
    known_table.to_csv(out_root / "known_rejection.csv", index=False)
    fit_table.to_csv(out_root / "fit_diagnostics.csv", index=False)

    save_json(
        {
            "model_name": "PGE_MiTA_ProtoNet",
            "mode": "post_hoc_evt_calibration",
            "evt_config": evt_config.to_dict(),
            "config": config.to_dict(),
            "checkpoints": list(args.checkpoints),
            "split_verification": split_check,
            "checkpoint_meta": checkpoint_meta,
            "timings_seconds": timings,
            "threshold_rule": "reject if unknown_score > validation_95th_percentile",
            "threshold_target": config.threshold_target,
            "unknown_used_for_fitting": False,
            "notes": [
                "距离为 L2 归一化嵌入上的欧氏距离（非平方）。",
                "Weibull 拟合的是阈值 u 以上的条件尾部，主体用经验生存函数，二者在 u 处连续。",
                "kNN 参考结果来自 diagnose_ood.py，其距离精度审计尚未完成，仅作参考。",
            ],
        },
        out_root / "run_manifest.json",
    )

    print("\n=== 评分对照 ===")
    print(comparison.to_string(index=False))
    print("\n=== 逐未知类 ===")
    print(unknown_table.to_string(index=False))
    print("\n=== 拟合诊断 ===")
    print(fit_table.to_string(index=False))
    logger.info("产物目录：%s", out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
