"""GroupSpliceNet 的训练入口。

本文件被导入或执行 ``--help`` 时不会读取 CIC-IDS，也不会启动训练。
确认后再运行，例如：

    python train_group_splice.py --dataset CICIDS2018 \\
        --data-dir /root/autodl-tmp/PGE-ProtoNet/data/raw \\
        --protocol A --split-strategy group --group-time-bin-seconds 30 \\
        --seeds 42 --epochs 30 --device cuda

未知类只在训练、验证选模和阈值校准结束之后评分。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from config import ExperimentConfig, canonicalize_label
from baseline_metrics import binary_unknown_detection_metrics_continuous
from group_splice import MODEL_NAME, GroupSpliceLoss, GroupSpliceNet, squared_distance_to_class
from utils import configure_console_utf8, configure_logger, resolve_device, seed_everything


def class_weights_from_labels(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels.astype(np.int64), minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        missing = np.flatnonzero(counts == 0).tolist()
        raise ValueError(f"训练集缺少已知类：{missing}")
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def as_device_tensors(
    features: np.ndarray, labels: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """整表一次搬到目标设备。训练和验证不再每个 batch 从内存索引再拷贝。"""

    return (
        torch.as_tensor(np.ascontiguousarray(features), dtype=torch.float32, device=device),
        torch.as_tensor(labels, dtype=torch.long, device=device),
    )


def iter_tensor_batches(
    features: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
):
    count = int(features.shape[0])
    if count == 0:
        raise ValueError("空数据不能分批。")
    if shuffle:
        if generator is not None and features.device.type == "cpu":
            order = torch.randperm(count, generator=generator)
        else:
            order = torch.randperm(count, device=features.device)
    else:
        order = torch.arange(count, device=features.device)
    for start in range(0, count, batch_size):
        index = order[start : start + batch_size]
        yield features[index], labels[index]


@torch.no_grad()
def initialize_from_tensor(
    model: GroupSpliceNet,
    features: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
) -> None:
    device = features.device
    sums = torch.zeros(
        model.num_classes, len(model.group_dims), model.encoder.embed_dim, dtype=torch.float64, device=device
    )
    counts = torch.zeros(model.num_classes, dtype=torch.float64, device=device)
    was_training = model.training
    model.eval()
    for batch_features, batch_labels in iter_tensor_batches(features, labels, batch_size, False):
        tokens = model.encode(batch_features).double()
        indicators = torch.nn.functional.one_hot(batch_labels, model.num_classes).to(dtype=torch.float64)
        sums += torch.einsum("bc,bgd->cgd", indicators, tokens)
        counts += indicators.sum(dim=0)
    if bool((counts == 0).any()):
        raise ValueError("原型初始化时存在没有样本的已知类。")
    means = sums / counts.view(-1, 1, 1)
    model.initialize_prototypes(means.float(), torch.arange(model.num_classes, device=device))
    model.train(was_training)


_SCORE_KEYS = (
    "predictions",
    "unknown_score",
    "standardized_prototype_distance",
    "max_group_residual",
    "max_prototype_distance",
    "sum_prototype_distance",
    "surprising_group",
    "group_residual",
)

_SCORE_SPECS = (
    ("standardized_prototype_distance", "unknown_score", "unknown_threshold"),
    ("sum_prototype_distance", "sum_prototype_distance", "threshold_sum_raw"),
    ("max_prototype_distance", "max_prototype_distance", "threshold_max_proto"),
    ("max_group_residual", "max_group_residual", "threshold_max_residual"),
)


def p95_threshold_numpy(scores: np.ndarray, quantile: float = 0.95) -> float:
    values = np.asarray(scores, dtype=np.float64)
    if values.size < 1:
        raise ValueError("校准分数不能为空。")
    if not np.isfinite(values).all():
        raise FloatingPointError("校准分数含 NaN/Inf。")
    if not 0.0 <= quantile < 1.0:
        raise ValueError("quantile 必须位于 [0,1)。")
    ordered = np.sort(values)
    index = int(math.ceil(quantile * values.size)) - 1
    index = max(0, min(index, values.size - 1))
    return float(ordered[index])


def calibrate_thresholds(
    model: GroupSpliceNet, val_scores: dict[str, np.ndarray], quantile: float
) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for _, key, buffer_name in _SCORE_SPECS:
        value = model.set_threshold(
            torch.as_tensor(val_scores[key]), quantile, buffer_name=buffer_name
        )
        thresholds[buffer_name] = value
    return thresholds


def fit_conditional_probe(
    model: GroupSpliceNet,
    features: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    *,
    epochs: int = 15,
    learning_rate: float = 1e-3,
    log_every_n_batches: int = 2000,
) -> dict[str, float]:
    """在冻结编码器 token 上拟合条件探针，仅更新 predictor。"""

    if epochs < 1:
        raise ValueError("探针 epochs 必须为正。")
    if log_every_n_batches < 1:
        raise ValueError("log_every_n_batches 必须为正。")
    n_samples = int(features.shape[0])
    print(
        f"probe fit start samples={n_samples} epochs={epochs} batch_size={batch_size}",
        flush=True,
    )
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    model.prototypes.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=learning_rate)
    history: list[float] = []
    model.eval()
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        epoch_loss = 0.0
        seen = 0
        batch_index = 0
        for batch_features, batch_labels in iter_tensor_batches(features, labels, batch_size, True):
            batch_index += 1
            tokens = model.encode(batch_features).detach()
            prediction = model.predictor(tokens, batch_labels, model.valid_mask)
            per_group = (prediction - tokens).square().sum(dim=-1)
            per_sample = per_group[:, model.valid_mask].mean(dim=-1)
            loss = per_sample.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            size = int(batch_labels.shape[0])
            seen += size
            epoch_loss += float(loss.item()) * size
            if batch_index % log_every_n_batches == 0:
                print(
                    f"probe epoch {epoch}/{epochs} batch={batch_index} "
                    f"running_loss={epoch_loss / max(seen, 1):.4f}",
                    flush=True,
                )
        mean_loss = epoch_loss / max(seen, 1)
        history.append(mean_loss)
        print(
            f"probe epoch {epoch}/{epochs} loss={mean_loss:.4f} "
            f"context_rms={float(model.context_weight_rms()):.4f} "
            f"seconds={time.perf_counter() - started:.1f}",
            flush=True,
        )
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(True)
    model.prototypes.requires_grad_(True)
    final_loss = history[-1] if history else float("nan")
    print(f"probe fit done final_loss={final_loss:.4f}", flush=True)
    return {"probe_final_loss": final_loss, "probe_loss_history": history}


@torch.no_grad()
def score_tensor(
    model: GroupSpliceNet, features: torch.Tensor, batch_size: int = 65536
) -> dict[str, np.ndarray]:
    model.eval()
    collected = {key: [] for key in _SCORE_KEYS}
    for start in range(0, int(features.shape[0]), batch_size):
        outputs = model(features[start : start + batch_size])
        for key in _SCORE_KEYS:
            if key not in outputs:
                continue
            collected[key].append(outputs[key].detach())
    return {key: torch.cat(values).cpu().numpy() for key, values in collected.items() if values}


@torch.no_grad()
def score_numpy(
    model: GroupSpliceNet,
    features: np.ndarray,
    device: torch.device,
    batch_size: int = 65536,
) -> dict[str, np.ndarray]:
    tensor = torch.as_tensor(np.ascontiguousarray(features), dtype=torch.float32, device=device)
    return score_tensor(model, tensor, batch_size)


def _classification_metrics(labels: np.ndarray, predictions: np.ndarray, num_classes: int) -> dict[str, float]:
    known = np.arange(num_classes)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=known, average="macro", zero_division=0)),
    }


def _binary_detection(known_scores: np.ndarray, unknown_scores: np.ndarray) -> dict[str, float]:
    scores = np.concatenate([known_scores, unknown_scores])
    labels = np.concatenate([np.zeros(len(known_scores)), np.ones(len(unknown_scores))])
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def fit_arrays(
    features_train: np.ndarray,
    labels_train: np.ndarray,
    features_val: np.ndarray,
    labels_val: np.ndarray,
    group_dims: Sequence[int],
    *,
    epochs: int = 30,
    batch_size: int = 512,
    embed_dim: int = 64,
    dropout: float = 0.1,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int | None = 8,
    min_delta: float = 0.0,
    splice_mode: str = "swap",
    lambda_surprise: float = 0.1,
    splice_margin: float = 0.5,
    train_conditional_probe: bool = False,
    threshold_quantile: float = 0.95,
    device: torch.device | None = None,
    seed: int = 0,
    checkpoint_path: Path | None = None,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    """在已知类上训练。验证 Macro-F1 选模，验证组残差分位数冻结阈值。"""

    if epochs < 1:
        raise ValueError("epochs 必须为正。")
    if not 0.0 <= threshold_quantile < 1.0:
        raise ValueError("threshold_quantile 必须位于 [0,1)。")
    device = device or torch.device("cpu")
    seed_everything(seed, deterministic=False)
    labels_train = labels_train.astype(np.int64, copy=False)
    labels_val = labels_val.astype(np.int64, copy=False)
    num_classes = int(max(int(labels_train.max()), int(labels_val.max()))) + 1
    x_train, y_train = as_device_tensors(features_train, labels_train, device)
    x_val, y_val = as_device_tensors(features_val, labels_val, device)
    labels_val_numpy = labels_val
    model = GroupSpliceNet(group_dims, num_classes, embed_dim=embed_dim, dropout=dropout).to(device)
    start_epoch = 1
    history: list[dict[str, float]] = []
    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    if resume_from is not None:
        payload = torch.load(resume_from, map_location="cpu", weights_only=False)
        if payload.get("model_name") != MODEL_NAME:
            raise ValueError(f"续跑文件不是 GroupSpliceNet：{resume_from}")
        if tuple(int(v) for v in payload["group_dims"]) != tuple(int(v) for v in group_dims):
            raise ValueError("续跑文件的语义组宽度与当前数据不一致。")
        if int(payload["num_classes"]) != num_classes or int(payload["embed_dim"]) != embed_dim:
            raise ValueError("续跑文件的类别数或嵌入维度不一致。")
        if payload.get("splice_mode") != splice_mode:
            raise ValueError("续跑文件的交换模式与当前训练不一致。")
        model.load_state_dict(payload["state_dict"])
        best_f1 = float(payload["best_val_macro_f1"])
        best_epoch = int(payload["best_epoch"])
        history = list(payload.get("history") or [])
        start_epoch = best_epoch + 1
        print(
            f"续跑：读取第 {best_epoch} 轮权重，验证 F1={best_f1:.4f}，从第 {start_epoch} 轮继续。"
            "不重新初始化原型。优化器和早停计数重新开始。",
            flush=True,
        )
    else:
        initialize_from_tensor(model, x_train, y_train, max(batch_size, 8192))
    criterion = GroupSpliceLoss(
        lambda_surprise=lambda_surprise, residual_margin=splice_margin
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-6
    )
    weights = class_weights_from_labels(labels_train, num_classes).to(device)
    shuffle_generator = torch.Generator().manual_seed(seed)
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    for epoch in range(start_epoch, epochs + 1):
        started = time.perf_counter()
        model.train()
        totals = {
            key: torch.zeros((), device=device) for key in ("loss", "loss_surprise", "open_fraction")
        }
        seen = 0
        for batch_features, batch_labels in iter_tensor_batches(
            x_train, y_train, batch_size, True, shuffle_generator
        ):
            optimizer.zero_grad(set_to_none=True)
            components = criterion(
                model, batch_features, batch_labels, mode=splice_mode, class_weight=weights
            )
            components["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            size = int(batch_labels.shape[0])
            seen += size
            for key in totals:
                totals[key] = totals[key] + components[key].detach() * size
        model.eval()
        val_scores = score_tensor(model, x_val, max(batch_size, 65536))
        val_metrics = _classification_metrics(labels_val_numpy, val_scores["predictions"], num_classes)
        scheduler.step(val_metrics["macro_f1"])
        row = {
            "epoch": epoch,
            "loss": float(totals["loss"].item()) / seen,
            "loss_surprise": float(totals["loss_surprise"].item()) / seen,
            "open_fraction": float(totals["open_fraction"].item()) / seen,
            "context_weight_rms": float(model.context_weight_rms()),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        print(
            f"epoch {epoch} loss={row['loss']:.4f} surprise={row['loss_surprise']:.4f} "
            f"val_f1={row['val_macro_f1']:.4f} context_rms={row['context_weight_rms']:.4f} "
            f"seconds={row['seconds']:.1f}",
            flush=True,
        )
        if val_metrics["macro_f1"] > best_f1 + min_delta:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            bad_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_name": MODEL_NAME,
                        "state_dict": best_state,
                        "group_dims": tuple(int(v) for v in group_dims),
                        "num_classes": num_classes,
                        "embed_dim": embed_dim,
                        "best_epoch": best_epoch,
                        "best_val_macro_f1": best_f1,
                        "splice_mode": splice_mode,
                        "history": history,
                    },
                    checkpoint_path,
                )
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.to(device)
    raw_val_distance = []
    model.eval()
    for batch_features, batch_labels in iter_tensor_batches(x_val, y_val, max(batch_size, 65536), False):
        raw_val_distance.append(
            squared_distance_to_class(
                model.encode(batch_features), model.prototypes, batch_labels, model.valid_mask
            )
        )
    model.fit_residual_scale(torch.cat(raw_val_distance, dim=0), y_val)
    print("calibration scales fitted", flush=True)
    if train_conditional_probe:
        print("training the optional conditional probe for score #4 only", flush=True)
        fit_conditional_probe(model, x_train, y_train, batch_size)
    print("scoring validation set for threshold freeze", flush=True)
    val_scores = score_tensor(model, x_val, max(batch_size, 65536))
    thresholds = calibrate_thresholds(model, val_scores, threshold_quantile)
    threshold = thresholds["unknown_threshold"]
    rejected = model.reject(
        torch.as_tensor(val_scores["predictions"]),
        torch.as_tensor(val_scores["unknown_score"]),
    )
    return {
        "model": model,
        "threshold": threshold,
        "thresholds": thresholds,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "val_reject_rate": float((rejected.detach().cpu().numpy() == -1).mean()),
        "context_weight_rms": float(model.context_weight_rms()),
        "history": history,
        "splice_mode": splice_mode,
        "lambda_surprise": lambda_surprise,
        "splice_margin": splice_margin,
        "conditional_probe_trained": train_conditional_probe,
        "group_dims": tuple(int(v) for v in group_dims),
        "calibration_counts": dict(model.calibration_counts),
    }


def save_freeze_bundle(
    result: dict[str, Any],
    prepared: Any,
    path: Path,
) -> None:
    model: GroupSpliceNet = result["model"]
    if prepared.X_known_test.shape[0] or prepared.X_unknown_test.shape[0]:
        raise ValueError("冻结前不得物化已知或未知测试特征。")
    if not bool(model.scales_fitted.item()) or any(
        not math.isfinite(float(getattr(model, spec[2]).item())) for spec in _SCORE_SPECS
    ):
        raise ValueError("冻结包需要已拟合的组尺度和四个有限验证阈值。")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": MODEL_NAME,
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "group_dims": result["group_dims"],
            "num_classes": model.num_classes,
            "embed_dim": model.encoder.embed_dim,
            "thresholds": result.get("thresholds", {"unknown_threshold": result["threshold"]}),
            "best_epoch": result["best_epoch"],
            "best_val_macro_f1": result["best_val_macro_f1"],
            "splice_mode": result["splice_mode"],
            "lambda_surprise": result.get("lambda_surprise", 0.1),
            "splice_margin": result.get("splice_margin", 0.5),
            "conditional_probe_trained": result.get("conditional_probe_trained", False),
            "calibration_counts": result.get("calibration_counts", {}),
            "known_classes": list(prepared.known_classes),
            "unknown_classes": list(prepared.unknown_classes),
            "feature_hash": prepared.schema.feature_hash,
            "split_strategy": prepared.config.split_strategy,
            "seed": prepared.config.seed,
            "preprocessor": prepared.preprocessor.to_dict(),
            "strict_split": prepared.audit.get("strict_split"),
            "test_materialized": prepared.X_unknown_test.shape[0] > 0,
        },
        path,
    )


def save_checkpoint(result: dict[str, Any], path: Path) -> None:
    model: GroupSpliceNet = result["model"]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": MODEL_NAME,
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "group_dims": result["group_dims"],
            "num_classes": model.num_classes,
            "embed_dim": model.encoder.embed_dim,
            "threshold": result["threshold"],
            "best_epoch": result["best_epoch"],
            "best_val_macro_f1": result["best_val_macro_f1"],
            "splice_mode": result["splice_mode"],
            "context_weight_rms": result["context_weight_rms"],
        },
        path,
    )


def _sanitize_detection_metrics(block: dict[str, Any]) -> dict[str, Any]:
    """去掉 ROC 曲线等大数组，保证 metrics.json 可序列化。"""

    cleaned = {key: value for key, value in block.items() if key != "roc_curve"}
    if not cleaned.get("available", True):
        return cleaned
    for key in ("auroc", "aupr_unknown", "unknown_detection_rate", "known_rejection_rate"):
        if key in cleaned and cleaned[key] is not None:
            cleaned[key] = float(cleaned[key])
    return cleaned


def _macro_auroc(per_class: dict[str, dict[str, float]]) -> float | None:
    values = [entry["auroc"] for entry in per_class.values() if entry.get("auroc") is not None]
    if not values:
        return None
    return float(np.mean(values))


def _infiltration_bin_bootstrap(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    group_bins: np.ndarray,
    *,
    samples: int = 400,
    seed: int = 0,
) -> dict[str, float | None]:
    if unknown_scores.size == 0 or group_bins.size != unknown_scores.size:
        return {"auroc": None, "ci_low": None, "ci_high": None}
    bins = np.unique(group_bins)
    if bins.size < 2:
        return {"auroc": None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    scores: list[float] = []
    for _ in range(samples):
        picked_bins = rng.choice(bins, size=bins.size, replace=True)
        parts = [unknown_scores[group_bins == code] for code in picked_bins]
        parts = [part for part in parts if part.size > 0]
        if not parts:
            continue
        sample_unknown = np.concatenate(parts)
        scores.append(_binary_detection(known_scores, sample_unknown)["auroc"])
    if not scores:
        return {"auroc": None, "ci_low": None, "ci_high": None}
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "auroc": float(_binary_detection(known_scores, unknown_scores)["auroc"]),
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
    }


def evaluate_open_set(
    model: GroupSpliceNet,
    features_known: np.ndarray,
    labels_known: np.ndarray,
    features_unknown: np.ndarray,
    unknown_names: np.ndarray,
    device: torch.device,
    batch_size: int,
    *,
    infiltration_bins: np.ndarray | None = None,
    historical_known_macro_f1: float = 0.9164,
) -> dict[str, Any]:
    for buffer_attr in (spec[2] for spec in _SCORE_SPECS):
        value = float(getattr(model, buffer_attr).item())
        if not math.isfinite(value):
            raise FloatingPointError(f"阈值 {buffer_attr} 非有限：{value}")
    known = score_numpy(model, features_known, device, batch_size)
    unknown = score_numpy(model, features_unknown, device, batch_size)
    for key in ("unknown_score", "sum_prototype_distance", "max_prototype_distance", "max_group_residual"):
        if key not in known or key not in unknown:
            raise KeyError(f"score_numpy 缺少键 {key!r}，无法完成四分数评测。")
    classification = _classification_metrics(labels_known, known["predictions"], model.num_classes)
    primary_threshold = float(model.unknown_threshold)
    rejected = model.reject(
        torch.as_tensor(known["predictions"]), torch.as_tensor(known["unknown_score"])
    )
    rejected_np = rejected.detach().cpu().numpy()
    post_preds = known["predictions"].copy()
    post_preds[rejected_np == -1] = -1
    post_macro_f1 = float(
        f1_score(
            labels_known,
            post_preds,
            labels=np.arange(model.num_classes),
            average="macro",
            zero_division=0,
        )
    )
    report: dict[str, Any] = {
        "known_accuracy": classification["accuracy"],
        "known_macro_f1_pre_rejection": classification["macro_f1"],
        "known_macro_f1_post_rejection": post_macro_f1,
        "historical_known_macro_f1_reference": historical_known_macro_f1,
        "known_reject_rate_test": float((rejected_np == -1).mean()),
        "thresholds": {
            score_name: float(getattr(model, buffer_attr).item())
            for score_name, _, buffer_attr in _SCORE_SPECS
        },
        "context_weight_rms": float(model.context_weight_rms()),
        "scores": {},
    }
    for name, known_key, buffer_name in _SCORE_SPECS:
        threshold = float(getattr(model, buffer_name).item())
        overall = _sanitize_detection_metrics(
            binary_unknown_detection_metrics_continuous(
                np.asarray(known[known_key], dtype=np.float64),
                np.asarray(unknown[known_key], dtype=np.float64),
                threshold,
            )
        )
        per_class: dict[str, Any] = {}
        for label in sorted(set(unknown_names.tolist())):
            mask = unknown_names == label
            row = _sanitize_detection_metrics(
                binary_unknown_detection_metrics_continuous(
                    np.asarray(known[known_key], dtype=np.float64),
                    np.asarray(unknown[known_key][mask], dtype=np.float64),
                    threshold,
                )
            )
            row["n_unknown"] = int(mask.sum())
            per_class[str(label)] = row
        block = {
            "overall": overall,
            "per_unknown_class": per_class,
            "macro_auroc": _macro_auroc(
                {key: value for key, value in per_class.items() if isinstance(value, dict)}
            ),
            "val_p95_threshold": threshold,
        }
        infil_name = "Infilteration"
        if name == "standardized_prototype_distance" and infiltration_bins is not None:
            infil_mask = unknown_names.astype(str) == infil_name
            if bool(infil_mask.any()):
                bootstrap = _infiltration_bin_bootstrap(
                    np.asarray(known[known_key], dtype=np.float64),
                    np.asarray(unknown[known_key][infil_mask], dtype=np.float64),
                    infiltration_bins[infil_mask],
                )
                block["infiltration_bootstrap"] = bootstrap
                block["infiltration_contribution"] = bool(
                    bootstrap.get("ci_low") is not None and float(bootstrap["ci_low"]) > 0.61
                )
        report["scores"][name] = block
    report["unknown_detection_rate_primary"] = report["scores"]["standardized_prototype_distance"][
        "overall"
    ].get("unknown_detection_rate")
    return report


def run_smoke(
    *,
    epochs: int = 12,
    n_per_class: int = 400,
    seed: int = 0,
    splice_mode: str = "swap",
) -> dict[str, float]:
    """合成数据上的机制检查。数字不代表 CIC-IDS。"""

    rng = np.random.default_rng(seed)
    group_dims = (4, 4, 4, 4)
    width = sum(group_dims)
    features, labels = [], []
    for class_index in range(3):
        base = np.zeros(width, dtype=np.float32)
        offset = 0
        for group, dim in enumerate(group_dims):
            base[offset : offset + dim] = (class_index + 1) * (group + 1) * 0.5
            offset += dim
        noise = rng.normal(0, 0.05, size=(n_per_class, width)).astype(np.float32)
        mode = (rng.random(n_per_class) > 0.5).astype(np.float32)
        shared = np.zeros_like(noise)
        offset = 0
        for dim in group_dims:
            shared[:, offset] = mode * 0.8
            offset += dim
        features.append(base + noise + shared)
        labels.append(np.full(n_per_class, class_index, dtype=np.int64))
    features_all = np.concatenate(features)
    labels_all = np.concatenate(labels)
    train_parts, val_parts, test_parts = [], [], []
    for class_index in range(3):
        index = np.flatnonzero(labels_all == class_index)
        rng.shuffle(index)
        first = int(0.6 * len(index))
        second = int(0.8 * len(index))
        train_parts.append(index[:first])
        val_parts.append(index[first:second])
        test_parts.append(index[second:])
    train_index = np.concatenate(train_parts)
    val_index = np.concatenate(val_parts)
    test_index = np.concatenate(test_parts)
    result = fit_arrays(
        features_all[train_index],
        labels_all[train_index],
        features_all[val_index],
        labels_all[val_index],
        group_dims,
        epochs=epochs,
        batch_size=128,
        embed_dim=32,
        dropout=0.0,
        patience=None,
        splice_mode=splice_mode,
        seed=seed,
    )
    clean = features_all[test_index]
    clean_labels = labels_all[test_index]
    planted = clean.copy()
    host = np.flatnonzero(clean_labels == 0)
    donor = features_all[test_index][clean_labels == 1]
    region = slice(8, 12)
    planted[host, region] = donor[np.arange(len(host)) % len(donor), region]
    device = torch.device("cpu")
    clean_scores = score_numpy(result["model"], clean[host], device, 128)
    planted_scores = score_numpy(result["model"], planted[host], device, 128)
    detection = _binary_detection(clean_scores["unknown_score"], planted_scores["unknown_score"])
    prototype = _binary_detection(
        clean_scores["max_prototype_distance"], planted_scores["max_prototype_distance"]
    )
    hit = float((planted_scores["surprising_group"] == 2).mean())
    return {
        "val_macro_f1": result["best_val_macro_f1"],
        "auroc_residual": detection["auroc"],
        "auroc_max_prototype": prototype["auroc"],
        "planted_group_hit_rate": hit,
        "context_weight_rms": result["context_weight_rms"],
        "synthetic": 1.0,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="训练 GroupSpliceNet。不加参数时只打印帮助，不启动训练。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=("CICIDS2017", "CICIDS2018"), default="CICIDS2018")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/group_splice"))
    parser.add_argument("--protocol", choices=("A", "B", "C"), default="A")
    parser.add_argument("--rotation", type=int, default=0)
    parser.add_argument("--known-classes", nargs="+", default=None)
    parser.add_argument("--unknown-classes", nargs="+", default=None)
    parser.add_argument("--split-strategy", choices=("group", "random", "temporal"), default="group")
    parser.add_argument("--group-key", choices=("time", "feature"), default="time")
    parser.add_argument("--group-time-bin-seconds", type=int, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从已有 model_best.pt 的最好轮次继续训练，不重新初始化原型。",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--splice-mode", choices=("swap", "mixup", "none"), default="swap")
    parser.add_argument("--lambda-splice", type=float, default=0.1)
    parser.add_argument("--splice-margin", type=float, default=0.5)
    parser.add_argument(
        "--train-conditional-probe", action="store_true",
        help="仅为最大组残差对照训练条件预测器；默认关闭，不影响主拒识分数。",
    )
    parser.add_argument("--threshold-quantile", type=float, default=0.95)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--include-destination-port", action="store_true")
    parser.add_argument("--allow-missing-groups", action="store_true")
    parser.add_argument("--no-log1p", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--eval-freeze-bundle",
        type=Path,
        default=None,
        help="仅加载 freeze_bundle.pt，物化测试集并写 metrics.json（不重训）。",
    )
    parser.add_argument(
        "--eval-known-cap",
        type=int,
        default=0,
        help="评测时最多使用多少条已知测试样本；0 表示不截断（仅调试）。",
    )
    parser.add_argument(
        "--eval-unknown-cap",
        type=int,
        default=0,
        help="评测时最多使用多少条未知测试样本；0 表示不截断（仅调试）。",
    )
    return parser


def _canonicalize(values: Sequence[str] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    resolved = []
    for value in values:
        name = canonicalize_label(value)
        if name is None:
            raise ValueError(f"无法识别的类别：{value}")
        resolved.append(name)
    return tuple(resolved)


def evaluate_from_freeze_bundle(
    bundle_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
    seed: int,
) -> dict[str, Any]:
    """训练已写入 freeze_bundle 后，仅物化测试集并评测。"""

    from group_splice_data import StrictTimeDataModule

    logger = configure_logger("group_splice", log_file=output_dir / "train.log")
    device = resolve_device(args.device)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    if bundle.get("model_name") != MODEL_NAME:
        raise ValueError(f"冻结包模型名不匹配：{bundle.get('model_name')}")
    group_dims = tuple(int(v) for v in bundle["group_dims"])
    num_classes = int(bundle["num_classes"])
    embed_dim = int(bundle["embed_dim"])
    model = GroupSpliceNet(group_dims, num_classes, embed_dim=embed_dim).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.to(device)
    if not bool(model.scales_fitted.item()) or any(
        not math.isfinite(float(getattr(model, spec[2]).item())) for spec in _SCORE_SPECS
    ):
        raise ValueError("冻结包缺少已拟合的尺度或有限阈值，禁止读取测试数据。")
    config = ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        dataset=args.dataset,
        protocol=args.protocol,
        rotation=args.rotation,
        known_classes=tuple(bundle.get("known_classes", ())),
        unknown_classes=tuple(bundle.get("unknown_classes", ())),
        seed=seed,
        split_strategy=args.split_strategy,
        group_key=args.group_key,
        group_time_bin_seconds=args.group_time_bin_seconds,
        include_destination_port=args.include_destination_port,
        allow_missing_groups=args.allow_missing_groups,
        use_log1p=not args.no_log1p,
        materialize_test_splits=False,
        device=args.device,
        smoke_test=False,
        make_figures=False,
    )
    # Reuse the saved preprocessor and deterministic split.  No training data
    # or test features are read before validating the frozen provenance.
    prepared = StrictTimeDataModule(config, logger=logger).prepare_test_from_frozen(bundle)
    bundle_hash = str(bundle.get("feature_hash", ""))
    if bundle_hash and prepared.schema.feature_hash != bundle_hash:
        raise ValueError(
            f"冻结包 feature_hash={bundle_hash} 与数据 {prepared.schema.feature_hash} 不一致。"
        )
    print(
        f"open-set evaluate known_test={prepared.X_known_test.shape[0]} "
        f"unknown_test={prepared.X_unknown_test.shape[0]}",
        flush=True,
    )
    x_known = prepared.X_known_test
    y_known = prepared.y_known_test
    x_unknown = prepared.X_unknown_test
    y_unknown = prepared.y_unknown_names
    cap_k = int(getattr(args, "eval_known_cap", 0) or 0)
    cap_u = int(getattr(args, "eval_unknown_cap", 0) or 0)
    if cap_k > 0:
        x_known = x_known[:cap_k]
        y_known = y_known[:cap_k]
        print(f"eval debug cap: known_test={cap_k}", flush=True)
    if cap_u > 0:
        x_unknown = x_unknown[:cap_u]
        y_unknown = y_unknown[:cap_u]
        print(f"eval debug cap: unknown_test={cap_u}", flush=True)
    infil_bins = None
    if prepared.manifest is not None and "group_id_code" in prepared.manifest.columns:
        unknown_pos = prepared.split_positions.get("unknown_test")
        if unknown_pos is not None and unknown_pos.size == prepared.X_unknown_test.shape[0]:
            full_bins = prepared.manifest.iloc[unknown_pos]["group_id_code"].to_numpy()
            infil_bins = full_bins[: x_unknown.shape[0]] if cap_u > 0 else full_bins
    report = evaluate_open_set(
        model,
        x_known,
        y_known,
        x_unknown,
        y_unknown,
        device,
        args.batch_size,
        infiltration_bins=infil_bins,
    )
    report["best_epoch"] = int(bundle.get("best_epoch", -1))
    report["best_val_macro_f1"] = float(bundle.get("best_val_macro_f1", 0.0))
    report["known_classes"] = list(prepared.known_classes)
    report["unknown_classes"] = list(prepared.unknown_classes)
    report["lambda_splice"] = float(bundle.get("lambda_surprise", 0.1))
    report["splice_margin"] = float(bundle.get("splice_margin", 0.5))
    report["conditional_probe_trained"] = bundle.get("conditional_probe_trained")
    report["calibration_counts"] = bundle.get("calibration_counts", {})
    report["eval_from_freeze_bundle"] = str(bundle_path)
    (output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    primary = report["scores"]["standardized_prototype_distance"]["overall"]
    auroc = primary.get("auroc")
    logger.info(
        "评测完成 standardized_auroc=%s",
        f"{auroc:.4f}" if auroc is not None else "n/a",
    )
    return report


def train_prepared(config: ExperimentConfig, output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    from group_splice_data import StrictTimeDataModule

    if not math.isclose(float(args.threshold_quantile), 0.95, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("协议 A 的拒识阈值必须使用已知验证集的 95% 分位数。")
    best_file = output_dir / "model_best.pt"
    freeze_file = output_dir / "freeze_bundle.pt"
    if args.resume:
        if not best_file.is_file():
            raise FileNotFoundError(f"续跑需要已有权重：{best_file}")
        if freeze_file.exists():
            raise FileExistsError(f"该种子已经训练结束并冻结，不再续跑：{freeze_file}")
    elif best_file.exists() or freeze_file.exists():
        raise FileExistsError(f"输出目录已有模型，禁止覆盖；请使用新目录：{output_dir}")
    logger = configure_logger("group_splice", log_file=output_dir / "train.log")
    device = resolve_device(args.device)
    module = StrictTimeDataModule(replace(config, materialize_test_splits=False), logger=logger)
    prepared = module.prepare()
    if prepared.X_known_test.shape[0] != 0 or prepared.X_unknown_test.shape[0] != 0:
        raise RuntimeError("训练入口不应物化测试集。")
    result = fit_arrays(
        prepared.X_train,
        prepared.y_train,
        prepared.X_val,
        prepared.y_val,
        prepared.schema.group_dims,
        epochs=args.epochs,
        batch_size=args.batch_size,
        embed_dim=args.embed_dim,
        learning_rate=args.learning_rate,
        patience=args.patience,
        splice_mode=args.splice_mode,
        lambda_surprise=args.lambda_splice,
        splice_margin=args.splice_margin,
        train_conditional_probe=args.train_conditional_probe,
        threshold_quantile=args.threshold_quantile,
        device=device,
        seed=config.seed,
        checkpoint_path=output_dir / "model_best.pt",
        resume_from=best_file if args.resume else None,
    )
    save_checkpoint(result, output_dir / "model_best.pt")
    save_freeze_bundle(result, prepared, output_dir / "freeze_bundle.pt")
    print("materializing known/unknown test splits (second data pass)", flush=True)
    prepared = module.materialize_test_splits(prepared)
    print(
        f"open-set evaluate known_test={prepared.X_known_test.shape[0]} "
        f"unknown_test={prepared.X_unknown_test.shape[0]}",
        flush=True,
    )
    infil_bins = None
    if prepared.manifest is not None and "group_id_code" in prepared.manifest.columns:
        unknown_pos = prepared.split_positions.get("unknown_test")
        if unknown_pos is not None and unknown_pos.size == prepared.X_unknown_test.shape[0]:
            infil_bins = prepared.manifest.iloc[unknown_pos]["group_id_code"].to_numpy()
    report = evaluate_open_set(
        result["model"],
        prepared.X_known_test,
        prepared.y_known_test,
        prepared.X_unknown_test,
        prepared.y_unknown_names,
        device,
        args.batch_size,
        infiltration_bins=infil_bins,
    )
    report["best_epoch"] = result["best_epoch"]
    report["best_val_macro_f1"] = result["best_val_macro_f1"]
    report["val_reject_rate"] = result["val_reject_rate"]
    report["history"] = result["history"]
    report["known_classes"] = list(prepared.known_classes)
    report["unknown_classes"] = list(prepared.unknown_classes)
    report["lambda_splice"] = args.lambda_splice
    report["splice_margin"] = args.splice_margin
    report["conditional_probe_trained"] = result["conditional_probe_trained"]
    report["calibration_counts"] = result.get("calibration_counts", {})
    (output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    logger.info(
        "完成 seed=%d val_macro_f1=%.4f standardized_auroc=%.4f",
        config.seed,
        result["best_val_macro_f1"],
        report["scores"]["standardized_prototype_distance"]["overall"]["auroc"],
    )
    return report


def main(argv: list[str] | None = None) -> int:
    configure_console_utf8()
    parser = _build_parser()
    if argv is None and len(__import__("sys").argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    if args.smoke_test:
        outcome = run_smoke(splice_mode=args.splice_mode)
        print(json.dumps(outcome, ensure_ascii=False, indent=2))
        print("SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS RESULTS")
        return 0
    if not args.data_dir.exists():
        raise SystemExit(f"数据路径不存在：{args.data_dir}")
    if args.eval_freeze_bundle is not None:
        if not args.eval_freeze_bundle.is_file():
            raise SystemExit(f"冻结包不存在：{args.eval_freeze_bundle}")
        out = args.output_dir
        if len(args.seeds) == 1:
            suffix = f"_rot{args.rotation}" if args.protocol == "B" else ""
            stem = f"{args.dataset}_{args.protocol}{suffix}_{args.split_strategy}_{args.splice_mode}"
            out = args.output_dir / stem / f"seed_{args.seeds[0]}"
        evaluate_from_freeze_bundle(args.eval_freeze_bundle, out, args, args.seeds[0])
        return 0
    for seed in args.seeds:
        config = ExperimentConfig(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            dataset=args.dataset,
            protocol=args.protocol,
            rotation=args.rotation,
            known_classes=_canonicalize(args.known_classes),
            unknown_classes=_canonicalize(args.unknown_classes),
            seed=seed,
            split_strategy=args.split_strategy,
            group_key=args.group_key,
            group_time_bin_seconds=args.group_time_bin_seconds,
            include_destination_port=args.include_destination_port,
            allow_missing_groups=args.allow_missing_groups,
            use_log1p=not args.no_log1p,
            materialize_test_splits=False,
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            patience=args.patience,
            device=args.device,
            smoke_test=False,
            make_figures=False,
        )
        suffix = f"_rot{args.rotation}" if args.protocol == "B" else ""
        stem = f"{args.dataset}_{args.protocol}{suffix}_{args.split_strategy}_{args.splice_mode}"
        train_prepared(config, args.output_dir / stem / f"seed_{seed}", args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
