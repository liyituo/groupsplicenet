"""多原型（混合密度）后处理评测：验证“粒度假设”，不重训。

背景
----
单原型模型在每个已知类上只保留一个类均值，无法表示多峰分布（尤其 Benign
占训练集 87%，距离分布长尾到 0.97）。本脚本在冻结编码器上，对每个已知类
做 k-means 得到 M 个子原型，并用“到本类最近子原型的距离”重新做类条件校准：

    d_c(x) = min_j || z(x) - mu_{c,j} ||
    r_c(x) = S_c(d_c(x))                 # 类内最近模式的兼容性
    s(x)   = 1 - max_c r_c(x)            # 越大越可能未知

M=1 时退化为“单原型 + 类条件校准”，可与之前的 EVT 结果直接对照。

评估同时给出两个子集：
    full  ：原始测试集
    dedup ：特征重复的下界子集（由 kNN 距离为 0 的掩码给出，需 --dedup-mask）

不修改编码器、原型参数或训练损失；只读 checkpoint。

用法：
    python multiprototype.py --dataset CICIDS2018 \
        --data-dir /root/autodl-tmp/PGE-ProtoNet/data/raw \
        --protocol A --split-strategy group --group-time-bin-seconds 30 \
        --seeds 42 --device cuda --batch-size 4096 --no-figures \
        --m-values 1 4 8 16 32 --output-tag mp
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from cli_common import add_common_arguments, build_config_and_paths
from dataset import CICIDSDataModule
from engine import load_checkpoint, save_json
from evt_calibration import (
    EVTConfig,
    ClassCalibration,
    calibrate_threshold,
    detection_metrics,
    fast_oscr,
    fit_weibull_tail,
)
from model import PGEMiTAProtoNet
from utils import configure_console_utf8, configure_logger, resolve_device, seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="多原型（k-means 子原型）开集评测，复用 checkpoint。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_arguments(parser)
    parser.add_argument("--checkpoint", default="model_best")
    parser.add_argument("--m-values", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    parser.add_argument("--per-class-cap", type=int, default=200_000)
    parser.add_argument("--kmeans-iters", type=int, default=25)
    parser.add_argument("--min-cluster-size", type=int, default=200)
    parser.add_argument("--tail-fraction", type=float, default=0.10)
    parser.add_argument("--dedup-mask", type=Path, default=None,
                        help="ood_scores_sample.npz；提供后额外报告 dedup 子集。")
    parser.add_argument("--output-tag", default="")
    return parser


@torch.no_grad()
def kmeans(
    features: torch.Tensor, k: int, iters: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lloyd 迭代；空簇用最远点重初始化，保证不产生无意义中心。"""

    n = features.shape[0]
    k = min(k, n)
    init = torch.randperm(n, generator=generator, device=features.device)[:k]
    centers = features[init].clone()
    assign = torch.zeros(n, dtype=torch.long, device=features.device)
    for _ in range(iters):
        distances = torch.cdist(features, centers)
        assign = distances.argmin(dim=1)
        counts = torch.bincount(assign, minlength=k)
        new_centers = torch.zeros_like(centers)
        new_centers.index_add_(0, assign, features)
        nonempty = counts > 0
        new_centers[nonempty] /= counts[nonempty].unsqueeze(1)
        if (~nonempty).any():
            farthest = distances.min(dim=1).values.topk(int((~nonempty).sum())).indices
            new_centers[~nonempty] = features[farthest]
        centers = new_centers
    distances = torch.cdist(features, centers)
    assign = distances.argmin(dim=1)
    counts = torch.bincount(assign, minlength=k)
    return centers, counts


@torch.no_grad()
def extract_embeddings(
    model: PGEMiTAProtoNet, features: np.ndarray, device: torch.device, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (L2 归一化嵌入, 原始原型预测)。"""

    embeddings: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for start in range(0, len(features), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(features[start : start + batch_size]))
        batch = batch.to(device, non_blocking=True)
        outputs = model(batch, return_attention=False)
        embeddings.append(outputs["embedding"].float().cpu().numpy())
        predictions.append(outputs["predictions"].cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(predictions)


@torch.no_grad()
def score_mixture(
    embeddings: np.ndarray,
    centers: Sequence[torch.Tensor],
    calibrations: Sequence[ClassCalibration],
    device: torch.device,
    batch_size: int,
    scorer: str,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (未知分数, 最大兼容类别)。"""

    n = embeddings.shape[0]
    scores = np.empty(n, dtype=np.float64)
    compat_class = np.empty(n, dtype=np.int64)
    for start in range(0, n, batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(embeddings[start : start + batch_size]))
        batch = batch.to(device, non_blocking=True)
        size = batch.shape[0]
        compat = np.empty((size, len(centers)), dtype=np.float64)
        for class_index, (class_centers, calibration) in enumerate(zip(centers, calibrations)):
            distances = torch.cdist(batch, class_centers).min(dim=1).values
            model = calibration.weibull if (scorer == "weibull" and calibration.weibull) else calibration.empirical
            compat[:, class_index] = model.survival_at(distances.cpu().numpy())
        best = compat.argmax(axis=1)
        compat_class[start : start + size] = best
        scores[start : start + size] = 1.0 - compat[np.arange(size), best]
    return scores, compat_class


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_console_utf8()
    config, seeds, run_root = build_config_and_paths(args)
    if len(seeds) != 1:
        raise SystemExit("multiprototype.py 一次只支持一个 seed。")
    device = resolve_device(config.device)
    seed_everything(config.seed, config.deterministic)
    batch_size = int(args.batch_size or 4096)

    out_root = Path(config.output_dir) / f"multiprototype_{args.output_tag or time.strftime('%Y%m%d_%H%M%S')}"
    out_root.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("pge.mita.multiproto", log_file=out_root / "run.log")
    evt_config = EVTConfig(tail_fraction=args.tail_fraction)
    logger.info("多原型评测 | device=%s | batch=%d | M=%s", device, batch_size, args.m_values)
    logger.info("EVT 尾部配置：%s", evt_config.to_dict())

    timings: dict[str, float] = {}
    started = time.perf_counter()
    prepared = CICIDSDataModule(config, logger=logger).prepare()
    timings["data_preparation"] = time.perf_counter() - started
    logger.info(
        "数据就绪：train=%d val=%d known=%d unknown=%d (%.1fs)",
        prepared.X_train.shape[0], prepared.X_val.shape[0],
        prepared.X_known_test.shape[0], prepared.X_unknown_test.shape[0],
        timings["data_preparation"],
    )

    checkpoint_path = run_root / "checkpoints" / f"seed_{config.seed}" / f"{args.checkpoint}.pt"
    model = PGEMiTAProtoNet(
        group_dims=prepared.schema.group_dims,
        num_classes=prepared.num_classes,
        config=config,
    ).to(device)
    load_checkpoint(checkpoint_path, model, prepared, expected_known_classes=prepared.known_classes)
    model.eval()

    rng = np.random.default_rng(config.seed)
    train_indices: list[np.ndarray] = []
    for class_index in range(prepared.num_classes):
        pool = np.flatnonzero(prepared.y_train == class_index)
        take = min(args.per_class_cap, pool.size)
        train_indices.append(np.sort(rng.choice(pool, size=take, replace=False)))
    train_index = np.sort(np.concatenate(train_indices))
    train_labels = prepared.y_train[train_index].astype(np.int64)

    t0 = time.perf_counter()
    train_embedding, _ = extract_embeddings(model, prepared.X_train[train_index], device, batch_size)
    val_embedding, _ = extract_embeddings(model, prepared.X_val, device, batch_size)
    known_embedding, known_pred = extract_embeddings(model, prepared.X_known_test, device, batch_size)
    unknown_embedding, _ = extract_embeddings(model, prepared.X_unknown_test, device, batch_size)
    timings["embedding_extraction"] = time.perf_counter() - t0
    logger.info("嵌入提取完成：%.1fs；训练子样本 %d 条", timings["embedding_extraction"], train_index.size)

    known_y = prepared.y_known_test.astype(np.int64)
    unknown_names = np.asarray(prepared.y_unknown_names, dtype=str)
    macro_f1 = float(f1_score(known_y, known_pred, average="macro"))

    dedup_known = np.ones(known_embedding.shape[0], dtype=bool)
    dedup_unknown = np.ones(unknown_embedding.shape[0], dtype=bool)
    if args.dedup_mask:
        mask = np.load(args.dedup_mask, allow_pickle=True)
        dedup_known = np.asarray(mask["known_knn10"]) > 0
        dedup_unknown = np.asarray(mask["unknown_knn10"]) > 0
        if dedup_known.size != known_embedding.shape[0] or dedup_unknown.size != unknown_embedding.shape[0]:
            raise SystemExit("dedup 掩码长度与测试集不一致。")
        logger.info(
            "dedup 子集：known %d/%d, unknown %d/%d",
            int(dedup_known.sum()), dedup_known.size,
            int(dedup_unknown.sum()), dedup_unknown.size,
        )

    sweep_rows: list[dict[str, Any]] = []
    cluster_rows: list[dict[str, Any]] = []
    unknown_rows: list[dict[str, Any]] = []
    rejection_rows: list[dict[str, Any]] = []

    train_embedding_t = torch.from_numpy(train_embedding).to(device)
    for m in args.m_values:
        t0 = time.perf_counter()
        centers: list[torch.Tensor] = []
        calibrations: list[ClassCalibration] = []
        for class_index in range(prepared.num_classes):
            class_mask = train_labels == class_index
            class_features = train_embedding_t[class_mask]
            generator = torch.Generator(device=device)
            generator.manual_seed(1000 * m + class_index)
            class_centers, counts = kmeans(class_features, m, args.kmeans_iters, generator)
            sizes = counts.cpu().numpy()
            active = sizes >= args.min_cluster_size
            if not np.any(active):
                active = np.ones_like(active, dtype=bool)
            centers.append(class_centers[torch.from_numpy(active).to(device)])
            own_distances = (
                torch.cdist(class_features, centers[-1]).min(dim=1).values.cpu().numpy()
            )
            calibrations.append(fit_weibull_tail(own_distances, evt_config, class_index))
            cluster_rows.append(
                {
                    "M": m,
                    "class_name": prepared.known_classes[class_index],
                    "n_train_sample": int(class_mask.sum()),
                    "n_clusters_fit": int(m),
                    "n_clusters_active": int(active.sum()),
                    "min_cluster_size": int(sizes.min()),
                    "median_cluster_size": float(np.median(sizes)),
                    "mean_own_distance": float(own_distances.mean()),
                    "fit_status": calibrations[-1].diagnostics["status"],
                }
            )
        timings[f"M{m}_fit"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        val_scores, _ = score_mixture(val_embedding, centers, calibrations, device, batch_size, "empirical")
        known_scores, known_compat = score_mixture(known_embedding, centers, calibrations, device, batch_size, "empirical")
        unknown_scores_arr, _ = score_mixture(unknown_embedding, centers, calibrations, device, batch_size, "empirical")
        timings[f"M{m}_scoring"] = time.perf_counter() - t0

        threshold_info = calibrate_threshold(val_scores, config.threshold_target)
        for subset, k_mask, u_mask in (
            ("full", np.ones_like(dedup_known), np.ones_like(dedup_unknown)),
            ("dedup", dedup_known, dedup_unknown),
        ):
            k_scores = known_scores[k_mask]
            u_scores = unknown_scores_arr[u_mask]
            metrics = detection_metrics(k_scores, u_scores, threshold_info["threshold"])
            sweep_rows.append(
                {
                    "M": m,
                    "subset": subset,
                    "known_macro_f1": macro_f1,
                    "unknown_auroc": metrics["auroc"],
                    "unknown_average_precision": metrics["average_precision"],
                    "oscr_auc": fast_oscr(k_scores, known_pred[k_mask] == known_y[k_mask], u_scores),
                    "tpr_at_5fpr_test_roc": metrics["tpr_at_5fpr"],
                    "validation_threshold": threshold_info["threshold"],
                    "known_rejection_test": metrics["known_rejection_at_threshold"],
                    "unknown_detection_test": metrics["unknown_detection_at_threshold"],
                    "disagreement_vs_original": float(
                        (known_compat[k_mask] != known_pred[k_mask]).mean()
                    ),
                    "n_known": int(k_scores.size),
                    "n_unknown": int(u_scores.size),
                }
            )
            if subset == "full":
                for class_name in sorted(set(unknown_names.tolist())):
                    cls_mask = unknown_names == class_name
                    scores_c = u_scores[cls_mask[u_mask]]
                    y_true = np.concatenate([np.zeros(k_scores.size, np.int8), np.ones(scores_c.size, np.int8)])
                    y_score = np.concatenate([k_scores, scores_c])
                    unknown_rows.append(
                        {
                            "M": m,
                            "unknown_class": class_name,
                            "n_samples": int(cls_mask.sum()),
                            "auroc": float(roc_auc_score(y_true, y_score)),
                            "average_precision": float(average_precision_score(y_true, y_score)),
                            "detection_at_global_threshold": float(
                                (scores_c > threshold_info["threshold"]).mean()
                            ),
                        }
                    )
                for class_index, class_name in enumerate(prepared.known_classes):
                    cls_mask = known_y == class_index
                    rejection_rows.append(
                        {
                            "M": m,
                            "known_class": class_name,
                            "n_samples": int(cls_mask.sum()),
                            "false_rejection_rate": float(
                                (known_scores[cls_mask] > threshold_info["threshold"]).mean()
                            ),
                        }
                    )
        logger.info(
            "M=%d 完成：AUROC=%.4f AP=%.4f OSCR=%.4f TPR@5%%=%.4f det=%.4f（full）",
            m, sweep_rows[-2]["unknown_auroc"], sweep_rows[-2]["unknown_average_precision"],
            sweep_rows[-2]["oscr_auc"], sweep_rows[-2]["tpr_at_5fpr_test_roc"],
            sweep_rows[-2]["unknown_detection_test"],
        )
        del centers, calibrations
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sweep = pd.DataFrame(sweep_rows)
    clusters = pd.DataFrame(cluster_rows)
    unknown_table = pd.DataFrame(unknown_rows)
    rejection_table = pd.DataFrame(rejection_rows)
    sweep.to_csv(out_root / "m_sweep.csv", index=False)
    clusters.to_csv(out_root / "cluster_diagnostics.csv", index=False)
    unknown_table.to_csv(out_root / "unknown_per_class.csv", index=False)
    rejection_table.to_csv(out_root / "known_rejection.csv", index=False)
    save_json(
        {
            "checkpoint": args.checkpoint,
            "m_values": list(args.m_values),
            "per_class_cap": args.per_class_cap,
            "min_cluster_size": args.min_cluster_size,
            "evt_config": evt_config.to_dict(),
            "macro_f1": macro_f1,
            "timings_seconds": timings,
            "dedup_mask": str(args.dedup_mask) if args.dedup_mask else None,
            "notes": [
                "d_c(x) = 到本类最近子原型的距离；r_c = S_c(d_c)；s = 1 - max_c r_c。",
                "子原型与校准仅用已知训练集；阈值仅用已知验证集。",
                "dedup 子集由 kNN 距离为 0 的掩码给出，是特征重复的下界。",
            ],
        },
        out_root / "run_manifest.json",
    )
    print("\n=== M 扫描 ===")
    print(sweep.to_string(index=False))
    logger.info("产物目录：%s", out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
