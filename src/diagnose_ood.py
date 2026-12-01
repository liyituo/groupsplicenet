"""开集评分诊断 v2：kNN 系列 + 原始特征对照 + 逐未知类 AUROC（不重训）。

v1 已确认：证据/Vacuity 类分数接近随机（AUROC≈0.53），但嵌入空间的
kNN 距离达到 0.867。本脚本进一步回答两件事：

    1. k 与参考集规模对 kNN 的影响（k=1/5/10/20/50）；
    2. 原始 71 维特征空间的 kNN 是否同样有效——若同样有效，则增益来自
       数据本身而非编码器；
    3. 每个未知攻击类单独的 kNN AUROC，避免被大类平均。

用法：
    python diagnose_ood.py --dataset CICIDS2018 --data-dir data/raw \
        --protocol A --split-strategy group --group-time-bin-seconds 30 \
        --seeds 42 --device cuda --batch-size 4096 --no-figures
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from cli_common import add_common_arguments, build_config_and_paths
from dataset import CICIDSDataModule
from engine import load_checkpoint
from model import PGEMiTAProtoNet
from utils import configure_console_utf8, configure_logger, resolve_device, seed_everything

K_LIST = (1, 5, 10, 20, 50)
SCORE_NAMES = (
    "knn1",
    "knn5",
    "knn10",
    "knn20",
    "knn50",
    "raw_knn10",
    "neg_msp",
    "vacuity",
    "min_dist",
    "dist_ratio",
    "neg_margin",
    "maha_min",
    "class_z_min",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="kNN 开集评分诊断（复用已训练 checkpoint，不重训）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_arguments(parser)
    parser.add_argument("--checkpoint-tag", default="model_best")
    parser.add_argument("--knn-ref-per-class", type=int, default=15000)
    parser.add_argument("--max-known", type=int, default=0)
    parser.add_argument("--max-unknown", type=int, default=0)
    return parser


def _knn_means(
    queries: torch.Tensor, reference: torch.Tensor, ks: tuple[int, ...], chunk: int = 20000
) -> dict[int, torch.Tensor]:
    """返回每个 k 对应的前 k 近邻平均距离。"""

    k_max = max(ks)
    keep: torch.Tensor | None = None
    for start in range(0, reference.shape[0], chunk):
        block = reference[start : start + chunk]
        distances = torch.cdist(queries, block)
        keep = distances if keep is None else torch.cat([keep, distances], dim=1)
        if keep.shape[1] > 2 * k_max:
            keep = keep.topk(k_max, dim=1, largest=False).values
    assert keep is not None
    values = keep.topk(min(k_max, keep.shape[1]), dim=1, largest=False).values
    cumulative = values.cumsum(dim=1)
    out: dict[int, torch.Tensor] = {}
    for k in ks:
        if k <= values.shape[1]:
            out[k] = cumulative[:, k - 1] / float(k)
    return out


def _class_reference(
    model: PGEMiTAProtoNet,
    prepared: Any,
    device: torch.device,
    batch_size: int,
    per_class: int,
    logger: Any,
) -> tuple[np.ndarray, torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    """分层抽样已知训练集，返回索引、嵌入参考、每类对角方差、d² 统计、标签。"""

    rng = np.random.default_rng(20261026)
    indices: list[np.ndarray] = []
    for class_index in range(prepared.num_classes):
        pool = np.flatnonzero(prepared.y_train == class_index)
        indices.append(rng.choice(pool, size=min(per_class, pool.size), replace=False))
    selected = np.sort(np.concatenate(indices))
    logger.info("参考集：%d 条已知训练样本（每类上限 %d）", selected.size, per_class)

    embeddings: list[np.ndarray] = []
    for start in range(0, selected.size, batch_size):
        batch = torch.from_numpy(prepared.X_train[selected[start : start + batch_size]])
        batch = batch.to(device, non_blocking=True)
        with torch.no_grad():
            outputs = model(batch, return_attention=False)
        embeddings.append(outputs["embedding"].float().cpu().numpy())
    ref_embedding = np.concatenate(embeddings, axis=0)
    ref_labels = prepared.y_train[selected].astype(np.int64)

    features = ref_embedding.astype(np.float64)
    prototypes = model.prototype_layer.normalized_prototypes().detach().float().cpu().numpy()
    prototypes = prototypes.astype(np.float64)
    variance = np.ones((prepared.num_classes, ref_embedding.shape[1]), dtype=np.float64)
    mean_d2 = np.zeros(prepared.num_classes, dtype=np.float64)
    std_d2 = np.ones(prepared.num_classes, dtype=np.float64)
    for class_index in range(prepared.num_classes):
        mask = ref_labels == class_index
        if not mask.any():
            continue
        block = features[mask]
        variance[class_index] = block.var(axis=0) + 1e-3
        d2 = ((block - prototypes[class_index]) ** 2).sum(axis=1)
        mean_d2[class_index] = float(d2.mean())
        std_d2[class_index] = float(d2.std() + 1e-6)

    return (
        selected,
        torch.from_numpy(ref_embedding).to(device),
        variance.astype(np.float32),
        np.stack([mean_d2, std_d2], axis=1).astype(np.float32),
        ref_labels,
    )


def _score_split(
    model: PGEMiTAProtoNet,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
    knn_ref: torch.Tensor,
    raw_ref: torch.Tensor,
    variance: np.ndarray,
    class_stats: np.ndarray,
) -> dict[str, np.ndarray]:
    prototypes = model.prototype_layer.normalized_prototypes().detach().float().cpu().numpy()
    prototypes_t = torch.from_numpy(prototypes).to(device)
    var_t = torch.from_numpy(variance).to(device)
    stats_t = torch.from_numpy(class_stats).to(device)

    collected: dict[str, list[np.ndarray]] = {name: [] for name in SCORE_NAMES}
    collected["d1"] = []

    for start in range(0, len(features), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(features[start : start + batch_size]))
        batch = batch.to(device, non_blocking=True)
        with torch.no_grad():
            outputs = model(batch, return_attention=False)
            embedding = outputs["embedding"].float()
            distances = outputs["distances"].float()
            uncertainty = outputs["uncertainty"].float()
            probabilities = outputs["probabilities"].float()
            knn = _knn_means(embedding, knn_ref, K_LIST)
            raw_knn = _knn_means(batch.float(), raw_ref, (10,))[10]

            d_sorted, _ = torch.sort(distances, dim=1)
            d1 = d_sorted[:, 0]
            d2_second = d_sorted[:, 1] if d_sorted.shape[1] > 1 else d_sorted[:, 0] + 1e-6
            delta = embedding.unsqueeze(1) - prototypes_t.unsqueeze(0)
            maha = (delta.square() / var_t.unsqueeze(0)).sum(dim=-1).min(dim=1).values
            z = (distances - stats_t[:, 0]) / stats_t[:, 1]
            class_z = z.min(dim=1).values

            for k in K_LIST:
                collected[f"knn{k}"].append(knn[k].cpu().numpy())
            collected["raw_knn10"].append(raw_knn.cpu().numpy())
            collected["vacuity"].append(uncertainty.cpu().numpy())
            collected["min_dist"].append(d1.cpu().numpy())
            collected["dist_ratio"].append((d1 / d2_second.clamp_min(1e-9)).cpu().numpy())
            collected["neg_margin"].append((d1 - d2_second).cpu().numpy())
            collected["maha_min"].append(maha.cpu().numpy())
            collected["class_z_min"].append(class_z.cpu().numpy())
            collected["neg_msp"].append((-probabilities.max(dim=1).values).cpu().numpy())
            collected["d1"].append(d1.cpu().numpy())

    return {name: np.concatenate(values) for name, values in collected.items()}


def _fast_oscr(
    known_scores: np.ndarray, known_correct: np.ndarray, unknown_scores: np.ndarray
) -> float:
    n_known, n_unknown = known_scores.size, unknown_scores.size
    if n_known == 0 or n_unknown == 0:
        return float("nan")
    scores = np.concatenate([known_scores, unknown_scores])
    is_unknown = np.concatenate([np.zeros(n_known, dtype=bool), np.ones(n_unknown, dtype=bool)])
    correct = np.concatenate([np.asarray(known_correct, dtype=bool), np.zeros(n_unknown, dtype=bool)])
    order = np.argsort(scores, kind="stable")
    scores, is_unknown, correct = scores[order], is_unknown[order], correct[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(scores)) + 1])
    group_unknown = np.add.reduceat(is_unknown.astype(np.int64), starts)
    group_correct = np.add.reduceat(correct.astype(np.int64), starts)
    fpr = np.concatenate([[0.0], np.cumsum(group_unknown) / n_unknown])
    ccr = np.concatenate([[0.0], np.cumsum(group_correct) / n_known])
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(ccr, fpr))
    return float(np.sum((fpr[1:] - fpr[:-1]) * (ccr[1:] + ccr[:-1]) / 2.0))


def _auroc(known: np.ndarray, unknown: np.ndarray) -> float:
    y = np.concatenate([np.zeros(known.size, np.int8), np.ones(unknown.size, np.int8)])
    return float(roc_auc_score(y, np.concatenate([known, unknown])))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_console_utf8()
    config, seeds, run_root = build_config_and_paths(args)
    if len(seeds) != 1:
        raise SystemExit("diagnose_ood.py 一次只支持一个 seed。")
    logger = configure_logger(
        f"pge.mita.ood.{config.protocol}.{config.split_strategy}",
        log_file=run_root / "logs" / "ood_diagnosis.log",
    )
    device = resolve_device(config.device)
    seed_everything(config.seed, config.deterministic)
    batch_size = int(args.batch_size or 4096)
    logger.info("kNN 诊断开始 | device=%s | batch=%d", device, batch_size)

    started = time.perf_counter()
    prepared = CICIDSDataModule(config, logger=logger).prepare()
    logger.info(
        "数据就绪：known_test=%d unknown_test=%d val=%d (%.1fs)",
        prepared.X_known_test.shape[0],
        prepared.X_unknown_test.shape[0],
        prepared.X_val.shape[0],
        time.perf_counter() - started,
    )

    checkpoint_dir = run_root / "checkpoints" / f"seed_{config.seed}"
    model = PGEMiTAProtoNet(
        group_dims=prepared.schema.group_dims,
        num_classes=prepared.num_classes,
        config=config,
    ).to(device)
    load_checkpoint(
        checkpoint_dir / f"{args.checkpoint_tag}.pt",
        model,
        prepared,
        expected_known_classes=prepared.known_classes,
    )
    model.eval()

    selected, knn_ref, variance, class_stats, _ = _class_reference(
        model, prepared, device, batch_size, args.knn_ref_per_class, logger
    )
    raw_ref = torch.from_numpy(np.ascontiguousarray(prepared.X_train[selected])).float().to(device)

    rng = np.random.default_rng(config.seed)
    known_X = prepared.X_known_test
    known_y = prepared.y_known_test.astype(np.int64)
    unknown_X = prepared.X_unknown_test
    unknown_names = np.asarray(prepared.y_unknown_names, dtype=str)
    if args.max_known and known_X.shape[0] > args.max_known:
        take = rng.choice(known_X.shape[0], size=args.max_known, replace=False)
        known_X, known_y = known_X[take], known_y[take]
    if args.max_unknown and unknown_X.shape[0] > args.max_unknown:
        take = rng.choice(unknown_X.shape[0], size=args.max_unknown, replace=False)
        unknown_X, unknown_names = unknown_X[take], unknown_names[take]

    def run(features: np.ndarray, tag: str) -> dict[str, np.ndarray]:
        start = time.perf_counter()
        scores = _score_split(
            model, features, device, batch_size, knn_ref, raw_ref, variance, class_stats
        )
        logger.info("%s：%d 条，耗时 %.1fs", tag, features.shape[0], time.perf_counter() - start)
        return scores

    val_scores = run(prepared.X_val, "val")
    known_scores = run(known_X, "known_test")
    unknown_scores = run(unknown_X, "unknown_test")

    with torch.no_grad():
        known_pred = np.concatenate(
            [
                model(
                    torch.from_numpy(np.ascontiguousarray(known_X[start : start + batch_size])).to(device),
                    return_attention=False,
                )["predictions"].cpu().numpy()
                for start in range(0, len(known_X), batch_size)
            ]
        )

    correct = known_y == known_pred
    target = config.threshold_target
    unknown_classes = sorted(set(unknown_names.tolist()))
    rows = []
    for name in SCORE_NAMES:
        known_s = np.asarray(known_scores[name], dtype=np.float64)
        unknown_s = np.asarray(unknown_scores[name], dtype=np.float64)
        y = np.concatenate([np.zeros(known_s.size, np.int8), np.ones(unknown_s.size, np.int8)])
        y_score = np.concatenate([known_s, unknown_s])
        fpr, tpr, _ = roc_curve(y, y_score, drop_intermediate=False)
        valid = fpr <= target
        threshold = float(np.quantile(np.asarray(val_scores[name], np.float64), 1.0 - target))
        row = {
            "score": name,
            "auroc": _auroc(known_s, unknown_s),
            "aupr": float(average_precision_score(y, y_score)),
            "tpr_at_5fpr": float(tpr[valid].max()) if valid.any() else float("nan"),
            "oscr_auc": _fast_oscr(known_s, correct, unknown_s),
            "val_threshold": threshold,
            "known_rejection_test": float((known_s > threshold).mean()),
            "unknown_detection_test": float((unknown_s > threshold).mean()),
        }
        for class_name in unknown_classes:
            mask = unknown_names == class_name
            row[f"auroc_{class_name}"] = _auroc(known_s, unknown_s[mask])
        rows.append(row)

    table = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    logger.info("评分对比：\n%s", table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    stats_rows = []
    for tag, scores in (("known", known_scores), ("unknown", unknown_scores)):
        k10 = scores["knn10"]
        stats_rows.append(
            {
                "split": tag,
                "knn10_mean": float(k10.mean()),
                "knn10_median": float(np.median(k10)),
                "knn10_q05": float(np.quantile(k10, 0.05)),
                "knn10_q95": float(np.quantile(k10, 0.95)),
                "d1_mean": float(scores["d1"].mean()),
                "vacuity_mean": float(scores["vacuity"].mean()),
            }
        )
    dist_table = pd.DataFrame(stats_rows)
    logger.info("分布：\n%s", dist_table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

    out_dir = run_root / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "ood_score_comparison.csv", index=False)
    dist_table.to_csv(out_dir / "ood_distance_stats.csv", index=False)
    np.savez_compressed(
        out_dir / "ood_scores_sample.npz",
        val_knn10=val_scores["knn10"].astype(np.float32),
        known_knn10=known_scores["knn10"].astype(np.float32),
        unknown_knn10=unknown_scores["knn10"].astype(np.float32),
        unknown_names=unknown_names,
        known_d1=known_scores["d1"].astype(np.float32),
        unknown_d1=unknown_scores["d1"].astype(np.float32),
    )
    logger.info("诊断完成：%s", out_dir)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    print(dist_table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
