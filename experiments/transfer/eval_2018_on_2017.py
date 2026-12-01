"""用 CICIDS2018 Protocol A 冻结模型，在全部 CICIDS2017 上做开集迁移评测。不训练。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from baseline_metrics import binary_unknown_detection_metrics_continuous
from train_baselines import _strip_roc_curve
from baselines.detectors import (
    DeepKNNScorer,
    RawMahalanobisDetector,
    SharedMahalanobisScorer,
    score_energy,
    score_maxlogit,
    score_msp,
)
from baselines.mlp import BaselineMLP
from config import (
    ALL_CICIDS2017_LABELS,
    FEATURE_TO_GROUP,
    GROUP_ORDER,
    ExperimentConfig,
)
from dataset import (
    FeaturePreprocessor,
    FeatureSchema,
    _build_group_ids,
    _group_aware_split,
    discover_csv_files,
    inspect_csv_header,
    read_and_clean_csv,
)
from group_splice import GroupSpliceNet
from train_group_splice import MODEL_NAME, score_numpy
from utils import configure_console_utf8, configure_logger, resolve_device, save_json


def gpu_mahalanobis(detector: RawMahalanobisDetector, features: np.ndarray, device: torch.device):
    if device.type != "cuda":
        return detector.min_squared_mahalanobis(features)
    precision = torch.as_tensor(detector.precision, dtype=torch.float64, device=device)
    means = torch.as_tensor(detector.class_means, dtype=torch.float64, device=device)
    mean_proj = means @ precision
    mean_quad = (mean_proj * means).sum(dim=1)
    distances = np.empty(len(features), dtype=np.float64)
    predictions = np.empty(len(features), dtype=np.int64)
    for start in range(0, len(features), 32768):
        block = torch.as_tensor(features[start:start + 32768], dtype=torch.float64, device=device)
        quadratic = ((block @ precision) * block).sum(dim=1, keepdim=True)
        best, pred = (quadratic - 2.0 * (block @ mean_proj.T) + mean_quad).min(dim=1)
        distances[start:start + len(block)] = best.cpu().numpy()
        predictions[start:start + len(block)] = pred.cpu().numpy()
    return distances, predictions


def gpu_knn(scorer: DeepKNNScorer, features: np.ndarray, device: torch.device, chunk: int = 512) -> np.ndarray:
    if device.type != "cuda":
        return scorer.score(features, query_chunk=min(chunk, 128))
    data = np.asarray(features, dtype=np.float64)
    data = data / np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-12)
    ref = torch.as_tensor(scorer.reference_features, dtype=torch.float64, device=device)
    k = min(int(scorer.k), len(ref))
    if k < 1:
        raise ValueError("Deep kNN 参考库为空")
    result = np.empty(len(data), dtype=np.float64)
    for start in range(0, len(data), chunk):
        query = torch.as_tensor(data[start:start + chunk], dtype=torch.float64, device=device)
        kth_dot = torch.topk(query @ ref.T, k=k, dim=1, largest=True, sorted=True).values[:, -1]
        result[start:start + len(query)] = torch.sqrt(torch.clamp(2.0 - 2.0 * kth_dot, min=0.0)).cpu().numpy()
    return result

# 2017 规范名 -> 2018 Protocol A 已知类。DDoS 对应周五下午 LOIC，不是 HOIC。
KNOWN_2017_TO_2018 = {
    "BENIGN": "Benign",
    "DoS Hulk": "DoS attacks-Hulk",
    "DoS GoldenEye": "DoS attacks-GoldenEye",
    "DoS Slowhttptest": "DoS attacks-SlowHTTPTest",
    "FTP-Patator": "FTP-BruteForce",
    "SSH-Patator": "SSH-Bruteforce",
    "DDoS": "DDoS attacks-LOIC-HTTP",
}

# 与 2018 协议 A 未知类对齐。只进测试，不进已知组划分。
PROTOCOL_UNKNOWN_2017 = (
    "Bot",
    "Web Attack-Brute Force",
    "Web Attack-XSS",
    "Infiltration",
)

# 不进主指标。PortScan 没有 2018 对应类，混进未知会占掉绝大多数未知样本。
# slowloris / Heartbleed / SQLi 也不在 2018 协议 A 的已知或未知表里。
EXCLUDED_FROM_PRIMARY_2017 = (
    "PortScan",
    "DoS slowloris",
    "Heartbleed",
    "Web Attack-Sql Injection",
)


def schema_from_names(names: tuple[str, ...], group_dims: tuple[int, ...]) -> FeatureSchema:
    grouped: dict[str, list[str]] = {group: [] for group in GROUP_ORDER}
    for name in names:
        grouped[FEATURE_TO_GROUP[name]].append(name)
    dims = tuple(len(grouped[group]) for group in GROUP_ORDER)
    if dims != tuple(int(v) for v in group_dims):
        raise ValueError(f"冻结包 group_dims={group_dims} 与特征名分组 {dims} 不一致。")
    return FeatureSchema(
        feature_names=names,
        group_features={group: tuple(grouped[group]) for group in GROUP_ORDER},
        group_dims=dims,
        feature_hash=FeatureSchema.compute_hash(names),
        input_dim=len(names),
        missing_groups=tuple(group for group in GROUP_ORDER if not grouped[group]),
        optional_environment_features=(),
    )


def load_2017_with_2018_schema(data_dir: Path, schema: FeatureSchema, logger: Any):
    config = ExperimentConfig(
        data_dir=data_dir,
        dataset="CICIDS2017",
        known_classes=ALL_CICIDS2017_LABELS,
        unknown_classes=(),
        materialize_test_splits=False,
        make_figures=False,
    )
    files = discover_csv_files(data_dir)
    logger.info("发现 %d 个 2017 CSV", len(files))
    frames = []
    missing_features: dict[str, list[str]] = {}
    for path in files:
        info = inspect_csv_header(path)
        frame, stats = read_and_clean_csv(info, schema, ALL_CICIDS2017_LABELS, (), config)
        missing_features[path.name] = list(stats.get("feature_missing_in_file", []))
        logger.info(
            "%s 保留 %d 行，缺失字段 %s",
            path.name,
            len(frame),
            stats.get("feature_missing_in_file") or "无",
        )
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise RuntimeError("2017 CSV 没有读到任何带标签样本。")
    import pandas as pd

    return pd.concat(frames, ignore_index=True), missing_features


def partition_roles(raw_2017: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """已知、协议未知、主指标排除三类互斥。未登记的标签直接报错。"""

    labels = np.asarray(raw_2017, dtype=object)
    known = np.isin(labels, list(KNOWN_2017_TO_2018))
    protocol_unknown = np.isin(labels, list(PROTOCOL_UNKNOWN_2017))
    excluded = np.isin(labels, list(EXCLUDED_FROM_PRIMARY_2017))
    covered = known | protocol_unknown | excluded
    if not bool(covered.all()):
        missing = sorted(set(map(str, labels[~covered])))
        raise ValueError(f"2017 标签没有划分角色：{missing}")
    if int((known & protocol_unknown).sum() + (known & excluded).sum() + (protocol_unknown & excluded).sum()):
        raise ValueError("2017 标签角色重叠。")
    return known, protocol_unknown, excluded


def known_group_test_positions(
    frame: Any,
    known_mask: np.ndarray,
    schema: FeatureSchema,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """已知类按来源文件分组留出测试集。无时间戳时用 1024 行记录块，不宣称 30 秒箱。"""

    known_positions = np.flatnonzero(known_mask)
    if known_positions.size == 0:
        raise ValueError("没有可划分的已知样本。")
    local_names = tuple(KNOWN_2017_TO_2018)
    local_index = {name: i for i, name in enumerate(local_names)}
    raw_labels = frame["_label_canonical"].to_numpy(dtype=object)
    local_y = np.fromiter(
        (local_index[str(raw_labels[i])] for i in known_positions),
        dtype=np.int64,
        count=known_positions.size,
    )
    config = ExperimentConfig(
        dataset="CICIDS2017",
        known_classes=local_names,
        unknown_classes=PROTOCOL_UNKNOWN_2017,
        seed=seed,
        split_strategy="group",
        group_key="time",
        group_time_bin_seconds=30,
        materialize_test_splits=False,
        make_figures=False,
    )
    group_ids, group_meta = _build_group_ids(
        frame, known_positions, config, schema.feature_names
    )
    local_positions, split_info = _group_aware_split(
        group_ids[known_positions], local_y, len(local_names), config
    )
    if any(split_info.get("group_overlap", {}).values()):
        raise RuntimeError(f"已知组划分相交：{split_info.get('group_overlap')}")
    test_positions = np.sort(known_positions[local_positions["test"]])
    report = {
        "seed": seed,
        "group_type": group_meta.get("group_type"),
        "timestamp_available_in_all_files": group_meta.get("timestamp_available_in_all_files"),
        "proxy_block_rows": group_meta.get("proxy_block_rows"),
        "time_bin_seconds_requested": group_meta.get("time_bin_seconds"),
        "caveat": group_meta.get("caveat"),
        "group_overlap": split_info.get("group_overlap"),
        "n_known_train": int(local_positions["train"].size),
        "n_known_val": int(local_positions["val"].size),
        "n_known_test": int(test_positions.size),
        "known_test_not_used_for_fitting": True,
    }
    return test_positions, report


def map_labels(raw_2017: np.ndarray, known_2018: list[str]) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    index = {name: i for i, name in enumerate(known_2018)}
    mapped = np.full(len(raw_2017), -1, dtype=np.int64)
    counts: dict[str, int] = {}
    for i, label in enumerate(raw_2017):
        name = str(label)
        counts[name] = counts.get(name, 0) + 1
        target = KNOWN_2017_TO_2018.get(name)
        if target is not None and target in index:
            mapped[i] = index[target]
    return mapped, mapped >= 0, counts


def classification_block(labels: np.ndarray, predictions: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    present = sorted(set(labels.tolist()))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=np.arange(len(class_names)), average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1_all_eight": float(
            f1_score(labels, predictions, labels=np.arange(len(class_names)), average="macro", zero_division=0)
        ),
        "macro_f1_present_in_2017": float(
            f1_score(labels, predictions, labels=present, average="macro", zero_division=0)
        ),
        "per_class": {
            class_names[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(class_names))
        },
    }


def detection_block(known_scores: np.ndarray, unknown_scores: np.ndarray, threshold: float,
                    unknown_names: np.ndarray) -> dict[str, Any]:
    overall = _strip_roc_curve(
        binary_unknown_detection_metrics_continuous(known_scores, unknown_scores, threshold)
    )
    per_class = {}
    for name in sorted(set(map(str, unknown_names))):
        family = unknown_scores[unknown_names == name]
        per_class[name] = _strip_roc_curve(
            binary_unknown_detection_metrics_continuous(known_scores, family, threshold)
        )
        per_class[name]["n_unknown"] = int(family.size)
    aurocs = [row["auroc"] for row in per_class.values() if row.get("auroc") is not None]
    return {
        "overall": overall,
        "per_unknown_class": per_class,
        "macro_auroc": float(np.mean(aurocs)) if aurocs else None,
    }


def evaluate_gsn(bundle: dict[str, Any], features: np.ndarray, known_mask: np.ndarray,
                 mapped: np.ndarray, raw_labels: np.ndarray, device: torch.device) -> dict[str, Any]:
    model = GroupSpliceNet(
        tuple(int(v) for v in bundle["group_dims"]),
        int(bundle["num_classes"]),
        embed_dim=int(bundle["embed_dim"]),
    ).to(device)
    model.load_state_dict(bundle["state_dict"])
    scores = score_numpy(model, features, device, 65536)
    known_y = mapped[known_mask]
    known_pred = scores["predictions"][known_mask]
    unknown_names = raw_labels[~known_mask]
    threshold = float(bundle["thresholds"]["unknown_threshold"])
    return {
        "method": "GroupSpliceNet",
        "known": classification_block(known_y, known_pred, list(bundle["known_classes"])),
        "open_set": detection_block(
            scores["unknown_score"][known_mask],
            scores["unknown_score"][~known_mask],
            threshold,
            unknown_names,
        ),
        "best_epoch": bundle.get("best_epoch"),
        "best_val_macro_f1": bundle.get("best_val_macro_f1"),
    }


def evaluate_baselines(bundle: dict[str, Any], features: np.ndarray, known_mask: np.ndarray,
                       mapped: np.ndarray, raw_labels: np.ndarray, device: torch.device) -> dict[str, Any]:
    raw = RawMahalanobisDetector.from_dict(bundle["raw_mahalanobis"])
    mlp = BaselineMLP(
        int(bundle["mlp"]["input_dim"]),
        int(bundle["mlp"]["num_classes"]),
        hidden_dims=tuple(bundle["mlp"]["hidden_dims"]),
    )
    mlp.load_state_dict(bundle["mlp"]["state_dict"])
    mlp.to(device)
    maha = SharedMahalanobisScorer(RawMahalanobisDetector.from_dict(bundle["embedding_mahalanobis"]))
    knn = DeepKNNScorer.from_dict(bundle["deep_knn"])
    raw_dist, raw_pred = gpu_mahalanobis(raw, features, device)
    logits, pen = mlp.predict_logits_and_penultimate(features, device, 4096)
    mlp_pred = logits.argmax(axis=1)
    score_map = {
        "Raw Mahalanobis": raw_dist,
        "CE-MLP + MSP": score_msp(logits),
        "CE-MLP + MaxLogit": score_maxlogit(logits),
        "CE-MLP + Energy": score_energy(logits),
        "CE-MLP + Mahalanobis": maha.score(pen),
        "CE-MLP + Deep kNN": gpu_knn(knn, pen, device),
    }
    pred_map = {
        "Raw Mahalanobis": raw_pred,
        "CE-MLP + MSP": mlp_pred,
        "CE-MLP + MaxLogit": mlp_pred,
        "CE-MLP + Energy": mlp_pred,
        "CE-MLP + Mahalanobis": mlp_pred,
        "CE-MLP + Deep kNN": mlp_pred,
    }
    known_y = mapped[known_mask]
    unknown_names = raw_labels[~known_mask]
    methods = {}
    for name, values in score_map.items():
        threshold = float(bundle["calibration"][name]["threshold"])
        methods[name] = {
            "known": classification_block(known_y, pred_map[name][known_mask], list(bundle["known_classes"])),
            "open_set": detection_block(values[known_mask], values[~known_mask], threshold, unknown_names),
        }
    return {
        "mlp_best_epoch": bundle["mlp"]["best_epoch"],
        "mlp_best_val_macro_f1": bundle["mlp"]["best_val_macro_f1"],
        "methods": methods,
    }


def main(argv: list[str] | None = None) -> int:
    configure_console_utf8()
    parser = argparse.ArgumentParser(
        description="2018 冻结模型在 CICIDS2017 留出测试组上做开集迁移评测。不训练。"
    )
    parser.add_argument("--gsn-bundle", type=Path, required=True)
    parser.add_argument("--baseline-bundle", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("transfer_2017", log_file=args.output_dir / "eval.log")
    device = resolve_device(args.device)
    gsn = torch.load(args.gsn_bundle, map_location="cpu", weights_only=False)
    if gsn.get("model_name") != MODEL_NAME:
        raise SystemExit(f"不是 GroupSpliceNet 冻结包：{gsn.get('model_name')}")
    baseline = torch.load(args.baseline_bundle, map_location="cpu", weights_only=False)
    preprocessor = FeaturePreprocessor.from_dict(gsn["preprocessor"])
    schema = schema_from_names(tuple(preprocessor.feature_names), tuple(gsn["group_dims"]))
    frame, missing = load_2017_with_2018_schema(args.data_dir, schema, logger)
    labels = frame["_label_canonical"].to_numpy(dtype=object)
    known_mask, protocol_unknown_mask, excluded_mask = partition_roles(labels)
    test_positions, split_report = known_group_test_positions(frame, known_mask, schema)
    eval_positions = np.concatenate([
        test_positions,
        np.flatnonzero(protocol_unknown_mask),
        np.flatnonzero(excluded_mask),
    ])
    raw = frame.iloc[eval_positions][list(schema.feature_names)].to_numpy(dtype=np.float32, copy=True)
    transformed, transform_report = preprocessor.transform(raw, "cicids2017_group_test")
    labels = labels[eval_positions]
    mapped, known_mask, counts = map_labels(labels, list(gsn["known_classes"]))
    _, protocol_unknown_mask, excluded_mask = partition_roles(labels)
    if int(known_mask.sum()) != int(test_positions.size):
        raise RuntimeError("留出测试组与已知标签数量不一致。")
    if int((known_mask & protocol_unknown_mask).sum()) != 0:
        raise RuntimeError("已知测试组与协议未知类重叠。")
    logger.info(
        "2017 留出测试 known_test=%d protocol_unknown=%d excluded=%d group_type=%s",
        int(known_mask.sum()),
        int(protocol_unknown_mask.sum()),
        int(excluded_mask.sum()),
        split_report.get("group_type"),
    )
    primary_keep = known_mask | protocol_unknown_mask
    gsn_primary = evaluate_gsn(
        gsn, transformed[primary_keep], known_mask[primary_keep], mapped[primary_keep],
        labels[primary_keep], device,
    )
    baseline_primary = evaluate_baselines(
        baseline, transformed[primary_keep], known_mask[primary_keep], mapped[primary_keep],
        labels[primary_keep], device,
    )
    extra = None
    if int(excluded_mask.sum()) > 0:
        extra_keep = known_mask | excluded_mask
        extra = {
            "classes": list(EXCLUDED_FROM_PRIMARY_2017),
            "group_splice": evaluate_gsn(
                gsn, transformed[extra_keep], known_mask[extra_keep], mapped[extra_keep],
                labels[extra_keep], device,
            )["open_set"],
            "baselines": {
                name: block["open_set"]
                for name, block in evaluate_baselines(
                    baseline, transformed[extra_keep], known_mask[extra_keep],
                    mapped[extra_keep], labels[extra_keep], device,
                )["methods"].items()
            },
        }
    payload = {
        "task": "transfer_open_set_group_heldout",
        "source": "CICIDS2018_Protocol_A_LW4",
        "target": "CICIDS2017_known_group_test",
        "known_2017_to_2018": KNOWN_2017_TO_2018,
        "protocol_unknown_2017": list(PROTOCOL_UNKNOWN_2017),
        "excluded_from_primary_2017": list(EXCLUDED_FROM_PRIMARY_2017),
        "split": split_report,
        "missing_features": missing,
        "transform_report": transform_report,
        "label_counts_scored": counts,
        "n_known_test": int(known_mask.sum()),
        "n_protocol_unknown": int(protocol_unknown_mask.sum()),
        "n_excluded": int(excluded_mask.sum()),
        "note": (
            "不在 2017 上训练，也不用 2017 重拟合预处理或阈值。"
            "已知类只评组划分留出的测试组；训练组和验证组不打分。"
            "2017 CSV 没有 Timestamp，分组是来源文件加 1024 行记录块，不是 30 秒时间箱。"
            "主未知类只含 Bot、Web 暴力破解、XSS、Infiltration。"
            "PortScan、DoS slowloris、Heartbleed、SQLi 另报，不进入主 AUROC。"
            "DDoS 映射为 DDoS attacks-LOIC-HTTP。Protocol 列按 2018 训练集中位数填补。"
        ),
        "group_splice": gsn_primary,
        "baselines": baseline_primary,
        "excluded_open_set": extra,
    }
    save_json(payload, args.output_dir / "metrics.json")
    gsn_open = payload["group_splice"]["open_set"]["overall"]
    knn_open = payload["baselines"]["methods"]["CE-MLP + Deep kNN"]["open_set"]["overall"]
    logger.info(
        "完成 GSN acc=%.4f f1_present=%.4f auroc=%s  DeepkNN auroc=%s",
        payload["group_splice"]["known"]["accuracy"],
        payload["group_splice"]["known"]["macro_f1_present_in_2017"],
        gsn_open.get("auroc"),
        knn_open.get("auroc"),
    )
    print(json.dumps({
        "output": str(args.output_dir / "metrics.json"),
        "n_known_test": payload["n_known_test"],
        "n_protocol_unknown": payload["n_protocol_unknown"],
        "n_excluded": payload["n_excluded"],
        "group_type": split_report.get("group_type"),
        "gsn_auroc": gsn_open.get("auroc"),
        "deep_knn_auroc": knn_open.get("auroc"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
