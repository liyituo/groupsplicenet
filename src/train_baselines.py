"""独立开集基线：Protocol A 对齐的 Raw Mahalanobis、CE-MLP 分数族与 XGBoost。

用法::

    # 合成冒烟（无真实 CSV）
    python train_baselines.py smoke-test

    # 拟合 + 评测（真实数据）
    python train_baselines.py fit --data-dir data/raw --seed 42 \\
        --output-dir outputs/baselines/CICIDS2018_A_time30/seed_42

    python train_baselines.py evaluate --bundle outputs/baselines/CICIDS2018_A_time30/seed_42/freeze_bundle.pt \\
        --data-dir data/raw --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from baseline_metrics import (
    binary_unknown_detection_metrics_continuous,
    known_macro_f1_with_rejection,
    macro_auroc_from_per_class,
    per_unknown_class_metrics_continuous,
)
from baselines.detectors import (
    DeepKNNScorer,
    RawMahalanobisDetector,
    SharedMahalanobisScorer,
    build_reference_bank,
    score_energy,
    score_maxlogit,
    score_msp,
)
from baselines.mlp import BaselineMLP, train_baseline_mlp
from config import ExperimentConfig, canonicalize_label
from data_artifacts import load_split_summary, save_manifest_notice
from train_group_splice import p95_threshold_numpy
from utils import configure_console_utf8, configure_logger, resolve_device, save_json, seed_everything

HISTORICAL_KNOWN_MACRO_F1 = 0.9164
BASELINE_OUTPUT_STEM = "CICIDS2018_A_time30"

SCORE_METHODS = (
    "Raw Mahalanobis",
    "CE-MLP + MSP",
    "CE-MLP + MaxLogit",
    "CE-MLP + Energy",
    "CE-MLP + Mahalanobis",
    "CE-MLP + Deep kNN",
    "XGBoost + MSP",
)


@dataclass
class ScoreBundle:
    name: str
    unknown_scores: np.ndarray
    predictions: np.ndarray
    threshold: float
    val_known_rejection_rate: float


def _baseline_config(args: argparse.Namespace, seed: int) -> ExperimentConfig:
    """与 ``train_group_splice.main`` 中 ``ExperimentConfig(...)`` 字段保持一致（开集数据协议）。"""

    known = _canonicalize_list(args.known_classes)
    unknown = _canonicalize_list(args.unknown_classes)
    return ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        dataset=args.dataset,
        protocol=args.protocol,
        rotation=args.rotation,
        known_classes=known,
        unknown_classes=unknown,
        seed=seed,
        split_strategy=args.split_strategy,
        group_key=args.group_key,
        group_time_bin_seconds=args.group_time_bin_seconds,
        include_destination_port=args.include_destination_port,
        allow_missing_groups=args.allow_missing_groups,
        use_log1p=not args.no_log1p,
        materialize_test_splits=False,
        max_epochs=getattr(args, "epochs", 30),
        batch_size=getattr(args, "batch_size", 512),
        learning_rate=getattr(args, "learning_rate", 1e-3),
        patience=getattr(args, "patience", 8),
        device=args.device,
        smoke_test=args.smoke_test,
        make_figures=False,
    )


def _parse_reference_split_counts(log_path: Path) -> dict[str, int] | None:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"划分完成：train=(\d+), val=(\d+)", text)
    if not match:
        return None
    return {"train": int(match.group(1)), "val": int(match.group(2))}


def _verify_split_alignment(
    prepared: Any,
    *,
    reference_log: Path | None,
    logger: Any,
) -> dict[str, Any]:
    actual = {"train": int(prepared.X_train.shape[0]), "val": int(prepared.X_val.shape[0])}
    report: dict[str, Any] = {
        "actual": actual,
        "feature_hash": prepared.schema.feature_hash,
        "known_classes": list(prepared.known_classes),
        "unknown_classes": list(prepared.unknown_classes),
        "group_time_bin_seconds": prepared.config.group_time_bin_seconds,
        "split_strategy": prepared.config.split_strategy,
        "seed": prepared.config.seed,
        "aligned_with_reference": None,
    }
    if reference_log is None:
        return report
    expected = _parse_reference_split_counts(reference_log)
    if expected is None:
        logger.warning("参考日志中未找到划分完成行：%s", reference_log)
        report["reference_log"] = str(reference_log)
        return report
    report["expected_from_reference"] = expected
    report["aligned_with_reference"] = expected == actual
    if expected != actual:
        raise RuntimeError(
            f"基线划分与参考运行不一致：期望 train/val={expected}，实际 {actual}。"
            "请核对 seed、时间箱与 data-dir。"
        )
    logger.info("划分与参考运行一致：train=%d val=%d", actual["train"], actual["val"])
    return report


def _canonicalize_list(values: list[str] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    resolved = []
    for value in values:
        name = canonicalize_label(value)
        if name is None:
            raise ValueError(f"无法识别的类别：{value}")
        resolved.append(name)
    return tuple(resolved)


def _load_train_val(config: ExperimentConfig, logger: Any):
    from dataset import CICIDSDataModule

    module = CICIDSDataModule(config, logger=logger)
    prepared = module.prepare()
    if prepared.X_known_test.shape[0] != 0 or prepared.X_unknown_test.shape[0] != 0:
        raise RuntimeError("fit 阶段禁止物化测试集。")
    train_row_ids = prepared.split_row_ids.get("train")
    if train_row_ids is None:
        train_row_ids = np.arange(prepared.X_train.shape[0], dtype=np.int64)
    return prepared, module, train_row_ids


def _load_prepared_with_test(config: ExperimentConfig, logger: Any):
    """评测阶段一次 prepare 物化测试集，避免 train/val 后再整库重读。"""

    from dataclasses import replace

    from dataset import CICIDSDataModule

    module = CICIDSDataModule(replace(config, materialize_test_splits=True), logger=logger)
    prepared = module.prepare()
    if prepared.X_known_test.shape[0] == 0 or prepared.X_unknown_test.shape[0] == 0:
        raise RuntimeError("评测需要非空的 known/unknown 测试集。")
    return prepared, module


def _strip_roc_curve(block: dict[str, Any]) -> dict[str, Any]:
    cleaned = {key: value for key, value in block.items() if key != "roc_curve"}
    if not cleaned.get("available", True):
        return cleaned
    for key in ("auroc", "aupr_unknown", "unknown_detection_rate", "known_rejection_rate"):
        if key in cleaned and cleaned[key] is not None:
            cleaned[key] = float(cleaned[key])
    return cleaned


def verify_identity(
    bundle: dict[str, Any],
    prepared: Any,
    artifact_dir: Path | None,
) -> dict[str, Any]:
    checks: dict[str, Any] = {"passed": True, "notes": []}
    expected_hash = bundle.get("feature_hash")
    if expected_hash and expected_hash != prepared.schema.feature_hash:
        checks["passed"] = False
        checks["feature_hash_match"] = False
    else:
        checks["feature_hash_match"] = True
    if int(bundle.get("seed", -1)) != int(prepared.config.seed):
        checks["passed"] = False
        checks["seed_match"] = False
    else:
        checks["seed_match"] = True
    if artifact_dir is not None and (artifact_dir / "split_summary.json").exists():
        summary = load_split_summary(artifact_dir)
        if summary.get("feature_hash") != prepared.schema.feature_hash:
            checks["passed"] = False
            checks["artifact_hash_match"] = False
            checks["notes"].append("artifact_dir 与当前数据 feature_hash 不一致，待与主运行核对。")
        else:
            checks["artifact_hash_match"] = True
        if int(summary.get("group_time_bin_seconds", -1)) != int(prepared.config.group_time_bin_seconds):
            checks["notes"].append("artifact 时间箱与当前配置不同。")
    return checks


def _calibrate_scores(
    val_scores: dict[str, np.ndarray],
    quantile: float = 0.95,
) -> dict[str, dict[str, float]]:
    thresholds: dict[str, dict[str, float]] = {}
    for name, values in val_scores.items():
        threshold = p95_threshold_numpy(values, quantile)
        rejected = values > threshold
        thresholds[name] = {
            "threshold": threshold,
            "val_known_rejection_rate": float(rejected.mean()),
            "calibration_samples": int(values.size),
            "quantile": quantile,
        }
    return thresholds


def _mlp_val_scores(
    model: BaselineMLP,
    features_val: np.ndarray,
    device: torch.device,
    batch_size: int,
    maha: SharedMahalanobisScorer,
    knn: DeepKNNScorer,
) -> dict[str, np.ndarray]:
    logits, penultimate = model.predict_logits_and_penultimate(features_val, device, batch_size)
    predictions = logits.argmax(axis=1)
    return {
        "CE-MLP + MSP": score_msp(logits),
        "CE-MLP + MaxLogit": score_maxlogit(logits),
        "CE-MLP + Energy": score_energy(logits),
        "CE-MLP + Mahalanobis": maha.score(penultimate),
        "CE-MLP + Deep kNN": knn.score(penultimate),
        "_predictions": predictions.astype(np.int64),
    }


def fit_baselines(args: argparse.Namespace) -> Path:
    seed_everything(args.seed, deterministic=False)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("baselines", log_file=out_dir / "fit.log")
    config = _baseline_config(args, args.seed)
    save_json(
        {
            "role": "open_set_data_protocol",
            "aligned_with": "train_group_splice.main ExperimentConfig",
            "config": config.to_dict() if hasattr(config, "to_dict") else str(config),
            "cli": {
                "threshold_quantile": args.threshold_quantile,
                "knn_k": args.knn_k,
                "max_ref_per_class": args.max_ref_per_class,
            },
            "model_training_note": (
                "CE-MLP / XGBoost 仅在 known_train 上训练；"
                "Raw Mahalanobis 仅拟合类均值与共享协方差；"
                "与 GroupSpliceNet 的 splice/证据损失无关。"
            ),
        },
        out_dir / "protocol_manifest.json",
    )
    prepared, module, train_row_ids = _load_train_val(config, logger)
    split_report = _verify_split_alignment(
        prepared, reference_log=args.align_reference_log, logger=logger
    )
    save_json(split_report, out_dir / "split_alignment.json")
    identity = verify_identity({}, prepared, args.artifact_dir)
    device = resolve_device(args.device)
    if device.type == "cuda" and args.force_cpu_stats:
        logger.info("force_cpu_stats：Raw Mahalanobis 与参考库统计在 CPU；MLP 仍用 %s。", device)

    raw_detector = RawMahalanobisDetector.fit(prepared.X_train, prepared.y_train)
    raw_val_dist, raw_val_pred = raw_detector.min_squared_mahalanobis(prepared.X_val)

    mlp_result = train_baseline_mlp(
        prepared.X_train,
        prepared.y_train,
        prepared.X_val,
        prepared.y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        device=device,
        seed=args.seed,
    )
    model: BaselineMLP = mlp_result["model"]
    bank = build_reference_bank(
        prepared.X_train,
        prepared.y_train,
        train_row_ids,
        max_per_class=args.max_ref_per_class,
        seed=args.seed,
    )
    _, train_penultimate = model.predict_logits_and_penultimate(
        bank["features"], device, args.batch_size
    )
    maha_scorer = SharedMahalanobisScorer.fit(train_penultimate, bank["labels"])
    knn_scorer = DeepKNNScorer.from_bank({"features": train_penultimate}, k=args.knn_k)

    val_score_map = _mlp_val_scores(
        model,
        prepared.X_val,
        device,
        args.batch_size,
        maha_scorer,
        knn_scorer,
    )
    val_predictions = val_score_map.pop("_predictions")
    val_score_map["Raw Mahalanobis"] = raw_val_dist
    calibration = _calibrate_scores(val_score_map, args.threshold_quantile)

    xgb_payload: dict[str, Any] | None = None
    xgb_status = "skipped"
    if args.run_xgboost:
        try:
            xgb_payload = _fit_xgboost(
                prepared.X_train,
                prepared.y_train,
                prepared.X_val,
                prepared.y_val,
                args.xgb_tree_candidates,
            )
            val_score_map["XGBoost + MSP"] = xgb_payload["val_scores"]
            calibration.update(_calibrate_scores({"XGBoost + MSP": xgb_payload["val_scores"]}, args.threshold_quantile))
            xgb_status = "ok"
        except Exception as exc:  # noqa: BLE001 — 记录依赖/算力缺失
            xgb_status = f"failed: {exc}"
            logger.warning("XGBoost 未跑通：%s", exc)

    bundle = {
        "version": 1,
        "model_family": "independent_baselines",
        "dataset": config.dataset,
        "protocol": config.protocol,
        "seed": config.seed,
        "split_strategy": config.split_strategy,
        "group_time_bin_seconds": config.group_time_bin_seconds,
        "feature_hash": prepared.schema.feature_hash,
        "known_classes": list(prepared.known_classes),
        "unknown_classes": list(prepared.unknown_classes),
        "is_synthetic": config.is_synthetic,
        "raw_mahalanobis": raw_detector.to_dict(),
        "mlp": {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "input_dim": mlp_result["input_dim"],
            "num_classes": mlp_result["num_classes"],
            "hidden_dims": list(mlp_result["hidden_dims"]),
            "best_epoch": mlp_result["best_epoch"],
            "best_val_macro_f1": mlp_result["best_val_macro_f1"],
        },
        "reference_bank": {
            "row_ids": bank["row_ids"],
            "labels": bank["labels"],
            "per_class_counts": bank["per_class_counts"],
            "max_per_class": bank["max_per_class"],
            "seed": bank["seed"],
            "features": bank["features"],
        },
        "embedding_mahalanobis": maha_scorer.detector.to_dict(),
        "deep_knn": knn_scorer.to_dict(),
        "calibration": calibration,
        "val_predictions_mlp": val_predictions,
        "xgboost": xgb_payload,
        "xgboost_status": xgb_status,
        "identity_check_at_fit": identity,
        "knn_k": args.knn_k,
    }
    bundle_path = out_dir / "freeze_bundle.pt"
    torch.save(bundle, bundle_path)
    save_json(
        {
            "bundle": str(bundle_path),
            "calibration": calibration,
            "mlp_best_epoch": mlp_result["best_epoch"],
            "mlp_best_val_macro_f1": mlp_result["best_val_macro_f1"],
            "xgboost_status": xgb_status,
            "reference_bank": {
                "per_class_counts": bank["per_class_counts"],
                "total": int(bank["features"].shape[0]),
                "k": args.knn_k,
            },
        },
        out_dir / "calibration.json",
    )
    save_manifest_notice(out_dir, config.is_synthetic)
    logger.info("冻结包已写入 %s", bundle_path)

    if args.evaluate_after_fit:
        evaluate_baselines(
            argparse.Namespace(
                **{
                    **vars(args),
                    "bundle": bundle_path,
                    "output_dir": out_dir,
                }
            )
        )
    return bundle_path


def _fit_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    tree_candidates: list[int],
) -> dict[str, Any]:
    import xgboost as xgb
    from sklearn.metrics import f1_score

    dtrain = xgb.DMatrix(x_train, label=y_train)
    dval = xgb.DMatrix(x_val, label=y_val)
    best_trees = tree_candidates[0]
    best_f1 = -1.0
    best_model = None
    for n_estimators in tree_candidates:
        booster = xgb.train(
            {
                "objective": "multi:softprob",
                "num_class": int(y_train.max()) + 1,
                "eval_metric": "mlogloss",
                "tree_method": "hist",
                "seed": 42,
            },
            dtrain,
            num_boost_round=int(n_estimators),
        )
        prob = booster.predict(dval)
        pred = prob.argmax(axis=1)
        macro = float(
            f1_score(y_val, pred, labels=np.arange(prob.shape[1]), average="macro", zero_division=0)
        )
        if macro > best_f1:
            best_f1 = macro
            best_trees = int(n_estimators)
            best_model = booster
    if best_model is None:
        raise RuntimeError("XGBoost 训练失败。")
    val_prob = best_model.predict(dval)
    val_scores = 1.0 - val_prob.max(axis=1)
    return {
        "booster": best_model,
        "best_n_trees": best_trees,
        "best_val_macro_f1": best_f1,
        "val_scores": np.asarray(val_scores, dtype=np.float64),
    }


def _compute_split_scores(
    bundle: dict[str, Any],
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
    *,
    raw: RawMahalanobisDetector,
    mlp: BaselineMLP,
    maha: SharedMahalanobisScorer,
    knn: DeepKNNScorer,
) -> dict[str, np.ndarray]:
    if features.shape[0] == 0:
        return {}
    raw_dist, raw_pred = raw.min_squared_mahalanobis(features)
    logits, pen = mlp.predict_logits_and_penultimate(features, device, batch_size)
    split_scores: dict[str, np.ndarray] = {
        "Raw Mahalanobis": raw_dist,
        "CE-MLP + MSP": score_msp(logits),
        "CE-MLP + MaxLogit": score_maxlogit(logits),
        "CE-MLP + Energy": score_energy(logits),
        "CE-MLP + Mahalanobis": maha.score(pen),
        "CE-MLP + Deep kNN": knn.score(pen),
        "_predictions_raw": raw_pred,
        "_predictions_mlp": logits.argmax(axis=1),
    }
    if bundle.get("xgboost") is not None:
        import xgboost as xgb

        booster = bundle["xgboost"]["booster"]
        prob = booster.predict(xgb.DMatrix(features))
        split_scores["XGBoost + MSP"] = 1.0 - prob.max(axis=1)
        split_scores["_predictions_xgb"] = prob.argmax(axis=1)
    return split_scores


def _score_all_methods(
    bundle: dict[str, Any],
    prepared: Any,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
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
    calibration = bundle["calibration"]

    known = _compute_split_scores(
        bundle,
        prepared.X_known_test,
        device,
        batch_size,
        raw=raw,
        mlp=mlp,
        maha=maha,
        knn=knn,
    )
    unknown = _compute_split_scores(
        bundle,
        prepared.X_unknown_test,
        device,
        batch_size,
        raw=raw,
        mlp=mlp,
        maha=maha,
        knn=knn,
    )

    results: dict[str, Any] = {
        "_known_scores": known,
        "_unknown_scores": unknown,
        "_known_labels": prepared.y_known_test,
        "_unknown_names": prepared.y_unknown_names,
    }
    for name in SCORE_METHODS:
        if name not in calibration or name not in known:
            continue
        predictions = known["_predictions_mlp"]
        if name == "Raw Mahalanobis":
            predictions = known["_predictions_raw"]
        elif name == "XGBoost + MSP" and "_predictions_xgb" in known:
            predictions = known["_predictions_xgb"]
        meta = calibration[name]
        results[name] = ScoreBundle(
            name=name,
            unknown_scores=np.asarray(unknown[name], dtype=np.float64),
            predictions=np.asarray(predictions, dtype=np.int64),
            threshold=float(meta["threshold"]),
            val_known_rejection_rate=float(meta["val_known_rejection_rate"]),
        )
    return results


def evaluate_baselines(args: argparse.Namespace) -> dict[str, Any]:
    bundle_path = Path(args.bundle)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("baselines_eval", log_file=out_dir / "evaluate.log")
    config = _baseline_config(args, int(bundle["seed"]))
    prepared, _module = _load_prepared_with_test(config, logger)
    if args.align_reference_log is not None:
        split_report = _verify_split_alignment(
            prepared, reference_log=args.align_reference_log, logger=logger
        )
        save_json(split_report, out_dir / "split_alignment_eval.json")
    identity = verify_identity(bundle, prepared, args.artifact_dir)
    if not identity["passed"]:
        raise RuntimeError(f"冻结包与数据身份不一致：{identity}")
    if bundle.get("feature_hash") and bundle["feature_hash"] != prepared.schema.feature_hash:
        raise RuntimeError(
            f"冻结包 feature_hash 与数据不一致：{bundle['feature_hash']} vs {prepared.schema.feature_hash}"
        )
    logger.info(
        "评测数据就绪 known_test=%d unknown_test=%d",
        prepared.X_known_test.shape[0],
        prepared.X_unknown_test.shape[0],
    )
    device = resolve_device(args.device)

    scored = _score_all_methods(bundle, prepared, device, args.batch_size)
    known_labels = scored.pop("_known_labels")
    unknown_names = scored.pop("_unknown_names")
    known_block = scored.pop("_known_scores")
    unknown_block = scored.pop("_unknown_scores")

    summary_rows: list[dict[str, Any]] = []
    per_unknown_rows: list[dict[str, Any]] = []
    metrics_payload: dict[str, Any] = {
        "identity": identity,
        "historical_known_macro_f1_reference": HISTORICAL_KNOWN_MACRO_F1,
        "is_synthetic": config.is_synthetic,
        "methods": {},
    }

    for name, entry in scored.items():
        if not isinstance(entry, ScoreBundle):
            continue
        known_scores = known_block[name]
        unknown_scores = unknown_block.get(name)
        if unknown_scores is None:
            continue
        predictions = entry.predictions
        overall = binary_unknown_detection_metrics_continuous(
            known_scores, unknown_scores, entry.threshold
        )
        f1_block = known_macro_f1_with_rejection(
            known_labels,
            predictions,
            known_scores,
            entry.threshold,
            int(bundle["mlp"]["num_classes"]),
        )
        per_class = per_unknown_class_metrics_continuous(
            unknown_names,
            unknown_scores,
            known_scores,
            entry.threshold,
        )
        macro_auroc = macro_auroc_from_per_class(per_class)
        metrics_payload["methods"][name] = {
            "overall": _strip_roc_curve(overall),
            "known_classification": f1_block,
            "macro_auroc_four_unknown": macro_auroc,
            "threshold": entry.threshold,
            "val_known_rejection_rate": entry.val_known_rejection_rate,
            "per_unknown_class": per_class,
        }
        summary_rows.append(
            {
                "method": name,
                "auroc": overall.get("auroc"),
                "aupr_unknown": overall.get("aupr_unknown"),
                "unknown_detection_rate_p95": overall.get("unknown_detection_rate"),
                "known_rejection_rate_test": overall.get("known_rejection_rate"),
                "known_macro_f1_pre_rejection": f1_block["macro_f1_pre_rejection"],
                "known_macro_f1_post_rejection": f1_block["macro_f1_post_rejection"],
                "macro_auroc_four_unknown": macro_auroc,
                "val_p95_threshold": entry.threshold,
                "status": "ok",
            }
        )
        for row in per_class:
            per_unknown_rows.append({"method": name, **row})

    if bundle.get("xgboost_status", "").startswith("failed") or bundle.get("xgboost") is None:
        summary_rows.append(
            {
                "method": "XGBoost + MSP",
                "status": bundle.get("xgboost_status", "not_run"),
            }
        )

    _write_csv(out_dir / "baseline_summary.csv", summary_rows)
    _write_csv(out_dir / "baseline_per_unknown.csv", per_unknown_rows)
    save_json(metrics_payload, out_dir / "metrics.json")
    logger.info("评测完成，写入 %s", out_dir)
    return metrics_payload


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_smoke_test() -> dict[str, Any]:
    """小规模合成数据串联 fit → evaluate。"""

    from dataset import ensure_synthetic_dataset

    data_dir = Path("data/processed/synthetic_smoke")
    ensure_synthetic_dataset(data_dir, ExperimentConfig(data_dir=data_dir, smoke_test=True))
    out = Path("outputs/baselines/SYNTHETIC_SMOKE/seed_0")
    fit_args = argparse.Namespace(
        data_dir=data_dir,
        output_dir=out,
        dataset="CICIDS2017",
        protocol="A",
        rotation=0,
        known_classes=None,
        unknown_classes=None,
        split_strategy="group",
        group_key="time",
        group_time_bin_seconds=30,
        include_destination_port=False,
        allow_missing_groups=True,
        no_log1p=False,
        smoke_test=True,
        seed=0,
        epochs=3,
        batch_size=128,
        learning_rate=1e-3,
        patience=2,
        device="cpu",
        force_cpu_stats=True,
        threshold_quantile=0.95,
        knn_k=5,
        max_ref_per_class=200,
        run_xgboost=False,
        xgb_tree_candidates=[10, 20],
        artifact_dir=None,
        evaluate_after_fit=True,
    )
    fit_baselines(fit_args)
    return {"output_dir": str(out), "synthetic": True}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="独立开集基线（Protocol A / 30s 时间箱）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    smoke = sub.add_parser("smoke-test", help="合成数据冒烟。")

    for name in ("fit", "evaluate"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--dataset", choices=("CICIDS2017", "CICIDS2018"), default="CICIDS2018")
        cmd.add_argument("--data-dir", type=Path, default=Path("data/raw"))
        cmd.add_argument("--output-dir", type=Path, default=None)
        cmd.add_argument("--protocol", choices=("A", "B", "C"), default="A")
        cmd.add_argument("--rotation", type=int, default=0)
        cmd.add_argument("--known-classes", nargs="+", default=None)
        cmd.add_argument("--unknown-classes", nargs="+", default=None)
        cmd.add_argument("--split-strategy", choices=("group", "random", "temporal"), default="group")
        cmd.add_argument("--group-key", choices=("time", "feature"), default="time")
        cmd.add_argument("--group-time-bin-seconds", type=int, default=30)
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
        cmd.add_argument("--batch-size", type=int, default=512)
        cmd.add_argument("--include-destination-port", action="store_true")
        cmd.add_argument("--allow-missing-groups", action="store_true")
        cmd.add_argument("--no-log1p", action="store_true")
        cmd.add_argument("--artifact-dir", type=Path, default=None, help="主运行 artifacts 目录，用于核对切分身份。")
        cmd.add_argument(
            "--align-reference-log",
            type=Path,
            default=None,
            help="GroupSpliceNet 等主运行的 run.log；划分完成后核对 train/val 样本数。",
        )
        cmd.add_argument("--smoke-test", action="store_true")
        if name == "fit":
            cmd.add_argument("--epochs", type=int, default=30)
            cmd.add_argument("--learning-rate", type=float, default=1e-3)
            cmd.add_argument("--patience", type=int, default=8)
            cmd.add_argument("--threshold-quantile", type=float, default=0.95)
            cmd.add_argument("--knn-k", type=int, default=20)
            cmd.add_argument("--max-ref-per-class", type=int, default=15000)
            cmd.add_argument("--force-cpu-stats", action="store_true")
            cmd.add_argument("--run-xgboost", action="store_true")
            cmd.add_argument("--xgb-tree-candidates", nargs="+", type=int, default=[100, 200, 300])
            cmd.add_argument("--evaluate-after-fit", action="store_true", default=True)
            cmd.add_argument("--no-evaluate-after-fit", dest="evaluate_after_fit", action="store_false")
        if name == "evaluate":
            cmd.add_argument("--bundle", type=Path, required=True)

    smoke.set_defaults(func=lambda _a: run_smoke_test())
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_console_utf8()
    parser = _build_parser()
    if argv is None and len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    if args.command == "smoke-test":
        outcome = run_smoke_test()
        print(json.dumps(outcome, ensure_ascii=False, indent=2))
        print("SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS RESULTS")
        return 0
    if args.output_dir is None:
        stem = BASELINE_OUTPUT_STEM if args.dataset == "CICIDS2018" else f"{args.dataset}_{args.protocol}_time{args.group_time_bin_seconds}"
        args.output_dir = Path("outputs/baselines") / stem / f"seed_{args.seed}"
    if args.command == "fit":
        if not args.data_dir.exists() and not args.smoke_test:
            raise SystemExit(f"数据路径不存在：{args.data_dir}")
        fit_baselines(args)
        return 0
    if args.command == "evaluate":
        evaluate_baselines(args)
        return 0
    raise SystemExit(f"未知命令：{args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
