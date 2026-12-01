"""Compare three frozen LW4 rejection rules on its original Protocol A split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from config import ExperimentConfig, GROUP_ORDER
from dataset import FeaturePreprocessor
from group_splice import GroupSpliceNet
from group_splice_data import StrictTimeDataModule
from train_group_splice import MODEL_NAME, p95_threshold_numpy

QUANTILE = 0.95
MIN_PREDICTED_CLASS_SUPPORT = 200
PRIMARY = "unknown_score"
SUM_DISTANCE = "sum_prototype_distance"


@torch.inference_mode()
def score(model, features, device, batch_size, include_groups=False):
    """Collect only the predictions and two distances needed for calibration."""
    columns = {key: [] for key in ("predictions", PRIMARY, SUM_DISTANCE)}
    if include_groups:
        columns["assigned_group_distance"] = []
    for start in range(0, len(features), batch_size):
        batch = torch.as_tensor(features[start : start + batch_size], device=device)
        output = model(batch)
        for key, parts in columns.items():
            parts.append(output[key].cpu().numpy())
    scores = {key: np.concatenate(parts) for key, parts in columns.items()}
    for key in (PRIMARY, SUM_DISTANCE):
        if not np.isfinite(scores[key]).all():
            raise FloatingPointError(f"Nonfinite values in {key}")
    return scores


class PredictedClassCalibration:
    """Empirical percentiles, with conservative handling of tied scores."""

    def __init__(self, scores, predictions, class_names):
        self.global_reference = np.sort(scores)
        self.references = {}
        self.summary = {}
        for index, name in enumerate(class_names):
            subset = scores[predictions == index]
            use_global = len(subset) < MIN_PREDICTED_CLASS_SUPPORT
            reference = self.global_reference if use_global else np.sort(subset)
            self.references[index] = reference
            self.summary[name] = {
                "validation_count": len(subset),
                "global_fallback": use_global,
                "raw_p95": p95_threshold_numpy(reference, QUANTILE),
            }

    def transform(self, scores, predictions):
        percentiles = np.empty(len(scores), dtype=np.float64)
        for index, reference in self.references.items():
            mask = predictions == index
            # Strictly lower ranks plus >= P95 preserve score > nearest-rank P95,
            # including when the validation distribution contains ties.
            percentiles[mask] = np.searchsorted(reference, scores[mask], side="left") / len(reference)
        return percentiles


def evaluate_rule(known, unknown, val_rejected, known_rejected, unknown_rejected,
                  predictions, prepared, class_names):
    labels = prepared.y_known_test
    post = np.where(known_rejected, -1, predictions)
    post_f1 = f1_score(labels, post, labels=np.arange(len(class_names)), average="macro", zero_division=0)
    binary = np.concatenate((np.zeros(len(known), dtype=np.int8), np.ones(len(unknown), dtype=np.int8)))
    pooled = np.concatenate((known, unknown))
    known_sorted = np.sort(known)
    per_unknown = {}
    for name in prepared.unknown_classes:
        mask = prepared.y_unknown_names == name
        values = unknown[mask]
        # One-vs-known AUROC is the fraction of correctly ranked pairs,
        # with half credit for ties. Sorting known scores once avoids repeated ROC sorts.
        lower = np.searchsorted(known_sorted, values, side="left")
        upper = np.searchsorted(known_sorted, values, side="right")
        per_unknown[name] = {
            "count": len(values),
            "recall": float(unknown_rejected[mask].mean()),
            "auroc": float(((lower + upper) / (2 * len(known))).mean()),
        }
    return {
        "validation_known_rejection_rate": float(val_rejected.mean()),
        "known_rejection_rate": float(known_rejected.mean()),
        "known_macro_f1_post_rejection": float(post_f1),
        "auroc": float(roc_auc_score(binary, pooled)),
        "aupr_out": float(average_precision_score(binary, pooled)),
        "unknown_recall": float(unknown_rejected.mean()),
        "macro_unknown_recall": float(np.mean([row["recall"] for row in per_unknown.values()])),
        "macro_unknown_auroc": float(np.mean([row["auroc"] for row in per_unknown.values()])),
        "per_unknown_class": per_unknown,
    }


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def percentile_tail(known_percentiles, unknown_percentiles, known, unknown, key, calibrator, classes):
    """Measure ties at the ECDF ceiling and the effect of resolving just those ties."""
    raw_p95 = np.array([calibrator.summary[name]["raw_p95"] for name in classes])
    known_top = known_percentiles == 1
    unknown_top = unknown_percentiles == 1
    binary = np.concatenate((np.zeros(len(known_top), dtype=np.int8), np.ones(len(unknown_top), dtype=np.int8)))
    ranks = np.concatenate((known_percentiles, unknown_percentiles))
    if np.any(raw_p95 <= 0):
        raise ValueError("A positive raw P95 is needed for the ceiling tie diagnostic")
    # Keep every pair below the ceiling in its original order. Use score / P95
    # only to order points tied at the ceiling. This is a test diagnostic.
    for split, top, output in ((known, known_top, ranks[:len(known_top)]),
                               (unknown, unknown_top, ranks[len(known_top):])):
        output[top] = 1 + split[key][top] / raw_p95[split["predictions"][top]]
    return {
        "known_at_ceiling": int(known_top.sum()),
        "unknown_at_ceiling": int(unknown_top.sum()),
        "aupr_out_breaking_ceiling_ties_by_raw_over_p95": float(average_precision_score(binary, ranks)),
    }


def inspect_routing(known, unknown, prepared, decisions, val, classes):
    rows = {}
    unknown_groups = prepared.manifest.iloc[prepared.split_positions["unknown_test"]]["group_id_code"].to_numpy()
    for name in prepared.unknown_classes:
        attack = prepared.y_unknown_names == name
        by_prediction = {}
        for index, predicted_class in enumerate(classes):
            mask = attack & (unknown["predictions"] == index)
            if not mask.any():
                continue
            validation = val["predictions"] == index
            row = {
                "count": int(mask.sum()),
                "rejected": {rule: int((mask & rejected[2]).sum()) for rule, rejected in decisions.items()},
                "raw_sum_percentiles_25_50_75": np.quantile(unknown[SUM_DISTANCE][mask], [.25, .5, .75]).tolist(),
            }
            if mask.sum() >= MIN_PREDICTED_CLASS_SUPPORT and validation.any():
                row["median_group_distance"] = dict(zip(
                    GROUP_ORDER, np.median(unknown["assigned_group_distance"][mask], axis=0).tolist()
                ))
                row["validation_median_group_distance"] = dict(zip(
                    GROUP_ORDER, np.median(val["assigned_group_distance"][validation], axis=0).tolist()
                ))
            by_prediction[predicted_class] = row
        rows[name] = {"time_bins": int(np.unique(unknown_groups[attack]).size), "predictions": by_prediction}

    known_rates = {}
    for index, name in enumerate(classes):
        mask = known["predictions"] == index
        known_rates[name] = {
            "count": int(mask.sum()),
            "rejection_rate": {
                rule: float(rejected[1][mask].mean()) if mask.any() else None
                for rule, rejected in decisions.items()
            },
        }
    return {"unknown_by_predicted_class": rows, "known_by_predicted_class": known_rates}


def compare_replay(previous, results):
    for key in ("test_counts", "test_row_ids_sha256"):
        if previous[key] != results[key]:
            raise ValueError(f"Replay mismatch: {key}")
    for key in ("bundle_sha256", "validation_row_ids_sha256", "feature_hash"):
        if previous["calibration"][key] != results["calibration"][key]:
            raise ValueError(f"Replay mismatch: calibration.{key}")
    deltas = {}
    for rule in ("A", "B", "C"):
        old, new = previous["rules"][rule], results["rules"][rule]
        deltas[rule] = {key: new[key] - value for key, value in old.items() if isinstance(value, float)}
        for key in old["per_unknown_class"]:
            if old["per_unknown_class"][key]["count"] != new["per_unknown_class"][key]["count"]:
                raise ValueError(f"Replay mismatch: {rule}.{key}.count")
    return deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--audit-against", type=Path, help="Recheck a previous metrics.json and report score diagnostics")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.output_dir.exists():
        parser.error("output directory already exists")
    previous = json.loads(args.audit_against.read_text(encoding="utf-8")) if args.audit_against else None

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
    provenance = bundle["strict_split"]
    if bundle["model_name"] != MODEL_NAME or bundle["seed"] != 42 or provenance["seed"] != 42:
        raise ValueError("Expected a strict Protocol A GroupSpliceNet freeze bundle for seed 42")
    torch.manual_seed(42)
    device = torch.device(args.device)
    classes = tuple(bundle["known_classes"])
    config = ExperimentConfig(
        data_dir=args.data_dir, output_dir=args.output_dir, dataset="CICIDS2018", protocol="A",
        known_classes=classes, unknown_classes=tuple(bundle["unknown_classes"]), seed=42,
        split_strategy=bundle["split_strategy"], group_key="time",
        group_time_bin_seconds=provenance["group_time_bin_seconds"],
        train_ratio=provenance["train_ratio"], val_ratio=provenance["val_ratio"],
        test_ratio=provenance["test_ratio"], use_log1p=provenance["use_log1p"],
        duplicate_conflict_policy=provenance["duplicate_conflict_policy"],
        materialize_test_splits=False, make_figures=False, device=args.device,
    )
    data = StrictTimeDataModule(config)
    data._restore_plan(provenance)
    data._check_provenance(provenance)
    preprocessor = FeaturePreprocessor.from_dict(bundle["preprocessor"])
    if (bundle["feature_hash"] != data.schema.feature_hash
            or tuple(preprocessor.feature_names) != tuple(data.schema.feature_names)
            or tuple(bundle["group_dims"]) != tuple(data.schema.group_dims)
            or bundle["num_classes"] != len(classes)):
        raise ValueError("Frozen model and reconstructed feature/class schema differ")
    model = GroupSpliceNet(
        tuple(bundle["group_dims"]), len(classes), embed_dim=bundle["embed_dim"]
    ).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    if not bool(model.scales_fitted.item()):
        raise ValueError("The frozen model is missing group distance scales")
    threshold_a = float(model.unknown_threshold.item())
    if not np.isfinite(threshold_a):
        raise ValueError("The frozen model is missing its global validation threshold")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    print("Reading the known validation time bins using the LW4 freeze bundle", flush=True)
    frame = data._load((1,), include_unknown=False)
    _, split, val_row_ids = data._metadata(frame)
    if not np.all(split == 1) or not frame["_label_canonical"].isin(classes).all():
        raise ValueError("Calibration data contains rows outside the known validation split")
    raw = frame[list(data.schema.feature_names)].to_numpy(dtype=np.float32, copy=True)
    del frame
    x_val, _ = preprocessor.transform(raw, "known_val")
    del raw
    print(f"Scoring {len(x_val):,} known validation rows", flush=True)
    val = score(model, x_val, device, args.batch_size, include_groups=previous is not None)
    del x_val
    val_predictions = val["predictions"]
    calibrators = {
        "B": PredictedClassCalibration(val[PRIMARY], val_predictions, classes),
        "C": PredictedClassCalibration(val[SUM_DISTANCE], val_predictions, classes),
    }
    calibration = {
        "seed": 42,
        "bundle": str(args.bundle.resolve()),
        "bundle_sha256": hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
        "feature_hash": bundle["feature_hash"],
        "validation_count": len(val_predictions),
        "validation_row_ids_sha256": hashlib.sha256(val_row_ids.tobytes()).hexdigest(),
        "quantile": QUANTILE,
        "minimum_predicted_class_support": MIN_PREDICTED_CLASS_SUPPORT,
        "A": {"score": PRIMARY, "threshold": threshold_a, "comparison": ">",
              "recomputed_validation_p95": p95_threshold_numpy(val[PRIMARY], QUANTILE)},
        "B": {"score": PRIMARY, "threshold": QUANTILE, "comparison": ">=",
              "predicted_classes": calibrators["B"].summary},
        "C": {"score": SUM_DISTANCE, "threshold": QUANTILE, "comparison": ">=",
              "predicted_classes": calibrators["C"].summary},
    }
    if previous is not None:
        calibration["D"] = {
            "score": SUM_DISTANCE, "threshold": float(model.threshold_sum_raw.item()), "comparison": ">",
            "recomputed_validation_p95": p95_threshold_numpy(val[SUM_DISTANCE], QUANTILE),
        }
    write_json(args.output_dir / "calibration.json", calibration)
    print("All three rules frozen on known validation rows. Reading the original test split", flush=True)
    # The frozen-test entry point restores the split on a fresh data module.
    prepared = StrictTimeDataModule(config).prepare_test_from_frozen(bundle)
    print(f"Scoring {len(prepared.y_known_test):,} known and {len(prepared.y_unknown_names):,} unknown rows",
          flush=True)
    known = score(model, prepared.X_known_test, device, args.batch_size)
    unknown = score(model, prepared.X_unknown_test, device, args.batch_size, include_groups=previous is not None)
    results = {
        "calibration": calibration,
        "test_counts": {"known": len(prepared.y_known_test), "unknown": len(prepared.y_unknown_names)},
        "test_row_ids_sha256": {
            key: hashlib.sha256(prepared.split_row_ids[key].tobytes()).hexdigest()
            for key in ("test", "unknown_test")
        },
        "known_macro_f1_pre_rejection": float(f1_score(
            prepared.y_known_test, known["predictions"], labels=np.arange(len(classes)),
            average="macro", zero_division=0,
        )),
        "rules": {},
    }
    decisions = {}
    tails = {}
    rules = ("A", "B", "C", "D") if previous is not None else ("A", "B", "C")
    for rule in rules:
        key = calibration[rule]["score"]
        if rule in ("A", "D"):
            val_scores, known_scores, unknown_scores = val[key], known[key], unknown[key]
            rejected = [values > calibration[rule]["threshold"] for values in (val_scores, known_scores, unknown_scores)]
        else:
            transform = calibrators[rule].transform
            val_scores, known_scores, unknown_scores = (
                transform(split_scores[key], split_scores["predictions"])
                for split_scores in (val, known, unknown)
            )
            rejected = [values >= QUANTILE for values in (val_scores, known_scores, unknown_scores)]
            if previous is not None:
                tails[rule] = percentile_tail(
                    known_scores, unknown_scores, known, unknown, key, calibrators[rule], classes
                )
                raw_p95 = np.array([calibrators[rule].summary[name]["raw_p95"] for name in classes])
                for scores, decision in zip((val, known, unknown), rejected):
                    expected = scores[key] > raw_p95[scores["predictions"]]
                    if not np.array_equal(expected, decision):
                        raise ValueError(f"{rule} percentile decisions do not match the per-class P95")
        decisions[rule] = rejected
        metrics = evaluate_rule(
            known_scores, unknown_scores, *rejected, known["predictions"], prepared, classes
        )
        results["rules"][rule] = metrics
        print(f"{rule}: macro unknown recall={metrics['macro_unknown_recall']:.4f}, "
              f"known rejection={metrics['known_rejection_rate']:.4f}, "
              f"AUPR-OUT={metrics['aupr_out']:.4f}", flush=True)
    if previous is not None:
        results["audit"] = {
            "reference": str(args.audit_against.resolve()),
            "replay_deltas": compare_replay(previous, results),
            "percentile_ceiling": tails,
            "routing": inspect_routing(known, unknown, prepared, decisions, val, classes),
        }
    write_json(args.output_dir / "metrics.json", results)
    print(f"Saved {args.output_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
