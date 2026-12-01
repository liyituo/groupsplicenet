"""Train and evaluate EFC on the frozen LW4 seed-42 protocol.

Author defaults: 30 quantile bins, pseudocount 0.5, cutoff quantile 0.95.
The reported score is the minimum class energy (higher means more unknown).
The decision threshold is the known-validation 95th percentile, the same
rule used by the other LW4 open-set runs. Test rows are read only after
the model and that threshold are written.
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

ROOT = Path("/root/autodl-tmp/PGE-ProtoNet")
sys.path.insert(0, str(ROOT / "sota3_20261119_1611_EFC"))
sys.path.insert(0, str(ROOT / "LW4" / "code"))

from efc import EnergyBasedFlowClassifier
from group_splice_data import StrictTimeDataModule

SEED = 42
CACHE = ROOT / "LW4/ablations/shared_known_seed42_loss_20261107"
BUNDLE = ROOT / "LW4/CICIDS2018_A_group_swap/seed_42/freeze_bundle.pt"
SPLIT_IDENTITY = ROOT / "LW4/baselines/seed_42/split_identity.json"
TEST_AUDIT = ROOT / "LW4/rejection_calibration/seed_42_audit/metrics.json"
DATA_DIR = ROOT / "data/raw"
OUTPUT = ROOT / "LW4/sota/EFC_20261120/seed_42"


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_hash(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def quantile_p95(values: np.ndarray) -> float:
    try:
        return float(np.quantile(values, 0.95, method="inverted_cdf"))
    except TypeError:
        return float(np.quantile(values, 0.95, interpolation="lower"))


def binary_metrics(known: np.ndarray, unknown: np.ndarray, threshold: float) -> dict[str, Any]:
    labels = np.concatenate((np.zeros(len(known), dtype=np.int8), np.ones(len(unknown), dtype=np.int8)))
    values = np.concatenate((known, unknown))
    return {
        "available": True,
        "n_known": int(len(known)),
        "n_unknown": int(len(unknown)),
        "auroc": float(roc_auc_score(labels, values)),
        "aupr_unknown": float(average_precision_score(labels, values)),
        "known_rejection_rate": float((known > threshold).mean()),
        "unknown_detection_rate": float((unknown > threshold).mean()),
        "threshold": float(threshold),
        "score_direction": "higher_is_more_unknown",
    }


def open_and_verify_known_cache(reference: dict[str, Any]):
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    if manifest["reference_bundle_sha256"] != sha_file(BUNDLE):
        raise ValueError("Cache reference_bundle_sha256 differs from the LW4 bundle")
    expected = json.loads(SPLIT_IDENTITY.read_text(encoding="utf-8"))
    for key, value in manifest["known_split_identity"].items():
        if expected.get(key) != value:
            raise ValueError(f"Cached known_split_identity differs from LW4 on {key}")
    if (
        manifest["features"] != reference["feature_hash"]
        or manifest["test_features_materialized"] is not False
        or manifest["preprocessor_matches_lw4"] is not True
    ):
        raise ValueError("Unexpected cache schema or test materialization state")
    arrays: dict[str, np.ndarray] = {}
    for name in ("X_train", "y_train", "X_val", "y_val"):
        target = CACHE / f"{name}.npy"
        info = manifest["files"][name]
        if target.stat().st_size != info["size"] or sha_file(target) != info["sha256"]:
            raise ValueError(f"Corrupt cache file {name}")
        array = np.load(target, mmap_mode="r", allow_pickle=False)
        if list(array.shape) != info["shape"] or str(array.dtype) != info["dtype"]:
            raise ValueError(f"Shape/dtype mismatch for {name}")
        arrays[name] = array
    if arrays["X_train"].shape != (expected["train_count"], 71) or arrays["X_val"].shape != (expected["val_count"], 71):
        raise ValueError("Cached feature shapes are inconsistent with LW4")
    return arrays, expected


def make_lw4_config(reference: dict[str, Any]):
    from config import ExperimentConfig

    split = reference["strict_split"]
    if split["version"] != "group-splice-time30-known-stratified-v2" or split["seed"] != 42:
        raise ValueError("Expected the LW4 seed-42 strict time-bin plan")
    return ExperimentConfig(
        data_dir=DATA_DIR,
        output_dir=OUTPUT,
        dataset="CICIDS2018",
        protocol="A",
        known_classes=tuple(reference["known_classes"]),
        unknown_classes=tuple(reference["unknown_classes"]),
        seed=split["seed"],
        split_strategy="group",
        group_key="time",
        group_time_bin_seconds=split["group_time_bin_seconds"],
        train_ratio=split["train_ratio"],
        val_ratio=split["val_ratio"],
        test_ratio=split["test_ratio"],
        duplicate_conflict_policy=split["duplicate_conflict_policy"],
        use_log1p=split["use_log1p"],
        materialize_test_splits=False,
        make_figures=False,
        device="cpu",
    )


def min_class_energy(clf: EnergyBasedFlowClassifier, features: np.ndarray, batch: int = 250000):
    energies = np.empty(len(features), dtype=np.float64)
    labels = np.empty(len(features), dtype=np.int64)
    for start in range(0, len(features), batch):
        stop = min(start + batch, len(features))
        chunk = np.asarray(features[start:stop])
        transformed = np.array(clf.preprocessor_.transform(chunk), dtype=np.int64, copy=True, order="C")
        stacked = np.vstack([estimator._compute_energy(transformed) for estimator in clf.estimators_])
        labels[start:stop] = stacked.argmin(axis=0)
        energies[start:stop] = stacked.min(axis=0)
        print(f"scored {stop}/{len(features)}", flush=True)
    return clf.classes_[labels], energies


def main() -> None:
    if (OUTPUT / "metrics.json").exists():
        raise FileExistsError(OUTPUT / "metrics.json")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    import torch

    reference = torch.load(BUNDLE, map_location="cpu", weights_only=True)
    arrays, identity = open_and_verify_known_cache(reference)
    print(f"LW4 cache verified train={arrays['X_train'].shape} val={arrays['X_val'].shape}", flush=True)
    started = time.perf_counter()
    clf = EnergyBasedFlowClassifier(pseudocounts=0.5, cutoff_quantile=0.95, n_bins=30, n_jobs=1)
    clf.fit(np.asarray(arrays["X_train"]), np.asarray(arrays["y_train"]))
    print(f"EFC fit done in {time.perf_counter() - started:.1f}s", flush=True)
    _, val_energy = min_class_energy(clf, arrays["X_val"])
    threshold = quantile_p95(val_energy)
    print(f"val P95={threshold:.6f} val_rej={(val_energy > threshold).mean():.6f}", flush=True)
    write_json(
        OUTPUT / "protocol_frozen.json",
        {
            "method": "EFC",
            "training_revision": "efc_lw4_strict_v1",
            "seed": SEED,
            "pseudocounts": 0.5,
            "cutoff_quantile": 0.95,
            "n_bins": 30,
            "n_jobs": 1,
            "threshold": "known-val minimum-energy P95 inverted_cdf",
            "threshold_value": threshold,
            "score": "minimum class energy from BaseEFC._compute_energy; higher is more unknown",
            "reference_bundle_sha256": sha_file(BUNDLE),
            "feature_hash": identity["feature_hash"],
            "known_split_identity": identity,
            "known_classes": list(reference["known_classes"]),
            "unknown_classes": list(reference["unknown_classes"]),
            "unknown_features_used_before_freeze": False,
            "test_features_used_before_freeze": False,
        },
    )
    del arrays, val_energy
    gc.collect()
    print("materializing test after freeze", flush=True)
    prepared = StrictTimeDataModule(make_lw4_config(reference)).prepare_test_from_frozen(reference)
    expected_test = json.loads(TEST_AUDIT.read_text(encoding="utf-8"))["test_row_ids_sha256"]
    actual_test = {key: row_hash(prepared.split_row_ids[key]) for key in ("test", "unknown_test")}
    if actual_test != expected_test:
        raise ValueError(f"test row ids differ: {actual_test} != {expected_test}")
    pred_known, energy_known = min_class_energy(clf, prepared.X_known_test)
    _, energy_unknown = min_class_energy(clf, prepared.X_unknown_test)
    class_ids = np.arange(len(reference["known_classes"]))
    rejected = pred_known.copy()
    rejected[energy_known > threshold] = -1
    names = np.asarray(prepared.y_unknown_names).astype(str)
    per_unknown = {
        name: binary_metrics(energy_known, energy_unknown[names == name], threshold)
        for name in reference["unknown_classes"]
    }
    report = {
        "method": "EFC",
        "training_revision": "efc_lw4_strict_v1",
        "split_version": identity["split_version"],
        "known_accuracy": float(accuracy_score(prepared.y_known_test, pred_known)),
        "known_macro_f1_pre_rejection": float(f1_score(prepared.y_known_test, pred_known, labels=class_ids, average="macro", zero_division=0)),
        "known_macro_f1_post_rejection": float(f1_score(prepared.y_known_test, rejected, labels=class_ids, average="macro", zero_division=0)),
        "overall": binary_metrics(energy_known, energy_unknown, threshold),
        "per_unknown_class": per_unknown,
        "macro_auroc_four_unknown": float(np.mean([row["auroc"] for row in per_unknown.values()])),
        "test_row_ids_sha256": actual_test,
        "checkpoint_and_threshold_frozen_before_test_read": True,
    }
    write_json(OUTPUT / "metrics.json", report)
    print(
        f"done acc={report['known_accuracy']:.4f} f1={report['known_macro_f1_pre_rejection']:.4f} "
        f"auroc={report['overall']['auroc']:.4f} det={report['overall']['unknown_detection_rate']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
