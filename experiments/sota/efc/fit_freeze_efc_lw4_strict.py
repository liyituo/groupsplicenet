"""Accelerated exact fit, freeze bundle serialization, and strict LW4 seed-42 verification for EFC.

Preserves 100% mathematical equivalence to original Cython efc._base_fast, verified at startup
via max_abs_diff assertions on synthetic discrete arrays before touching real data.
Outputs strictly to LW4/sota/EFC_20261120/seed_42_frozen/ without modifying seed_42/metrics.json.
"""
from __future__ import annotations

import gc
import hashlib
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, MaxAbsScaler

ROOT = Path("/root/autodl-tmp/PGE-ProtoNet")
sys.path.insert(0, str(ROOT / "sota3_20261119_1611_EFC"))
sys.path.insert(0, str(ROOT / "LW4" / "code"))

from efc import EnergyBasedFlowClassifier
from efc import _base_fast as cy_fast
from efc._base import BaseEFC
from group_splice_data import StrictTimeDataModule

SEED = 42
CACHE = ROOT / "LW4/ablations/shared_known_seed42_loss_20261107"
BUNDLE = ROOT / "LW4/CICIDS2018_A_group_swap/seed_42/freeze_bundle.pt"
SPLIT_IDENTITY = ROOT / "LW4/baselines/seed_42/split_identity.json"
TEST_AUDIT = ROOT / "LW4/rejection_calibration/seed_42_audit/metrics.json"
DATA_DIR = ROOT / "data/raw"
OUTPUT = ROOT / "LW4/sota/EFC_20261120/seed_42_frozen"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fast_site_freq(
    X: np.ndarray,
    pseudocounts: float,
    max_bin: int,
    device: torch.device | None = None,
    chunk_size: int = 200_000,
) -> np.ndarray:
    dev = device or get_device()
    n_inst, n_attr = X.shape
    counts = torch.zeros(n_attr * max_bin, dtype=torch.float64, device=dev)
    col_off = torch.arange(n_attr, device=dev, dtype=torch.long)[None, :] * max_bin
    for start in range(0, n_inst, chunk_size):
        stop = min(start + chunk_size, n_inst)
        chunk = np.asarray(X[start:stop], dtype=np.int64)
        cmin, cmax = int(chunk.min()), int(chunk.max())
        if cmin < 0 or cmax >= max_bin:
            raise ValueError(f"Discrete bin out of bounds [0, {max_bin}): [{cmin}, {cmax}]")
        x_t = torch.as_tensor(chunk, dtype=torch.long, device=dev) + col_off
        counts += torch.bincount(x_t.reshape(-1), minlength=n_attr * max_bin).to(torch.float64)
    sf = counts.cpu().numpy().reshape(n_attr, max_bin) / float(n_inst)
    sf = (1.0 - pseudocounts) * sf + pseudocounts / float(max_bin)
    return np.ascontiguousarray(sf, dtype=np.float64)


def fast_pair_freq(
    X: np.ndarray,
    sitefreq: np.ndarray,
    pseudocounts: float,
    max_bin: int,
    device: torch.device | None = None,
    chunk_size: int = 50_000,
) -> np.ndarray:
    dev = device or get_device()
    n_inst, n_attr = X.shape
    dim = n_attr * max_bin
    acc = torch.zeros((dim, dim), dtype=torch.float64, device=dev)
    col_off = torch.arange(n_attr, device=dev, dtype=torch.long)[None, :] * max_bin
    for start in range(0, n_inst, chunk_size):
        stop = min(start + chunk_size, n_inst)
        chunk = np.asarray(X[start:stop], dtype=np.int64)
        cmin, cmax = int(chunk.min()), int(chunk.max())
        if cmin < 0 or cmax >= max_bin:
            raise ValueError(f"Discrete bin out of bounds [0, {max_bin}): [{cmin}, {cmax}]")
        x_t = torch.as_tensor(chunk, dtype=torch.long, device=dev) + col_off
        O = torch.zeros((stop - start, dim), dtype=torch.float64, device=dev)
        O.scatter_(1, x_t, 1.0)
        acc += O.T @ O
    pf = (acc.cpu().numpy() / float(n_inst)).reshape(n_attr, max_bin, n_attr, max_bin)
    pf = (1.0 - pseudocounts) * pf + pseudocounts / float(max_bin ** 2)
    for i in range(n_attr):
        pf[i, :, i, :] = 0.0
        np.fill_diagonal(pf[i, :, i, :], sitefreq[i, :])
    return np.ascontiguousarray(pf, dtype=np.float64)


def fast_compute_energy(
    est: BaseEFC,
    X: np.ndarray,
    device: torch.device | None = None,
    chunk_size: int = 50_000,
) -> np.ndarray:
    dev = device or get_device()
    n_inst, n_attr = X.shape
    max_bin = int(est.max_bin)
    b1 = max_bin - 1
    dummy_idx = n_attr * b1
    U_t = torch.as_tensor(np.triu(np.asarray(est.coupling_matrix_, dtype=np.float64)), dtype=torch.float64, device=dev)
    h_t = torch.as_tensor(np.asarray(est.local_fields_, dtype=np.float64), dtype=torch.float64, device=dev)
    col_off = torch.arange(n_attr, device=dev, dtype=torch.long)[None, :] * b1
    energies = np.empty(n_inst, dtype=np.float64)
    for start in range(0, n_inst, chunk_size):
        stop = min(start + chunk_size, n_inst)
        chunk = np.asarray(X[start:stop], dtype=np.int64)
        cmin, cmax = int(chunk.min()), int(chunk.max())
        if cmin < 0 or cmax >= max_bin:
            raise ValueError(f"Discrete bin out of bounds [0, {max_bin}): [{cmin}, {cmax}]")
        x_t = torch.as_tensor(chunk, dtype=torch.long, device=dev)
        cols = torch.where(x_t < b1, col_off + x_t, dummy_idx)
        O_full = torch.zeros((stop - start, dummy_idx + 1), dtype=torch.float64, device=dev)
        O_full.scatter_(1, cols, 1.0)
        O = O_full[:, :dummy_idx]
        OU = O @ U_t
        e = -(O * OU).sum(dim=1) - (O @ h_t)
        energies[start:stop] = e.cpu().numpy()
    return energies


def verify_equivalence(device: torch.device) -> None:
    rng = np.random.default_rng(12345)
    max_bin = 30
    psd = 0.5
    X_syn = rng.integers(0, max_bin, size=(2000, 71), dtype=np.int64)
    X_syn[0, :] = max_bin - 1
    X_syn[:, 69] = 0

    sf_cy = np.asarray(cy_fast.site_freq(X_syn, psd, max_bin), dtype=np.float64)
    sf_fa = fast_site_freq(X_syn, psd, max_bin, device=device)
    diff_sf = float(np.max(np.abs(sf_cy - sf_fa)))

    pf_cy = np.asarray(cy_fast.pair_freq(X_syn, sf_cy, psd, max_bin), dtype=np.float64)
    pf_fa = fast_pair_freq(X_syn, sf_fa, psd, max_bin, device=device)
    diff_pf = float(np.max(np.abs(pf_cy - pf_fa)))

    est_cy = BaseEFC(max_bin=max_bin, pseudocounts=psd, cutoff_quantile=0.95).fit(X_syn)
    e_cy = np.asarray(cy_fast.compute_energy(est_cy, X_syn), dtype=np.float64)
    e_fa = fast_compute_energy(est_cy, X_syn, device=device)
    diff_e = float(np.max(np.abs(e_cy - e_fa)))

    print(
        f"[equiv-check on {device}] max_abs_diff site={diff_sf:.3e}, pair={diff_pf:.3e}, energy={diff_e:.3e}",
        flush=True,
    )
    if not (diff_sf < 1e-13 and diff_pf < 1e-13 and diff_e < 1e-11):
        raise AssertionError(f"Equivalence assertion failed: site={diff_sf}, pair={diff_pf}, energy={diff_e}")


def fit_base_efc_fast(
    X_disc: np.ndarray,
    max_bin: int = 30,
    pseudocounts: float = 0.5,
    cutoff_quantile: float = 0.95,
    device: torch.device | None = None,
) -> BaseEFC:
    dev = device or get_device()
    est = BaseEFC(max_bin=max_bin, pseudocounts=pseudocounts, cutoff_quantile=cutoff_quantile)
    est.sitefreq_ = fast_site_freq(X_disc, pseudocounts, max_bin, device=dev)
    est.pairfreq_ = fast_pair_freq(X_disc, est.sitefreq_, pseudocounts, max_bin, device=dev)
    corr_cm = cy_fast.coupling(est.pairfreq_, est.sitefreq_, pseudocounts, max_bin)
    lf = cy_fast.local_fields(corr_cm, est.pairfreq_, est.sitefreq_, pseudocounts, max_bin)
    est.coupling_matrix_ = np.log(corr_cm)
    est.local_fields_ = np.log(lf)
    if not (np.all(np.isfinite(est.coupling_matrix_)) and np.all(np.isfinite(est.local_fields_))):
        raise ValueError("Non-finite values in fitted EFC coupling_matrix_ or local_fields_")
    energies = fast_compute_energy(est, X_disc, device=dev)
    energies_sorted = np.sort(energies, axis=None)
    est.cutoff_ = float(energies_sorted[int(energies_sorted.shape[0] * cutoff_quantile)])
    est.X_ = None
    return est


def min_class_energy_fast(
    clf: EnergyBasedFlowClassifier,
    features: np.ndarray,
    device: torch.device | None = None,
    batch: int = 250_000,
    already_discretized: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    dev = device or get_device()
    n = len(features)
    energies = np.empty(n, dtype=np.float64)
    labels = np.empty(n, dtype=np.int64)
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        chunk = np.asarray(features[start:stop])
        if already_discretized:
            transformed = np.asarray(chunk, dtype=np.int64)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                transformed = np.array(clf.preprocessor_.transform(chunk), dtype=np.int64, copy=True, order="C")
        stacked = np.vstack([fast_compute_energy(est, transformed, device=dev) for est in clf.estimators_])
        labels[start:stop] = stacked.argmin(axis=0)
        energies[start:stop] = stacked.min(axis=0)
    if not np.all(np.isfinite(energies)):
        raise ValueError("Non-finite energies encountered in min_class_energy_fast")
    return np.asarray(clf.classes_)[labels], energies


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


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Running on device={device}", flush=True)
    verify_equivalence(device)

    np.random.seed(SEED)
    reference = torch.load(BUNDLE, map_location="cpu", weights_only=True)
    arrays, identity = open_and_verify_known_cache(reference)
    print(f"LW4 cache verified train={arrays['X_train'].shape} val={arrays['X_val'].shape}", flush=True)

    started = time.perf_counter()
    clf = EnergyBasedFlowClassifier(pseudocounts=0.5, cutoff_quantile=0.95, n_bins=30, n_jobs=1)
    numeric_transformer = Pipeline(
        steps=[
            ("scaler", MaxAbsScaler()),
            ("discretizer", KBinsDiscretizer(n_bins=clf.n_bins, encode="ordinal", strategy="quantile")),
        ]
    )
    clf.preprocessor_ = ColumnTransformer([("categorical", "passthrough", [])], remainder=numeric_transformer)
    X_train = np.asarray(arrays["X_train"])
    y_train_raw = np.asarray(arrays["y_train"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        X_disc = np.array(clf.preprocessor_.fit_transform(X_train), dtype=np.int64, copy=True, order="C")
    clf.max_bin_ = int(np.max(X_disc) + 1)
    clf.n_features_in_ = int(X_disc.shape[1])
    clf.target_type_ = "multiclass"
    clf.classes_, y_inv = np.unique(y_train_raw, return_inverse=True)

    estimators = []
    for idx in range(len(clf.classes_)):
        t_c = time.perf_counter()
        sel = y_inv == idx
        est = fit_base_efc_fast(
            X_disc[sel],
            max_bin=clf.max_bin_,
            pseudocounts=clf.pseudocounts,
            cutoff_quantile=clf.cutoff_quantile,
            device=device,
        )
        estimators.append(est)
        n_sel = int(sel.sum())
        dt_c = time.perf_counter() - t_c
        print(f"  class {clf.classes_[idx]} (n={n_sel}) fitted in {dt_c:.2f}s", flush=True)
    clf.estimators_ = estimators
    del X_train, X_disc
    gc.collect()
    print(f"EFC accelerated fit done in {time.perf_counter() - started:.2f}s", flush=True)

    _, val_energy = min_class_energy_fast(clf, arrays["X_val"], device=device)
    threshold = quantile_p95(val_energy)
    print(f"val P95={threshold:.6f} val_rej={(val_energy > threshold).mean():.6f}", flush=True)

    bundle_path = OUTPUT / "freeze_bundle.pkl"
    tmp_bundle = OUTPUT / "freeze_bundle.pkl.tmp"
    with tmp_bundle.open("wb") as f:
        pickle.dump(
            {
                "method": "EFC",
                "training_revision": "efc_lw4_strict_frozen_v1",
                "seed": SEED,
                "threshold": threshold,
                "clf": clf,
                "known_classes": list(reference["known_classes"]),
                "unknown_classes": list(reference["unknown_classes"]),
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp_bundle.replace(bundle_path)
    write_json(
        OUTPUT / "protocol_frozen.json",
        {
            "method": "EFC",
            "training_revision": "efc_lw4_strict_frozen_v1",
            "seed": SEED,
            "pseudocounts": 0.5,
            "cutoff_quantile": 0.95,
            "n_bins": 30,
            "threshold": "known-val minimum-energy P95 inverted_cdf",
            "threshold_value": threshold,
            "bundle_path": str(bundle_path),
            "bundle_sha256": sha_file(bundle_path),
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

    print("materializing LW4 test after freeze", flush=True)
    prepared = StrictTimeDataModule(make_lw4_config(reference)).prepare_test_from_frozen(reference)
    expected_test = json.loads(TEST_AUDIT.read_text(encoding="utf-8"))["test_row_ids_sha256"]
    actual_test = {key: row_hash(prepared.split_row_ids[key]) for key in ("test", "unknown_test")}
    if actual_test != expected_test:
        raise ValueError(f"test row ids differ: {actual_test} != {expected_test}")

    pred_known, energy_known = min_class_energy_fast(clf, prepared.X_known_test, device=device)
    _, energy_unknown = min_class_energy_fast(clf, prepared.X_unknown_test, device=device)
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
        "training_revision": "efc_lw4_strict_frozen_v1",
        "split_version": identity["split_version"],
        "known_accuracy": float(accuracy_score(prepared.y_known_test, pred_known)),
        "known_macro_f1_pre_rejection": float(
            f1_score(prepared.y_known_test, pred_known, labels=class_ids, average="macro", zero_division=0)
        ),
        "known_macro_f1_post_rejection": float(
            f1_score(prepared.y_known_test, rejected, labels=class_ids, average="macro", zero_division=0)
        ),
        "overall": binary_metrics(energy_known, energy_unknown, threshold),
        "per_unknown_class": per_unknown,
        "macro_auroc_four_unknown": float(np.mean([row["auroc"] for row in per_unknown.values()])),
        "test_row_ids_sha256": actual_test,
        "checkpoint_and_threshold_frozen_before_test_read": True,
    }
    write_json(OUTPUT / "metrics.json", report)
    print(
        f"DONE LW4 seed_42_frozen acc={report['known_accuracy']:.4f} "
        f"f1={report['known_macro_f1_pre_rejection']:.4f} "
        f"auroc={report['overall']['auroc']:.4f} "
        f"aupr={report['overall']['aupr_unknown']:.4f} "
        f"det={report['overall']['unknown_detection_rate']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
