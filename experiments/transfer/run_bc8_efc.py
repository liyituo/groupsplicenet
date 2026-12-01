"""BC8 Cross-Dataset Zero-Shot & Recalibration Transfer Evaluation for SOTA3 (EFC).

Evaluates the frozen LW4 seed-42 EFC model (plus target threshold recalibration and target
Benign/Class refit variants) under the exact same splits, preprocessors, and metrics as BC8/code/run_bc8.py.
Asserts 100% split-count equality against BC8/results/bc8_metrics.json before scoring.
"""
from __future__ import annotations

import copy
import json
import pickle
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, MaxAbsScaler

ROOT = Path("/root/autodl-tmp/PGE-ProtoNet")
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "BC4" / "code"))
sys.path.insert(0, str(ROOT / "LW8" / "code"))
sys.path.insert(0, str(ROOT / "sota3_20261119_1611_EFC"))
sys.path.insert(0, str(ROOT / "LW4" / "sota" / "EFC_20261120" / "code"))

import config as cfg
import dataset
import eval_2018_on_2017 as e2017
from efc import EnergyBasedFlowClassifier
from fit_freeze_efc_lw4_strict import (
    fit_base_efc_fast,
    get_device,
    min_class_energy_fast,
    verify_equivalence,
)
from run_bc4_group_splice import parse_insdn_timestamps, register_insdn

BC8_DIR = ROOT / "BC8"
OUT_DIR = BC8_DIR / "results"
BC8_JSON = OUT_DIR / "bc8_metrics.json"
GSN_BUNDLE = ROOT / "LW4/CICIDS2018_A_group_swap/seed_42/freeze_bundle.pt"
EFC_BUNDLE = ROOT / "LW4/sota/EFC_20261120/seed_42_frozen/freeze_bundle.pkl"
SEED = 42


def p95(arr: np.ndarray) -> float:
    s = np.sort(np.asarray(arr, dtype=np.float64))
    idx = max(0, min(int(np.ceil(0.95 * len(s))) - 1, len(s) - 1))
    return float(s[idx])


def binary_metrics(ks: np.ndarray, us: np.ndarray, thr: float) -> dict[str, Any]:
    y = np.r_[np.zeros(len(ks), dtype=np.int8), np.ones(len(us), dtype=np.int8)]
    s = np.r_[ks, us]
    return {
        "n_known": int(len(ks)),
        "n_unknown": int(len(us)),
        "auroc": float(roc_auc_score(y, s)),
        "aupr_unknown": float(average_precision_score(y, s)),
        "unknown_detection_rate": float((us > thr).mean()),
        "known_rejection_rate": float((ks > thr).mean()),
        "threshold": float(thr),
    }


def eval_detection_block(
    ks: np.ndarray,
    us: np.ndarray,
    thr: float,
    unk_names: np.ndarray,
) -> dict[str, Any]:
    overall = binary_metrics(ks, us, thr)
    per_class = {}
    for name in sorted(set(map(str, unk_names))):
        m = unk_names == name
        per_class[name] = binary_metrics(ks, us[m], thr)
    macro_auroc = float(np.mean([v["auroc"] for v in per_class.values()])) if per_class else None
    macro_det = float(np.mean([v["unknown_detection_rate"] for v in per_class.values()])) if per_class else None
    return {
        "overall": overall,
        "macro_auroc": macro_auroc,
        "macro_detection_rate": macro_det,
        "per_unknown_class": per_class,
    }


def post_rejection_f1(
    y_true: np.ndarray,
    preds: np.ndarray,
    ks: np.ndarray,
    thr: float,
    present_labels: list[int],
) -> dict[str, float]:
    rejected = ks > thr
    post = np.where(rejected, -1, preds)
    return {
        "accuracy_pre": float(accuracy_score(y_true, preds)),
        "macro_f1_present_pre": float(f1_score(y_true, preds, labels=present_labels, average="macro", zero_division=0)),
        "macro_f1_present_post": float(f1_score(y_true, post, labels=present_labels, average="macro", zero_division=0)),
        "macro_f1_all8_pre": float(f1_score(y_true, preds, labels=list(range(8)), average="macro", zero_division=0)),
        "macro_f1_all8_post": float(f1_score(y_true, post, labels=list(range(8)), average="macro", zero_division=0)),
    }


def fit_full_efc_target(
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    device: torch.device,
    n_bins: int = 30,
    pseudocounts: float = 0.5,
    cutoff_quantile: float = 0.95,
) -> EnergyBasedFlowClassifier:
    np.random.seed(SEED)
    clf = EnergyBasedFlowClassifier(pseudocounts=pseudocounts, cutoff_quantile=cutoff_quantile, n_bins=n_bins, n_jobs=1)
    numeric_transformer = Pipeline(
        steps=[
            ("scaler", MaxAbsScaler()),
            ("discretizer", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")),
        ]
    )
    clf.preprocessor_ = ColumnTransformer([("categorical", "passthrough", [])], remainder=numeric_transformer)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        X_disc = np.array(clf.preprocessor_.fit_transform(np.asarray(X_cal)), dtype=np.int64, copy=True, order="C")
    clf.max_bin_ = int(np.max(X_disc) + 1)
    clf.n_features_in_ = int(X_disc.shape[1])
    clf.target_type_ = "multiclass"
    clf.classes_, y_inv = np.unique(y_cal, return_inverse=True)
    clf.estimators_ = [
        fit_base_efc_fast(
            X_disc[y_inv == idx],
            max_bin=clf.max_bin_,
            pseudocounts=pseudocounts,
            cutoff_quantile=cutoff_quantile,
            device=device,
        )
        for idx in range(len(clf.classes_))
    ]
    return clf


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"BC8 EFC running on {device}", flush=True)
    verify_equivalence(device)

    bc8_ref = json.loads(BC8_JSON.read_text(encoding="utf-8"))
    gsn_b = torch.load(GSN_BUNDLE, map_location="cpu", weights_only=False)
    pp_2018 = dataset.FeaturePreprocessor.from_dict(gsn_b["preprocessor"])
    feature_names = tuple(pp_2018.feature_names)
    group_dims = tuple(int(v) for v in gsn_b["group_dims"])
    known_2018 = list(gsn_b["known_classes"])

    with EFC_BUNDLE.open("rb") as f:
        efc_b = pickle.load(f)
    clf0: EnergyBasedFlowClassifier = efc_b["clf"]
    thr0 = float(efc_b["threshold"])
    if list(clf0.classes_) != list(range(len(known_2018))):
        raise ValueError(f"Expected EFC classes [0..7], got {clf0.classes_}")

    # =========================================================================
    # PART A: InSDN (complete 71-dim CICFlowMeter + 30s time-bins)
    # =========================================================================
    print("\n=== PART A: InSDN (EFC) ===", flush=True)
    register_insdn()
    insdn_dir = ROOT / "data/insdn/InSDN_DatasetCSV"
    frames = []
    for f in sorted(insdn_dir.glob("*.csv")):
        info = dataset.inspect_csv_header(f)
        raw_df = pd.read_csv(f, low_memory=False)
        out = pd.DataFrame()
        for fn in feature_names:
            out[fn] = pd.to_numeric(raw_df.iloc[:, info.canonical_to_indices[fn][0]], errors="coerce")
        out["_label"] = raw_df.iloc[:, info.label_index].astype(str).str.strip()
        ts, _ = parse_insdn_timestamps(raw_df.iloc[:, info.timestamp_index])
        out["_bin"] = ((ts - pd.Timestamp("1970-01-01")) // pd.Timedelta("30s")).to_numpy()
        out["_file"] = f.name
        frames.append(out)
    df_insdn = pd.concat(frames, ignore_index=True)

    rng = np.random.default_rng(SEED)
    df_insdn["_group"] = (df_insdn["_file"] + "_" + df_insdn["_bin"].astype(str)).astype(str)
    cal_idx, test_idx = [], []
    insdn_known_classes = ["Normal", "DoS", "DDoS", "BFA"]
    insdn_unk_classes = ["Probe", "Web-Attack", "BOTNET", "U2R"]
    for lbl in insdn_known_classes:
        sub = df_insdn.index[df_insdn["_label"] == lbl].to_numpy()
        grps = df_insdn.loc[sub, "_group"].to_numpy(dtype=object)
        uniq = np.unique(grps).copy()
        rng.shuffle(uniq)
        half = max(1, len(uniq) // 2)
        is_cal = np.isin(grps, list(set(uniq[:half])))
        cal_idx.append(sub[is_cal])
        test_idx.append(sub[~is_cal])
    cal_idx = np.sort(np.concatenate(cal_idx))
    test_idx = np.sort(np.concatenate(test_idx))
    unk_idx = np.flatnonzero(df_insdn["_label"].isin(insdn_unk_classes).to_numpy())

    cal_lbls_i = df_insdn.loc[cal_idx, "_label"].to_numpy()
    test_lbls_i = df_insdn.loc[test_idx, "_label"].to_numpy()
    unk_lbls_i = df_insdn.loc[unk_idx, "_label"].to_numpy()
    cal_benign_mask_i = cal_lbls_i == "Normal"
    test_benign_mask_i = test_lbls_i == "Normal"

    insdn_split_actual = {
        "cal_known": int(len(cal_idx)),
        "cal_benign": int(cal_benign_mask_i.sum()),
        "test_known": int(len(test_idx)),
        "test_benign": int(test_benign_mask_i.sum()),
        "unknown_test": int(len(unk_idx)),
        "per_known_cal": {k: int((cal_lbls_i == k).sum()) for k in insdn_known_classes},
        "per_known_test": {k: int((test_lbls_i == k).sum()) for k in insdn_known_classes},
        "per_unknown_test": {k: int((unk_lbls_i == k).sum()) for k in insdn_unk_classes},
    }
    if insdn_split_actual != bc8_ref["insdn"]["split"]:
        raise AssertionError(f"InSDN split mismatch! actual={insdn_split_actual} expected={bc8_ref['insdn']['split']}")
    print("InSDN split verified 100% identical to bc8_metrics.json", flush=True)

    raw_insdn = df_insdn[list(feature_names)].to_numpy(dtype=np.float32)
    x_ic_2018, _ = pp_2018.transform(raw_insdn[cal_idx], "insdn_cal_2018pp")
    x_it_2018, _ = pp_2018.transform(raw_insdn[test_idx], "insdn_test_2018pp")
    x_iu_2018, _ = pp_2018.transform(raw_insdn[unk_idx], "insdn_unk_2018pp")

    def coarse_acc_insdn(preds: np.ndarray, lbls: np.ndarray) -> float:
        ok = np.zeros(len(preds), dtype=bool)
        ok |= (lbls == "Normal") & (preds == 0)
        ok |= (lbls == "DoS") & np.isin(preds, [3, 4, 5])
        ok |= (lbls == "DDoS") & np.isin(preds, [1, 2])
        ok |= (lbls == "BFA") & np.isin(preds, [6, 7])
        return float(ok.mean())

    efc_ic_p0, efc_ic_s0 = min_class_energy_fast(clf0, x_ic_2018, device=device)
    efc_it_p0, efc_it_s0 = min_class_energy_fast(clf0, x_it_2018, device=device)
    _, efc_iu_s0 = min_class_energy_fast(clf0, x_iu_2018, device=device)

    # Regime 0 (InSDN)
    i_r0 = {
        "EFC": {
            "coarse_known_acc": coarse_acc_insdn(efc_it_p0, test_lbls_i),
            **eval_detection_block(efc_it_s0, efc_iu_s0, thr0, unk_lbls_i),
            "benign_only_eval": eval_detection_block(efc_it_s0[test_benign_mask_i], efc_iu_s0, thr0, unk_lbls_i),
        }
    }

    # Regime 1 (InSDN): Threshold Recal + Self-Routed Class Refit
    clf_i_sr = copy.deepcopy(clf0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        x_ic_disc = np.array(clf_i_sr.preprocessor_.transform(x_ic_2018), dtype=np.int64, copy=True, order="C")
    cal_y_sr = efc_ic_p0.copy()
    cal_y_sr[cal_benign_mask_i] = 0
    upd_i_sr: dict[str, int] = {}
    for idx, c in enumerate(clf_i_sr.classes_):
        sel = cal_y_sr == c
        cnt = int(sel.sum())
        if cnt >= 8:
            clf_i_sr.estimators_[idx] = fit_base_efc_fast(
                x_ic_disc[sel],
                max_bin=clf_i_sr.max_bin_,
                pseudocounts=clf_i_sr.pseudocounts,
                cutoff_quantile=clf_i_sr.cutoff_quantile,
                device=device,
            )
            upd_i_sr[str(int(c))] = cnt
    _, sr_ic_s = min_class_energy_fast(clf_i_sr, x_ic_disc, device=device, already_discretized=True)
    sr_it_p, sr_it_s = min_class_energy_fast(clf_i_sr, x_it_2018, device=device)
    _, sr_iu_s = min_class_energy_fast(clf_i_sr, x_iu_2018, device=device)
    i_r1 = {
        "EFC": {
            "coarse_known_acc": coarse_acc_insdn(efc_it_p0, test_lbls_i),
            **eval_detection_block(efc_it_s0, efc_iu_s0, p95(efc_ic_s0), unk_lbls_i),
        },
        "EFC (Self-Routed Refit)": {
            "updated_classes": upd_i_sr,
            "coarse_known_acc": coarse_acc_insdn(sr_it_p, test_lbls_i),
            **eval_detection_block(sr_it_s, sr_iu_s, p95(sr_ic_s), unk_lbls_i),
        },
    }

    # Regime 1B (InSDN): Benign Threshold Recal + Benign Class-0 Refit
    th_b_i = p95(efc_ic_s0[cal_benign_mask_i])
    clf_i_b = copy.deepcopy(clf0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        x_ic_b_disc = np.array(clf_i_b.preprocessor_.transform(x_ic_2018[cal_benign_mask_i]), dtype=np.int64, copy=True, order="C")
    clf_i_b.estimators_[0] = fit_base_efc_fast(
        x_ic_b_disc,
        max_bin=clf_i_b.max_bin_,
        pseudocounts=clf_i_b.pseudocounts,
        cutoff_quantile=clf_i_b.cutoff_quantile,
        device=device,
    )
    _, b_ic_s = min_class_energy_fast(clf_i_b, x_ic_b_disc, device=device, already_discretized=True)
    _, b_it_s = min_class_energy_fast(clf_i_b, x_it_2018, device=device)
    _, b_iu_s = min_class_energy_fast(clf_i_b, x_iu_2018, device=device)
    th_b_refit_i = p95(b_ic_s)
    i_r1b = {
        "EFC": {
            **eval_detection_block(efc_it_s0[test_benign_mask_i], efc_iu_s0, th_b_i, unk_lbls_i),
            "all_known_eval": eval_detection_block(efc_it_s0, efc_iu_s0, th_b_i, unk_lbls_i),
        },
        "EFC (Benign Refit)": {
            **eval_detection_block(b_it_s[test_benign_mask_i], b_iu_s, th_b_refit_i, unk_lbls_i),
            "all_known_eval": eval_detection_block(b_it_s, b_iu_s, th_b_refit_i, unk_lbls_i),
        },
    }

    # Regime 2 (InSDN): Target PP + Frozen EFC (Thr Recal) vs Target Refit (Full Target Labels)
    dummy_cfg = cfg.ExperimentConfig(dataset="INSDN", use_log1p=True, log1p_mode="auto")
    pp_insdn, _ = dataset.FeaturePreprocessor.fit(raw_insdn[cal_idx], feature_names, dummy_cfg)
    x_ic_tgt, _ = pp_insdn.transform(raw_insdn[cal_idx], "insdn_cal_tgtpp")
    x_it_tgt, _ = pp_insdn.transform(raw_insdn[test_idx], "insdn_test_tgtpp")
    x_iu_tgt, _ = pp_insdn.transform(raw_insdn[unk_idx], "insdn_unk_tgtpp")

    _, efc2_ic_s = min_class_energy_fast(clf0, x_ic_tgt, device=device)
    efc2_it_p, efc2_it_s = min_class_energy_fast(clf0, x_it_tgt, device=device)
    _, efc2_iu_s = min_class_energy_fast(clf0, x_iu_tgt, device=device)

    coarse_y_map = {"Normal": 0, "DoS": 1, "DDoS": 2, "BFA": 3}
    y_ic_coarse = np.array([coarse_y_map[s] for s in cal_lbls_i], dtype=np.int64)
    y_it_coarse = np.array([coarse_y_map[s] for s in test_lbls_i], dtype=np.int64)
    clf_i_tgt = fit_full_efc_target(x_ic_tgt, y_ic_coarse, device=device)
    _, tgt_ic_s = min_class_energy_fast(clf_i_tgt, x_ic_tgt, device=device)
    tgt_it_p, tgt_it_s = min_class_energy_fast(clf_i_tgt, x_it_tgt, device=device)
    _, tgt_iu_s = min_class_energy_fast(clf_i_tgt, x_iu_tgt, device=device)

    i_r2 = {
        "EFC": {
            "coarse_known_acc": coarse_acc_insdn(efc2_it_p, test_lbls_i),
            **eval_detection_block(efc2_it_s, efc2_iu_s, p95(efc2_ic_s), unk_lbls_i),
        },
        "EFC (Target Refit)": {
            "coarse_known_acc": float(accuracy_score(y_it_coarse, tgt_it_p)),
            **eval_detection_block(tgt_it_s, tgt_iu_s, p95(tgt_ic_s), unk_lbls_i),
        },
    }
    print("PART A InSDN done.", flush=True)

    # =========================================================================
    # PART B: CICIDS2017 (LW8 exact held-out split)
    # =========================================================================
    print("\n=== PART B: CICIDS2017 (EFC) ===", flush=True)
    schema = e2017.schema_from_names(feature_names, group_dims)

    class DummyLogger:
        def info(self, *a, **k):
            pass

    frame17, _ = e2017.load_2017_with_2018_schema(ROOT / "data/cicids2017", schema, DummyLogger())
    labels17 = frame17["_label_canonical"].to_numpy(dtype=object)
    k_mask17, pu_mask17, ex_mask17 = e2017.partition_roles(labels17)
    k_pos = np.flatnonzero(k_mask17)
    local_names = tuple(e2017.KNOWN_2017_TO_2018)
    local_index = {n: i for i, n in enumerate(local_names)}
    local_y = np.fromiter((local_index[str(labels17[i])] for i in k_pos), dtype=np.int64, count=k_pos.size)
    cfg17 = cfg.ExperimentConfig(
        dataset="CICIDS2017",
        known_classes=local_names,
        unknown_classes=e2017.PROTOCOL_UNKNOWN_2017,
        seed=SEED,
        split_strategy="group",
        group_key="time",
        group_time_bin_seconds=30,
    )
    g_ids, _ = dataset._build_group_ids(frame17, k_pos, cfg17, schema.feature_names)
    loc_pos, _ = dataset._group_aware_split(g_ids[k_pos], local_y, len(local_names), cfg17)
    val_pos17 = np.sort(k_pos[loc_pos["val"]])
    test_pos17 = np.sort(k_pos[loc_pos["test"]])
    unk_pos17 = np.flatnonzero(pu_mask17)
    ex_pos17 = np.flatnonzero(ex_mask17)

    cic17_split_actual = {
        "val_known": int(len(val_pos17)),
        "test_known": int(len(test_pos17)),
        "primary_unknown": int(len(unk_pos17)),
        "extra_unknown": int(len(ex_pos17)),
    }
    if cic17_split_actual != bc8_ref["cicids2017"]["split"]:
        raise AssertionError(
            f"CICIDS2017 split mismatch! actual={cic17_split_actual} expected={bc8_ref['cicids2017']['split']}"
        )
    print("CICIDS2017 split verified 100% identical to bc8_metrics.json", flush=True)

    raw_v17 = frame17.iloc[val_pos17][list(feature_names)].to_numpy(dtype=np.float32)
    raw_t17 = frame17.iloc[test_pos17][list(feature_names)].to_numpy(dtype=np.float32)
    raw_u17 = frame17.iloc[unk_pos17][list(feature_names)].to_numpy(dtype=np.float32)
    raw_e17 = frame17.iloc[ex_pos17][list(feature_names)].to_numpy(dtype=np.float32)

    y_v17, _, _ = e2017.map_labels(labels17[val_pos17], known_2018)
    y_t17, _, _ = e2017.map_labels(labels17[test_pos17], known_2018)
    present_labels17 = sorted(set(y_t17.tolist()))
    unk_names17 = labels17[unk_pos17]
    ex_names17 = labels17[ex_pos17]
    val_b_mask17 = y_v17 == 0
    test_b_mask17 = y_t17 == 0

    x_v17, _ = pp_2018.transform(raw_v17, "v17")
    x_t17, _ = pp_2018.transform(raw_t17, "t17")
    x_u17, _ = pp_2018.transform(raw_u17, "u17")
    x_e17, _ = pp_2018.transform(raw_e17, "e17")

    efc17_vp0, efc17_vs0 = min_class_energy_fast(clf0, x_v17, device=device)
    efc17_tp0, efc17_ts0 = min_class_energy_fast(clf0, x_t17, device=device)
    _, efc17_us0 = min_class_energy_fast(clf0, x_u17, device=device)
    _, efc17_es0 = min_class_energy_fast(clf0, x_e17, device=device)

    # Regime 0 (CICIDS2017)
    c17_r0 = {
        "EFC": {
            **post_rejection_f1(y_t17, efc17_tp0, efc17_ts0, thr0, present_labels17),
            "primary": eval_detection_block(efc17_ts0, efc17_us0, thr0, unk_names17),
            "primary_benign_only_eval": eval_detection_block(efc17_ts0[test_b_mask17], efc17_us0, thr0, unk_names17),
            "extra": eval_detection_block(efc17_ts0, efc17_es0, thr0, ex_names17),
        }
    }

    # Regime 1 (CICIDS2017): Threshold Recal + 2017 7-Class Refit (HOIC kept frozen)
    clf17_cls = copy.deepcopy(clf0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        x_v17_disc = np.array(clf17_cls.preprocessor_.transform(x_v17), dtype=np.int64, copy=True, order="C")
    upd_17_cls: dict[str, int] = {}
    for idx, c in enumerate(clf17_cls.classes_):
        sel = y_v17 == c
        cnt = int(sel.sum())
        if cnt > 0:
            clf17_cls.estimators_[idx] = fit_base_efc_fast(
                x_v17_disc[sel],
                max_bin=clf17_cls.max_bin_,
                pseudocounts=clf17_cls.pseudocounts,
                cutoff_quantile=clf17_cls.cutoff_quantile,
                device=device,
            )
            upd_17_cls[str(int(c))] = cnt
    _, c17_cls_vs = min_class_energy_fast(clf17_cls, x_v17_disc, device=device, already_discretized=True)
    c17_cls_tp, c17_cls_ts = min_class_energy_fast(clf17_cls, x_t17, device=device)
    _, c17_cls_us = min_class_energy_fast(clf17_cls, x_u17, device=device)
    _, c17_cls_es = min_class_energy_fast(clf17_cls, x_e17, device=device)

    th_r1_17 = p95(efc17_vs0)
    th_r1_17_cls = p95(c17_cls_vs)
    c17_r1 = {
        "EFC": {
            **post_rejection_f1(y_t17, efc17_tp0, efc17_ts0, th_r1_17, present_labels17),
            "primary": eval_detection_block(efc17_ts0, efc17_us0, th_r1_17, unk_names17),
            "extra": eval_detection_block(efc17_ts0, efc17_es0, th_r1_17, ex_names17),
        },
        "EFC (2017 Class Refit)": {
            "updated_classes": upd_17_cls,
            **post_rejection_f1(y_t17, c17_cls_tp, c17_cls_ts, th_r1_17_cls, present_labels17),
            "primary": eval_detection_block(c17_cls_ts, c17_cls_us, th_r1_17_cls, unk_names17),
            "extra": eval_detection_block(c17_cls_ts, c17_cls_es, th_r1_17_cls, ex_names17),
        },
    }

    # Regime 1B (CICIDS2017): Benign Threshold Recal + Benign Class-0 Refit
    th_b17 = p95(efc17_vs0[val_b_mask17])
    clf17_b = copy.deepcopy(clf0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        x_v17_b_disc = np.array(clf17_b.preprocessor_.transform(x_v17[val_b_mask17]), dtype=np.int64, copy=True, order="C")
    clf17_b.estimators_[0] = fit_base_efc_fast(
        x_v17_b_disc,
        max_bin=clf17_b.max_bin_,
        pseudocounts=clf17_b.pseudocounts,
        cutoff_quantile=clf17_b.cutoff_quantile,
        device=device,
    )
    _, b17_vs = min_class_energy_fast(clf17_b, x_v17_b_disc, device=device, already_discretized=True)
    _, b17_ts = min_class_energy_fast(clf17_b, x_t17, device=device)
    _, b17_us = min_class_energy_fast(clf17_b, x_u17, device=device)
    th_b17_refit = p95(b17_vs)
    c17_r1b = {
        "EFC": {
            **eval_detection_block(efc17_ts0[test_b_mask17], efc17_us0, th_b17, unk_names17),
            "all_known_eval": eval_detection_block(efc17_ts0, efc17_us0, th_b17, unk_names17),
        },
        "EFC (Benign Refit)": {
            **eval_detection_block(b17_ts[test_b_mask17], b17_us, th_b17_refit, unk_names17),
            "all_known_eval": eval_detection_block(b17_ts, b17_us, th_b17_refit, unk_names17),
        },
    }

    # Regime 2 (CICIDS2017): Target PP (Protocol=2018 median) + Frozen EFC vs Target Refit
    proto_idx = feature_names.index("Protocol")
    raw_v_fix = raw_v17.copy(); raw_v_fix[:, proto_idx] = pp_2018.median[proto_idx]
    raw_t_fix = raw_t17.copy(); raw_t_fix[:, proto_idx] = pp_2018.median[proto_idx]
    raw_u_fix = raw_u17.copy(); raw_u_fix[:, proto_idx] = pp_2018.median[proto_idx]
    raw_e_fix = raw_e17.copy(); raw_e_fix[:, proto_idx] = pp_2018.median[proto_idx]
    pp_17, _ = dataset.FeaturePreprocessor.fit(raw_v_fix, feature_names, cfg17)
    xv2, _ = pp_17.transform(raw_v_fix, "v2")
    xt2, _ = pp_17.transform(raw_t_fix, "t2")
    xu2, _ = pp_17.transform(raw_u_fix, "u2")
    xe2, _ = pp_17.transform(raw_e_fix, "e2")

    _, efc2_17_vs = min_class_energy_fast(clf0, xv2, device=device)
    efc2_17_tp, efc2_17_ts = min_class_energy_fast(clf0, xt2, device=device)
    _, efc2_17_us = min_class_energy_fast(clf0, xu2, device=device)
    _, efc2_17_es = min_class_energy_fast(clf0, xe2, device=device)

    clf17_tgt = fit_full_efc_target(xv2, y_v17, device=device)
    _, tgt17_vs = min_class_energy_fast(clf17_tgt, xv2, device=device)
    tgt17_tp, tgt17_ts = min_class_energy_fast(clf17_tgt, xt2, device=device)
    _, tgt17_us = min_class_energy_fast(clf17_tgt, xu2, device=device)
    _, tgt17_es = min_class_energy_fast(clf17_tgt, xe2, device=device)

    th_r2_17 = p95(efc2_17_vs)
    th_r2_17_tgt = p95(tgt17_vs)
    c17_r2 = {
        "EFC": {
            **post_rejection_f1(y_t17, efc2_17_tp, efc2_17_ts, th_r2_17, present_labels17),
            "primary": eval_detection_block(efc2_17_ts, efc2_17_us, th_r2_17, unk_names17),
            "extra": eval_detection_block(efc2_17_ts, efc2_17_es, th_r2_17, ex_names17),
        },
        "EFC (Target Refit)": {
            **post_rejection_f1(y_t17, tgt17_tp, tgt17_ts, th_r2_17_tgt, present_labels17),
            "primary": eval_detection_block(tgt17_ts, tgt17_us, th_r2_17_tgt, unk_names17),
            "extra": eval_detection_block(tgt17_ts, tgt17_es, th_r2_17_tgt, ex_names17),
        },
    }
    print("PART B CICIDS2017 done.", flush=True)

    standalone_payload = {
        "experiment_code": "BC8_EFC",
        "source_bundle": str(EFC_BUNDLE),
        "zero_weight_updates": True,
        "zero_unknown_calibration": True,
        "insdn": {
            "split": insdn_split_actual,
            "regimes": {
                "0_static_zero_shot": i_r0,
                "1_post_encoder_recal_2018pp": i_r1,
                "1b_unsupervised_benign_only_vs_unknown": i_r1b,
                "2_target_pp_and_recal": i_r2,
            },
        },
        "cicids2017": {
            "split": cic17_split_actual,
            "regimes": {
                "0_static_zero_shot": c17_r0,
                "1_post_encoder_recal_2018pp": c17_r1,
                "1b_unsupervised_benign_only_vs_primary_unknown": c17_r1b,
                "2_target_pp_and_recal": c17_r2,
            },
        },
    }
    standalone_path = OUT_DIR / "bc8_efc_metrics.json"
    tmp_s = OUT_DIR / "bc8_efc_metrics.json.tmp"
    tmp_s.write_text(json.dumps(standalone_payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp_s.replace(standalone_path)

    # Backup original bc8_metrics.json once before merging
    backup_path = OUT_DIR / "bc8_metrics_pre_efc_backup.json"
    if not backup_path.exists():
        shutil.copy2(BC8_JSON, backup_path)

    bc8_merged = json.loads(BC8_JSON.read_text(encoding="utf-8"))
    bc8_merged["source_bundles"]["EFC"] = str(EFC_BUNDLE)
    for rk, entries in standalone_payload["insdn"]["regimes"].items():
        bc8_merged["insdn"]["regimes"][rk].update(entries)
    for rk, entries in standalone_payload["cicids2017"]["regimes"].items():
        bc8_merged["cicids2017"]["regimes"][rk].update(entries)

    tmp_m = OUT_DIR / "bc8_metrics.json.tmp"
    tmp_m.write_text(json.dumps(bc8_merged, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp_m.replace(BC8_JSON)

    print(f"BC8 EFC DONE in {time.perf_counter() - t0:.1f}s! Standalone -> {standalone_path}, Merged -> {BC8_JSON}", flush=True)


if __name__ == "__main__":
    main()
