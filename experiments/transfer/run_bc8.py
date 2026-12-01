"""BC8: Cross-Dataset Generalization & Non-Parametric Target Recalibration (Zero Weight Retraining).

Evaluates frozen CSE-CIC-IDS2018 models (GroupSpliceNet, 6 Baselines, RPM-Net) on:
  1) InSDN (343,889 flows, complete 71-dim CICFlowMeter schema incl. Protocol & 30s time-bins)
  2) CICIDS2017 (LW8 exact held-out split: val=399,452 cal -> test=399,464 + unknown=4,161 / extra=164,758)

Zero backpropagation / zero neural weight updates; zero unknown samples seen during calibration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

ROOT = Path("/root/autodl-tmp/PGE-ProtoNet")
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "BC4" / "code"))
sys.path.insert(0, str(ROOT / "LW8" / "code"))
sys.path.insert(0, str(ROOT / "LW4" / "sota" / "RPM-Net_corrected_20261109" / "code" / "src"))
sys.path.insert(0, str(ROOT / "LW4" / "sota" / "CADE_20261120" / "code"))

import config as cfg
import dataset
import eval_2018_on_2017 as e2017
from baselines.detectors import (
    DeepKNNScorer,
    RawMahalanobisDetector,
    SharedMahalanobisScorer,
    build_reference_bank,
    score_energy,
    score_maxlogit,
    score_msp,
)
from baselines.mlp import BaselineMLP
from group_splice import GroupSpliceNet, squared_distance_to_class
from rpmnet import RPMModel
from train_cade_lw4_strict import (
    CADEContrastiveAE,
    CADEMLPClassifier,
    encode_chunks as cade_encode_chunks,
    predict_mlp_chunks as cade_predict_mlp,
    score_cade_detector,
)
from run_bc4_group_splice import parse_insdn_timestamps, register_insdn
from train_group_splice import score_numpy

BC8_DIR = ROOT / "BC8"
OUT_DIR = BC8_DIR / "results"
GSN_BUNDLE = ROOT / "LW4/CICIDS2018_A_group_swap/seed_42/freeze_bundle.pt"
BASE_BUNDLE = ROOT / "LW4/baselines/seed_42/freeze_bundle.pt"
RPM_BUNDLE = ROOT / "LW4/sota/RPM-Net_corrected_20261109/seed_42/freeze_bundle.pt"
CADE_BUNDLE = ROOT / "LW4/sota/CADE_20261120/seed_42_cae250/freeze_bundle.pt"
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


def gpu_knn(scorer: DeepKNNScorer, features: np.ndarray, device: torch.device, chunk: int = 2048) -> np.ndarray:
    data = np.asarray(features, dtype=np.float32)
    data = data / np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-12)
    ref = torch.as_tensor(scorer.reference_features, dtype=torch.float32, device=device)
    ref = ref / torch.clamp(ref.norm(dim=1, keepdim=True), min=1e-12)
    k = min(int(scorer.k), len(ref))
    result = np.empty(len(data), dtype=np.float64)
    for start in range(0, len(data), chunk):
        query = torch.as_tensor(data[start:start + chunk], dtype=torch.float32, device=device)
        kth_dot = torch.topk(query @ ref.T, k=k, dim=1, largest=True, sorted=True).values[:, -1]
        result[start:start + len(query)] = torch.sqrt(torch.clamp(2.0 - 2.0 * kth_dot, min=0.0)).cpu().numpy()
    return result


@torch.inference_mode()
def score_rpm(model: RPMModel, matrix: np.ndarray, device: torch.device):
    preds, scores = [], []
    t = torch.as_tensor(matrix, dtype=torch.float32, device=device)
    for s in range(0, len(t), 16384):
        p, d = model.predict(t[s:s + 16384])
        preds.append(p.cpu().numpy())
        scores.append((-d).cpu().numpy())
    return np.concatenate(preds), np.concatenate(scores)


def eval_cade(
    cade_cae: CADEContrastiveAE,
    cade_mlp: CADEMLPClassifier,
    x_mat: np.ndarray,
    centroids: np.ndarray,
    dis_medians: np.ndarray,
    mad_family: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mlp_pred, _ = cade_predict_mlp(cade_mlp, x_mat, device, batch_size=32768)
    z = cade_encode_chunks(cade_cae, x_mat, device, batch_size=32768)
    cf, _, scores, _ = score_cade_detector(z, centroids, dis_medians, mad_family)
    return mlp_pred, z, cf, scores


def recalibrate_cade_benign_stats(
    z_benign: np.ndarray,
    centroids: np.ndarray,
    dis_medians: np.ndarray,
    mad_family: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    new_med = np.array(dis_medians, dtype=np.float64, copy=True)
    new_mad = np.array(mad_family, dtype=np.float64, copy=True)
    dists = np.linalg.norm(z_benign.astype(np.float64) - centroids[0][None, :].astype(np.float64), axis=1)
    med0 = float(np.median(dists))
    mad0 = max(float(1.4826 * np.median(np.abs(dists - med0))), 1e-12)
    new_med[0] = med0
    new_mad[0] = mad0
    return np.array(centroids, dtype=np.float64, copy=True), new_med, new_mad


def fit_cade_target_stats(
    z_cal: np.ndarray,
    y_cal: np.ndarray,
    base_centroids: np.ndarray,
    base_medians: np.ndarray,
    base_mads: np.ndarray,
    min_support: int = 8,
    update_centroids: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cents = np.array(base_centroids, dtype=np.float64, copy=True)
    meds = np.array(base_medians, dtype=np.float64, copy=True)
    mads = np.array(base_mads, dtype=np.float64, copy=True)
    z64 = z_cal.astype(np.float64)
    for c in range(len(cents)):
        sel = y_cal == c
        if int(sel.sum()) >= min_support:
            zc = z64[sel]
            mu = zc.mean(axis=0) if update_centroids else cents[c]
            dists = np.linalg.norm(zc - mu[None, :], axis=1)
            med = float(np.median(dists))
            mad = max(float(1.4826 * np.median(np.abs(dists - med))), 1e-12)
            cents[c] = mu
            meds[c] = med
            mads[c] = mad
    return cents, meds, mads


def recalibrate_gsn_scales(
    model: GroupSpliceNet,
    x_cal: np.ndarray,
    cal_labels: np.ndarray,
    device: torch.device,
    min_support: int = 8,
) -> dict[int, int]:
    """Update class-group median/IQR only for classes with >= min_support in calibration split."""
    updated = {}
    with torch.no_grad():
        tokens = []
        for s in range(0, len(x_cal), 32768):
            tokens.append(model.encode(torch.as_tensor(x_cal[s:s + 32768], dtype=torch.float32, device=device)))
        tok = torch.cat(tokens, dim=0)
        q = torch.tensor([0.25, 0.50, 0.75], device=device)
        iqr_mat = model.residual_scale.clone()
        for c in range(model.num_classes):
            sel = cal_labels == c
            cnt = int(sel.sum())
            if cnt >= min_support:
                d_c = squared_distance_to_class(
                    tok[sel],
                    model.prototypes,
                    torch.full((cnt,), c, dtype=torch.long, device=device),
                    model.valid_mask,
                )
                summ = torch.quantile(d_c.float(), q, dim=0)
                model.residual_median[c].copy_(summ[1])
                iqr_mat[c] = summ[2] - summ[0]
                updated[c] = cnt
        for g in range(len(model.group_dims)):
            cross = iqr_mat[:, g].median()
            floor = torch.maximum(iqr_mat[:, g], torch.tensor(1e-3, device=device))
            model.residual_scale[:, g].copy_(torch.maximum(floor, 0.1 * cross))
        model.scales_fitted.fill_(True)
    return updated


def ecdf_map(cal_scores: np.ndarray, cal_preds: np.ndarray, eval_scores: np.ndarray, eval_preds: np.ndarray, num_classes: int = 8) -> np.ndarray:
    global_ref = np.sort(cal_scores)
    out = np.empty(len(eval_scores), dtype=np.float64)
    for c in range(num_classes):
        m = eval_preds == c
        if not m.any():
            continue
        ref = np.sort(cal_scores[cal_preds == c])
        if len(ref) < 8:
            ref = global_ref
        out[m] = np.searchsorted(ref, eval_scores[m], side="right") / float(len(ref))
    return out


def post_rejection_f1(y_true: np.ndarray, preds: np.ndarray, ks: np.ndarray, thr: float, present_labels: list[int]) -> dict[str, float]:
    rejected = ks > thr
    post = np.where(rejected, -1, preds)
    return {
        "accuracy_pre": float(accuracy_score(y_true, preds)),
        "macro_f1_present_pre": float(f1_score(y_true, preds, labels=present_labels, average="macro", zero_division=0)),
        "macro_f1_present_post": float(f1_score(y_true, post, labels=present_labels, average="macro", zero_division=0)),
        "macro_f1_all8_pre": float(f1_score(y_true, preds, labels=list(range(8)), average="macro", zero_division=0)),
        "macro_f1_all8_post": float(f1_score(y_true, post, labels=list(range(8)), average="macro", zero_division=0)),
    }


def group_attribution_summary(gsn_out: dict[str, np.ndarray], mask: np.ndarray, thr: float, model: GroupSpliceNet, x_mat: np.ndarray, device: torch.device) -> dict[str, Any]:
    idx = np.flatnonzero(mask & (gsn_out["unknown_score"] > thr))
    if len(idx) == 0:
        return {"n_alerted": 0, "total_in_group": int(mask.sum()), "group_share": None}
    med = model.residual_median.detach().cpu().numpy()
    scl = model.residual_scale.detach().cpu().numpy()
    preds = gsn_out["predictions"][idx]
    gd_list = []
    with torch.no_grad():
        for s in range(0, len(idx), 16384):
            sub_idx = idx[s:s + 16384]
            xb = torch.as_tensor(x_mat[sub_idx], dtype=torch.float32, device=device)
            tok = model.encode(xb)
            pr = torch.as_tensor(preds[s:s + 16384], dtype=torch.long, device=device)
            gd = squared_distance_to_class(tok, model.prototypes, pr, model.valid_mask).cpu().numpy()
            gd_list.append(gd)
    gd = np.concatenate(gd_list, axis=0)
    excess = np.maximum(0.0, (gd - med[preds]) / scl[preds])
    tot = np.maximum(excess.sum(axis=1, keepdims=True), 1e-12)
    shares = (excess / tot).mean(axis=0)
    return {
        "n_alerted": int(len(idx)),
        "total_in_group": int(mask.sum()),
        "group_share": [float(v) for v in shares],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"BC8 running on {device}", flush=True)

    gsn_b = torch.load(GSN_BUNDLE, map_location="cpu", weights_only=False)
    base_b = torch.load(BASE_BUNDLE, map_location="cpu", weights_only=False)
    rpm_b = torch.load(RPM_BUNDLE, map_location="cpu", weights_only=False)
    cade_b = torch.load(CADE_BUNDLE, map_location="cpu", weights_only=False)

    pp_2018 = dataset.FeaturePreprocessor.from_dict(gsn_b["preprocessor"])
    feature_names = tuple(pp_2018.feature_names)
    group_dims = tuple(int(v) for v in gsn_b["group_dims"])
    known_2018 = list(gsn_b["known_classes"])

    def make_gsn() -> GroupSpliceNet:
        m = GroupSpliceNet(group_dims, len(known_2018), embed_dim=int(gsn_b["embed_dim"])).to(device)
        m.load_state_dict(gsn_b["state_dict"])
        m.eval()
        return m

    mlp = BaselineMLP(
        int(base_b["mlp"]["input_dim"]),
        int(base_b["mlp"]["num_classes"]),
        hidden_dims=tuple(base_b["mlp"]["hidden_dims"]),
    ).to(device)
    mlp.load_state_dict(base_b["mlp"]["state_dict"])
    mlp.eval()

    rpm = RPMModel(71, 256, 64, len(known_2018)).to(device)
    rpm.load_state_dict(rpm_b["state_dict"])
    rpm.eval()

    cade_mlp = CADEMLPClassifier(input_dim=71, hidden_dims=(30,), num_classes=len(known_2018), dropout=0.2).to(device)
    cade_mlp.load_state_dict(cade_b["mlp_state_dict"])
    cade_mlp.eval()
    cade_cae = CADEContrastiveAE(tuple(int(v) for v in cade_b["cae_dims"])).to(device)
    cade_cae.load_state_dict(cade_b["cae_state_dict"])
    cade_cae.eval()
    cade_cents0 = np.asarray(cade_b["centroids"], dtype=np.float64)
    cade_meds0 = np.asarray(cade_b["dis_medians"], dtype=np.float64)
    cade_mads0 = np.asarray(cade_b["mad_family"], dtype=np.float64)
    cade_thr0 = float(cade_b["threshold"])

    raw_det_2018 = RawMahalanobisDetector.from_dict(base_b["raw_mahalanobis"])
    maha_2018 = SharedMahalanobisScorer(RawMahalanobisDetector.from_dict(base_b["embedding_mahalanobis"]))
    knn_2018 = DeepKNNScorer.from_dict(base_b["deep_knn"])

    # =========================================================================
    # PART A: InSDN (complete 71-dim CICFlowMeter + 30s time-bins)
    # =========================================================================
    print("\n=== PART A: InSDN ===", flush=True)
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

    raw_insdn = df_insdn[list(feature_names)].to_numpy(dtype=np.float32)
    x_ic_2018, _ = pp_2018.transform(raw_insdn[cal_idx], "insdn_cal_2018pp")
    x_it_2018, _ = pp_2018.transform(raw_insdn[test_idx], "insdn_test_2018pp")
    x_iu_2018, _ = pp_2018.transform(raw_insdn[unk_idx], "insdn_unk_2018pp")

    cal_lbls_i = df_insdn.loc[cal_idx, "_label"].to_numpy()
    test_lbls_i = df_insdn.loc[test_idx, "_label"].to_numpy()
    unk_lbls_i = df_insdn.loc[unk_idx, "_label"].to_numpy()
    cal_benign_mask_i = cal_lbls_i == "Normal"
    test_benign_mask_i = test_lbls_i == "Normal"

    def coarse_acc_insdn(preds: np.ndarray, lbls: np.ndarray) -> float:
        ok = np.zeros(len(preds), dtype=bool)
        ok |= (lbls == "Normal") & (preds == 0)
        ok |= (lbls == "DoS") & np.isin(preds, [3, 4, 5])
        ok |= (lbls == "DDoS") & np.isin(preds, [1, 2])
        ok |= (lbls == "BFA") & np.isin(preds, [6, 7])
        return float(ok.mean())

    insdn_res: dict[str, Any] = {
        "split": {
            "cal_known": int(len(cal_idx)),
            "cal_benign": int(cal_benign_mask_i.sum()),
            "test_known": int(len(test_idx)),
            "test_benign": int(test_benign_mask_i.sum()),
            "unknown_test": int(len(unk_idx)),
            "per_known_cal": {c: int((cal_lbls_i == c).sum()) for c in insdn_known_classes},
            "per_known_test": {c: int((test_lbls_i == c).sum()) for c in insdn_known_classes},
            "per_unknown_test": {c: int((unk_lbls_i == c).sum()) for c in insdn_unk_classes},
        },
        "regimes": {},
    }

    gsn0 = make_gsn()
    gt0 = score_numpy(gsn0, x_it_2018, device, 32768)
    gu0 = score_numpy(gsn0, x_iu_2018, device, 32768)
    gc0 = score_numpy(gsn0, x_ic_2018, device, 32768)

    raw_ck, _ = gpu_mahalanobis(raw_det_2018, x_ic_2018, device)
    raw_tk, raw_tp = gpu_mahalanobis(raw_det_2018, x_it_2018, device)
    raw_uk, _ = gpu_mahalanobis(raw_det_2018, x_iu_2018, device)

    c_log, c_pen = mlp.predict_logits_and_penultimate(x_ic_2018, device, 8192)
    t_log, t_pen = mlp.predict_logits_and_penultimate(x_it_2018, device, 8192)
    u_log, u_pen = mlp.predict_logits_and_penultimate(x_iu_2018, device, 8192)
    mlp_tp = t_log.argmax(axis=1)

    _, rpm_cs = score_rpm(rpm, x_ic_2018, device)
    rpm_tp, rpm_ts = score_rpm(rpm, x_it_2018, device)
    _, rpm_us = score_rpm(rpm, x_iu_2018, device)

    _, cade_zc, cade_cf_c, cade_cs = eval_cade(cade_cae, cade_mlp, x_ic_2018, cade_cents0, cade_meds0, cade_mads0, device)
    cade_tp, cade_zt, _, cade_ts = eval_cade(cade_cae, cade_mlp, x_it_2018, cade_cents0, cade_meds0, cade_mads0, device)
    _, cade_zu, _, cade_us = eval_cade(cade_cae, cade_mlp, x_iu_2018, cade_cents0, cade_meds0, cade_mads0, device)

    maha_c = gpu_mahalanobis(maha_2018.detector, c_pen, device)[0]
    maha_t = gpu_mahalanobis(maha_2018.detector, t_pen, device)[0]
    maha_u = gpu_mahalanobis(maha_2018.detector, u_pen, device)[0]
    knn_c = gpu_knn(knn_2018, c_pen, device)
    knn_t = gpu_knn(knn_2018, t_pen, device)
    knn_u = gpu_knn(knn_2018, u_pen, device)

    insdn_scores_2018pp = {
        "Raw Mahalanobis": (raw_ck, raw_tk, raw_uk, coarse_acc_insdn(raw_tp, test_lbls_i)),
        "CE-MLP + MSP": (score_msp(c_log), score_msp(t_log), score_msp(u_log), coarse_acc_insdn(mlp_tp, test_lbls_i)),
        "CE-MLP + MaxLogit": (score_maxlogit(c_log), score_maxlogit(t_log), score_maxlogit(u_log), coarse_acc_insdn(mlp_tp, test_lbls_i)),
        "CE-MLP + Energy": (score_energy(c_log), score_energy(t_log), score_energy(u_log), coarse_acc_insdn(mlp_tp, test_lbls_i)),
        "CE-MLP + Mahalanobis": (maha_c, maha_t, maha_u, coarse_acc_insdn(mlp_tp, test_lbls_i)),
        "CE-MLP + Deep kNN": (knn_c, knn_t, knn_u, coarse_acc_insdn(mlp_tp, test_lbls_i)),
        "RPM-Net": (rpm_cs, rpm_ts, rpm_us, coarse_acc_insdn(rpm_tp, test_lbls_i)),
        "CADE": (cade_cs, cade_ts, cade_us, coarse_acc_insdn(cade_tp, test_lbls_i)),
    }

    r0 = {
        "GroupSpliceNet": {
            "coarse_known_acc": coarse_acc_insdn(gt0["predictions"], test_lbls_i),
            **eval_detection_block(gt0["unknown_score"], gu0["unknown_score"], float(gsn_b["thresholds"]["unknown_threshold"]), unk_lbls_i),
            "benign_only_eval": eval_detection_block(gt0["unknown_score"][test_benign_mask_i], gu0["unknown_score"], float(gsn_b["thresholds"]["unknown_threshold"]), unk_lbls_i),
        }
    }
    for name, (_, ts, us, acc_v) in insdn_scores_2018pp.items():
        if name == "RPM-Net":
            thr0 = float(rpm_b["threshold"])
        elif name == "CADE":
            thr0 = cade_thr0
        else:
            thr0 = float(base_b["calibration"][name]["threshold"])
        r0[name] = {
            "coarse_known_acc": acc_v,
            **eval_detection_block(ts, us, thr0, unk_lbls_i),
            "benign_only_eval": eval_detection_block(ts[test_benign_mask_i], us, thr0, unk_lbls_i),
        }
    insdn_res["regimes"]["0_static_zero_shot"] = r0

    gsn1 = make_gsn()
    cal_pred_y = gc0["predictions"].copy()
    cal_pred_y[cal_benign_mask_i] = 0
    upd1 = recalibrate_gsn_scales(gsn1, x_ic_2018, cal_pred_y, device)
    gc1 = score_numpy(gsn1, x_ic_2018, device, 32768)
    thr1 = p95(gc1["unknown_score"])
    gt1 = score_numpy(gsn1, x_it_2018, device, 32768)
    gu1 = score_numpy(gsn1, x_iu_2018, device, 32768)
    r1 = {
        "GroupSpliceNet (A Recal)": {
            "updated_classes": upd1,
            "coarse_known_acc": coarse_acc_insdn(gt1["predictions"], test_lbls_i),
            **eval_detection_block(gt1["unknown_score"], gu1["unknown_score"], thr1, unk_lbls_i),
        }
    }
    for name, (cs, ts, us, acc_v) in insdn_scores_2018pp.items():
        r1[name] = {"coarse_known_acc": acc_v, **eval_detection_block(ts, us, p95(cs), unk_lbls_i)}
    cade_cal_y1 = cade_cf_c.copy()
    cade_cal_y1[cal_benign_mask_i] = 0
    c_c1, c_m1, c_mad1 = fit_cade_target_stats(cade_zc, cade_cal_y1, cade_cents0, cade_meds0, cade_mads0, min_support=8, update_centroids=False)
    _, _, c_cs1, _ = score_cade_detector(cade_zc, c_c1, c_m1, c_mad1)
    _, _, c_ts1, _ = score_cade_detector(cade_zt, c_c1, c_m1, c_mad1)
    _, _, c_us1, _ = score_cade_detector(cade_zu, c_c1, c_m1, c_mad1)
    r1["CADE (Self-Routed MAD)"] = {
        "coarse_known_acc": coarse_acc_insdn(cade_tp, test_lbls_i),
        **eval_detection_block(c_ts1, c_us1, p95(c_cs1), unk_lbls_i),
    }
    insdn_res["regimes"]["1_post_encoder_recal_2018pp"] = r1

    gsn_b1 = make_gsn()
    cal_b_only_y = np.zeros(int(cal_benign_mask_i.sum()), dtype=np.int64)
    recalibrate_gsn_scales(gsn_b1, x_ic_2018[cal_benign_mask_i], cal_b_only_y, device)
    gcb1 = score_numpy(gsn_b1, x_ic_2018[cal_benign_mask_i], device, 32768)
    thr_b1 = p95(gcb1["unknown_score"])
    gtb1_all = score_numpy(gsn_b1, x_it_2018, device, 32768)
    gub1 = score_numpy(gsn_b1, x_iu_2018, device, 32768)
    r1b = {
        "GroupSpliceNet (Benign-Only)": {
            **eval_detection_block(gtb1_all["unknown_score"][test_benign_mask_i], gub1["unknown_score"], thr_b1, unk_lbls_i),
            "all_known_eval": eval_detection_block(gtb1_all["unknown_score"], gub1["unknown_score"], thr_b1, unk_lbls_i),
            "attribution": {
                uc: group_attribution_summary(gub1, unk_lbls_i == uc, thr_b1, gsn_b1, x_iu_2018, device)
                for uc in insdn_unk_classes
            },
        }
    }
    for name, (cs, ts, us, _) in insdn_scores_2018pp.items():
        th_b = p95(cs[cal_benign_mask_i])
        r1b[name] = {
            **eval_detection_block(ts[test_benign_mask_i], us, th_b, unk_lbls_i),
            "all_known_eval": eval_detection_block(ts, us, th_b, unk_lbls_i),
        }
    cc_b, cm_b, cmad_b = recalibrate_cade_benign_stats(cade_zc[cal_benign_mask_i], cade_cents0, cade_meds0, cade_mads0)
    _, _, cade_cb_s, _ = score_cade_detector(cade_zc[cal_benign_mask_i], cc_b, cm_b, cmad_b)
    _, _, cade_tb_s, _ = score_cade_detector(cade_zt, cc_b, cm_b, cmad_b)
    _, _, cade_ub_s, _ = score_cade_detector(cade_zu, cc_b, cm_b, cmad_b)
    cade_th_b = p95(cade_cb_s)
    r1b["CADE (Benign MAD Recal)"] = {
        **eval_detection_block(cade_tb_s[test_benign_mask_i], cade_ub_s, cade_th_b, unk_lbls_i),
        "all_known_eval": eval_detection_block(cade_tb_s, cade_ub_s, cade_th_b, unk_lbls_i),
    }
    insdn_res["regimes"]["1b_unsupervised_benign_only_vs_unknown"] = r1b

    dummy_cfg = cfg.ExperimentConfig(dataset="INSDN", use_log1p=True, log1p_mode="auto")
    pp_insdn, _ = dataset.FeaturePreprocessor.fit(raw_insdn[cal_idx], feature_names, dummy_cfg)
    x_ic_tgt, _ = pp_insdn.transform(raw_insdn[cal_idx], "insdn_cal_tgtpp")
    x_it_tgt, _ = pp_insdn.transform(raw_insdn[test_idx], "insdn_test_tgtpp")
    x_iu_tgt, _ = pp_insdn.transform(raw_insdn[unk_idx], "insdn_unk_tgtpp")

    gsn2 = make_gsn()
    gc2_init = score_numpy(gsn2, x_ic_tgt, device, 32768)
    cal_pred_y2 = gc2_init["predictions"].copy()
    cal_pred_y2[cal_benign_mask_i] = 0
    upd2 = recalibrate_gsn_scales(gsn2, x_ic_tgt, cal_pred_y2, device)
    gc2 = score_numpy(gsn2, x_ic_tgt, device, 32768)
    thr2 = p95(gc2["unknown_score"])
    gt2 = score_numpy(gsn2, x_it_tgt, device, 32768)
    gu2 = score_numpy(gsn2, x_iu_tgt, device, 32768)

    tb2 = ecdf_map(gc2["unknown_score"], gc2["predictions"], gt2["unknown_score"], gt2["predictions"])
    ub2 = ecdf_map(gc2["unknown_score"], gc2["predictions"], gu2["unknown_score"], gu2["predictions"])
    tc2 = ecdf_map(gc2["sum_prototype_distance"], gc2["predictions"], gt2["sum_prototype_distance"], gt2["predictions"])
    uc2 = ecdf_map(gc2["sum_prototype_distance"], gc2["predictions"], gu2["sum_prototype_distance"], gu2["predictions"])

    c2_log, c2_pen = mlp.predict_logits_and_penultimate(x_ic_tgt, device, 8192)
    t2_log, t2_pen = mlp.predict_logits_and_penultimate(x_it_tgt, device, 8192)
    u2_log, u2_pen = mlp.predict_logits_and_penultimate(x_iu_tgt, device, 8192)
    mlp2_tp = t2_log.argmax(axis=1)
    _, rpm2_c = score_rpm(rpm, x_ic_tgt, device)
    rpm2_tp, rpm2_t = score_rpm(rpm, x_it_tgt, device)
    _, rpm2_u = score_rpm(rpm, x_iu_tgt, device)

    _, cade2_zc, cade2_cf_c, cade2_cs = eval_cade(cade_cae, cade_mlp, x_ic_tgt, cade_cents0, cade_meds0, cade_mads0, device)
    cade2_tp, cade2_zt, _, cade2_ts = eval_cade(cade_cae, cade_mlp, x_it_tgt, cade_cents0, cade_meds0, cade_mads0, device)
    _, cade2_zu, _, cade2_us = eval_cade(cade_cae, cade_mlp, x_iu_tgt, cade_cents0, cade_meds0, cade_mads0, device)

    coarse_y_map = {"Normal": 0, "DoS": 1, "DDoS": 2, "BFA": 3}
    y_ic_coarse = np.array([coarse_y_map[s] for s in cal_lbls_i], dtype=np.int64)
    raw_tgt_det = RawMahalanobisDetector.fit(x_ic_tgt, y_ic_coarse)
    raw2_c, _ = gpu_mahalanobis(raw_tgt_det, x_ic_tgt, device)
    raw2_t, _ = gpu_mahalanobis(raw_tgt_det, x_it_tgt, device)
    raw2_u, _ = gpu_mahalanobis(raw_tgt_det, x_iu_tgt, device)

    maha_tgt = SharedMahalanobisScorer.fit(c2_pen, y_ic_coarse)
    maha2_c = gpu_mahalanobis(maha_tgt.detector, c2_pen, device)[0]
    maha2_t = gpu_mahalanobis(maha_tgt.detector, t2_pen, device)[0]
    maha2_u = gpu_mahalanobis(maha_tgt.detector, u2_pen, device)[0]

    bank_tgt = build_reference_bank(c2_pen, y_ic_coarse, np.arange(len(y_ic_coarse)), max_per_class=15000, seed=SEED)
    knn_tgt = DeepKNNScorer.from_bank({"features": bank_tgt["features"]}, k=20)
    knn2_c = gpu_knn(knn_tgt, c2_pen, device)
    knn2_t = gpu_knn(knn_tgt, t2_pen, device)
    knn2_u = gpu_knn(knn_tgt, u2_pen, device)

    cade_tgt_c, cade_tgt_m, cade_tgt_mad = fit_cade_target_stats(cade2_zc, y_ic_coarse, np.zeros((4, 8), dtype=np.float64), np.zeros(4), np.ones(4), min_support=8, update_centroids=True)
    _, _, cade_tgt_cs, _ = score_cade_detector(cade2_zc, cade_tgt_c, cade_tgt_m, cade_tgt_mad)
    _, _, cade_tgt_ts, _ = score_cade_detector(cade2_zt, cade_tgt_c, cade_tgt_m, cade_tgt_mad)
    _, _, cade_tgt_us, _ = score_cade_detector(cade2_zu, cade_tgt_c, cade_tgt_m, cade_tgt_mad)

    cade2_sr_y = cade2_cf_c.copy()
    cade2_sr_y[cal_benign_mask_i] = 0
    c2_sr_c, c2_sr_m, c2_sr_mad = fit_cade_target_stats(cade2_zc, cade2_sr_y, cade_cents0, cade_meds0, cade_mads0, min_support=8, update_centroids=False)
    _, _, c2_sr_cs, _ = score_cade_detector(cade2_zc, c2_sr_c, c2_sr_m, c2_sr_mad)
    _, _, c2_sr_ts, _ = score_cade_detector(cade2_zt, c2_sr_c, c2_sr_m, c2_sr_mad)
    _, _, c2_sr_us, _ = score_cade_detector(cade2_zu, c2_sr_c, c2_sr_m, c2_sr_mad)

    r2 = {
        "GroupSpliceNet (A Recal)": {
            "updated_classes": upd2,
            "coarse_known_acc": coarse_acc_insdn(gt2["predictions"], test_lbls_i),
            **eval_detection_block(gt2["unknown_score"], gu2["unknown_score"], thr2, unk_lbls_i),
            "attribution": {
                uc: group_attribution_summary(gu2, unk_lbls_i == uc, thr2, gsn2, x_iu_tgt, device)
                for uc in insdn_unk_classes
            },
        },
        "GroupSpliceNet (B ECDF)": {
            "coarse_known_acc": coarse_acc_insdn(gt2["predictions"], test_lbls_i),
            **eval_detection_block(tb2, ub2, 0.95, unk_lbls_i),
        },
        "GroupSpliceNet (C Raw+ECDF)": {
            "coarse_known_acc": coarse_acc_insdn(gt2["predictions"], test_lbls_i),
            **eval_detection_block(tc2, uc2, 0.95, unk_lbls_i),
        },
        "Raw Mahalanobis (Target)": eval_detection_block(raw2_t, raw2_u, p95(raw2_c), unk_lbls_i),
        "CE-MLP + MSP": {"coarse_known_acc": coarse_acc_insdn(mlp2_tp, test_lbls_i), **eval_detection_block(score_msp(t2_log), score_msp(u2_log), p95(score_msp(c2_log)), unk_lbls_i)},
        "CE-MLP + MaxLogit": {"coarse_known_acc": coarse_acc_insdn(mlp2_tp, test_lbls_i), **eval_detection_block(score_maxlogit(t2_log), score_maxlogit(u2_log), p95(score_maxlogit(c2_log)), unk_lbls_i)},
        "CE-MLP + Energy": {"coarse_known_acc": coarse_acc_insdn(mlp2_tp, test_lbls_i), **eval_detection_block(score_energy(t2_log), score_energy(u2_log), p95(score_energy(c2_log)), unk_lbls_i)},
        "CE-MLP + Mahalanobis (Target)": {"coarse_known_acc": coarse_acc_insdn(mlp2_tp, test_lbls_i), **eval_detection_block(maha2_t, maha2_u, p95(maha2_c), unk_lbls_i)},
        "CE-MLP + Deep kNN (Target Bank)": {"coarse_known_acc": coarse_acc_insdn(mlp2_tp, test_lbls_i), **eval_detection_block(knn2_t, knn2_u, p95(knn2_c), unk_lbls_i)},
        "RPM-Net": {"coarse_known_acc": coarse_acc_insdn(rpm2_tp, test_lbls_i), **eval_detection_block(rpm2_t, rpm2_u, p95(rpm2_c), unk_lbls_i)},
        "CADE": {"coarse_known_acc": coarse_acc_insdn(cade2_tp, test_lbls_i), **eval_detection_block(cade2_ts, cade2_us, p95(cade2_cs), unk_lbls_i)},
        "CADE (Self-Routed MAD)": {"coarse_known_acc": coarse_acc_insdn(cade2_tp, test_lbls_i), **eval_detection_block(c2_sr_ts, c2_sr_us, p95(c2_sr_cs), unk_lbls_i)},
        "CADE (Target Centroid+MAD)": {"coarse_known_acc": coarse_acc_insdn(cade2_tp, test_lbls_i), **eval_detection_block(cade_tgt_ts, cade_tgt_us, p95(cade_tgt_cs), unk_lbls_i)},
    }
    insdn_res["regimes"]["2_target_pp_and_recal"] = r2
    print("PART A InSDN done.", flush=True)

    # =========================================================================
    # PART B: CICIDS2017 (LW8 exact held-out split)
    # =========================================================================
    print("\n=== PART B: CICIDS2017 (LW8 exact split) ===", flush=True)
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

    raw_v17 = frame17.iloc[val_pos17][list(feature_names)].to_numpy(dtype=np.float32)
    raw_t17 = frame17.iloc[test_pos17][list(feature_names)].to_numpy(dtype=np.float32)
    raw_u17 = frame17.iloc[unk_pos17][list(feature_names)].to_numpy(dtype=np.float32)
    raw_e17 = frame17.iloc[ex_pos17][list(feature_names)].to_numpy(dtype=np.float32)

    y_v17, _, _ = e2017.map_labels(labels17[val_pos17], known_2018)
    y_t17, _, _ = e2017.map_labels(labels17[test_pos17], known_2018)
    present_labels17 = sorted(set(y_t17.tolist()))
    uniq_v = sorted(set(y_v17.tolist()))
    remap = {c: i for i, c in enumerate(uniq_v)}
    y_v17_compact = np.array([remap[int(c)] for c in y_v17], dtype=np.int64)
    unk_names17 = labels17[unk_pos17]
    ex_names17 = labels17[ex_pos17]

    x_v17, _ = pp_2018.transform(raw_v17, "v17")
    x_t17, _ = pp_2018.transform(raw_t17, "t17")
    x_u17, _ = pp_2018.transform(raw_u17, "u17")
    x_e17, _ = pp_2018.transform(raw_e17, "e17")

    gsn17_0 = make_gsn()
    gt17_0 = score_numpy(gsn17_0, x_t17, device, 32768)
    gu17_0 = score_numpy(gsn17_0, x_u17, device, 32768)
    ge17_0 = score_numpy(gsn17_0, x_e17, device, 32768)

    raw_v17_s, _ = gpu_mahalanobis(raw_det_2018, x_v17, device)
    raw_t17_s, raw_t17_p = gpu_mahalanobis(raw_det_2018, x_t17, device)
    raw_u17_s, _ = gpu_mahalanobis(raw_det_2018, x_u17, device)
    raw_e17_s, _ = gpu_mahalanobis(raw_det_2018, x_e17, device)

    v17_log, v17_pen = mlp.predict_logits_and_penultimate(x_v17, device, 8192)
    t17_log, t17_pen = mlp.predict_logits_and_penultimate(x_t17, device, 8192)
    u17_log, u17_pen = mlp.predict_logits_and_penultimate(x_u17, device, 8192)
    e17_log, e17_pen = mlp.predict_logits_and_penultimate(x_e17, device, 8192)
    mlp_t17_p = t17_log.argmax(axis=1)

    _, rpm_v17_s = score_rpm(rpm, x_v17, device)
    rpm_t17_p, rpm_t17_s = score_rpm(rpm, x_t17, device)
    _, rpm_u17_s = score_rpm(rpm, x_u17, device)
    _, rpm_e17_s = score_rpm(rpm, x_e17, device)

    _, cade17_zv, _, cade17_vs = eval_cade(cade_cae, cade_mlp, x_v17, cade_cents0, cade_meds0, cade_mads0, device)
    cade17_tp, cade17_zt, _, cade17_ts = eval_cade(cade_cae, cade_mlp, x_t17, cade_cents0, cade_meds0, cade_mads0, device)
    _, cade17_zu, _, cade17_us = eval_cade(cade_cae, cade_mlp, x_u17, cade_cents0, cade_meds0, cade_mads0, device)
    _, cade17_ze, _, cade17_es = eval_cade(cade_cae, cade_mlp, x_e17, cade_cents0, cade_meds0, cade_mads0, device)

    maha17_2018_v = gpu_mahalanobis(maha_2018.detector, v17_pen, device)[0]
    maha17_2018_t = gpu_mahalanobis(maha_2018.detector, t17_pen, device)[0]
    maha17_2018_u = gpu_mahalanobis(maha_2018.detector, u17_pen, device)[0]
    maha17_2018_e = gpu_mahalanobis(maha_2018.detector, e17_pen, device)[0]

    knn17_2018_v = gpu_knn(knn_2018, v17_pen, device)
    knn17_2018_t = gpu_knn(knn_2018, t17_pen, device)
    knn17_2018_u = gpu_knn(knn_2018, u17_pen, device)
    knn17_2018_e = gpu_knn(knn_2018, e17_pen, device)

    maha17_tgt = SharedMahalanobisScorer.fit(v17_pen, y_v17_compact)
    maha17_tgt_v = gpu_mahalanobis(maha17_tgt.detector, v17_pen, device)[0]
    maha17_tgt_t = gpu_mahalanobis(maha17_tgt.detector, t17_pen, device)[0]
    maha17_tgt_u = gpu_mahalanobis(maha17_tgt.detector, u17_pen, device)[0]
    maha17_tgt_e = gpu_mahalanobis(maha17_tgt.detector, e17_pen, device)[0]

    bank17_tgt = build_reference_bank(v17_pen, y_v17_compact, np.arange(len(y_v17_compact)), max_per_class=15000, seed=SEED)
    knn17_tgt = DeepKNNScorer.from_bank({"features": bank17_tgt["features"]}, k=20)
    knn17_tgt_v = gpu_knn(knn17_tgt, v17_pen, device)
    knn17_tgt_t = gpu_knn(knn17_tgt, t17_pen, device)
    knn17_tgt_u = gpu_knn(knn17_tgt, u17_pen, device)
    knn17_tgt_e = gpu_knn(knn17_tgt, e17_pen, device)

    c17_mad_c, c17_mad_m, c17_mad_mad = fit_cade_target_stats(cade17_zv, y_v17, cade_cents0, cade_meds0, cade_mads0, min_support=8, update_centroids=False)
    _, _, c17_mad_vs, _ = score_cade_detector(cade17_zv, c17_mad_c, c17_mad_m, c17_mad_mad)
    _, _, c17_mad_ts, _ = score_cade_detector(cade17_zt, c17_mad_c, c17_mad_m, c17_mad_mad)
    _, _, c17_mad_us, _ = score_cade_detector(cade17_zu, c17_mad_c, c17_mad_m, c17_mad_mad)
    _, _, c17_mad_es, _ = score_cade_detector(cade17_ze, c17_mad_c, c17_mad_m, c17_mad_mad)

    c17_cm_c, c17_cm_m, c17_cm_mad = fit_cade_target_stats(cade17_zv, y_v17, cade_cents0, cade_meds0, cade_mads0, min_support=8, update_centroids=True)
    _, _, c17_cm_vs, _ = score_cade_detector(cade17_zv, c17_cm_c, c17_cm_m, c17_cm_mad)
    _, _, c17_cm_ts, _ = score_cade_detector(cade17_zt, c17_cm_c, c17_cm_m, c17_cm_mad)
    _, _, c17_cm_us, _ = score_cade_detector(cade17_zu, c17_cm_c, c17_cm_m, c17_cm_mad)
    _, _, c17_cm_es, _ = score_cade_detector(cade17_ze, c17_cm_c, c17_cm_m, c17_cm_mad)

    base17_2018pp = {
        "Raw Mahalanobis": (raw_v17_s, raw_t17_s, raw_u17_s, raw_e17_s, raw_t17_p),
        "CE-MLP + MSP": (score_msp(v17_log), score_msp(t17_log), score_msp(u17_log), score_msp(e17_log), mlp_t17_p),
        "CE-MLP + MaxLogit": (score_maxlogit(v17_log), score_maxlogit(t17_log), score_maxlogit(u17_log), score_maxlogit(e17_log), mlp_t17_p),
        "CE-MLP + Energy": (score_energy(v17_log), score_energy(t17_log), score_energy(u17_log), score_energy(e17_log), mlp_t17_p),
        "CE-MLP + Mahalanobis (2018)": (maha17_2018_v, maha17_2018_t, maha17_2018_u, maha17_2018_e, mlp_t17_p),
        "CE-MLP + Deep kNN (2018)": (knn17_2018_v, knn17_2018_t, knn17_2018_u, knn17_2018_e, mlp_t17_p),
        "RPM-Net": (rpm_v17_s, rpm_t17_s, rpm_u17_s, rpm_e17_s, rpm_t17_p),
        "CADE": (cade17_vs, cade17_ts, cade17_us, cade17_es, cade17_tp),
    }

    cic17_res: dict[str, Any] = {
        "split": {
            "val_known": int(len(val_pos17)),
            "test_known": int(len(test_pos17)),
            "primary_unknown": int(len(unk_pos17)),
            "extra_unknown": int(len(ex_pos17)),
        },
        "regimes": {},
    }

    test_b_mask17 = y_t17 == 0
    c17_r0 = {
        "GroupSpliceNet": {
            **post_rejection_f1(y_t17, gt17_0["predictions"], gt17_0["unknown_score"], float(gsn_b["thresholds"]["unknown_threshold"]), present_labels17),
            "primary": eval_detection_block(gt17_0["unknown_score"], gu17_0["unknown_score"], float(gsn_b["thresholds"]["unknown_threshold"]), unk_names17),
            "primary_benign_only_eval": eval_detection_block(gt17_0["unknown_score"][test_b_mask17], gu17_0["unknown_score"], float(gsn_b["thresholds"]["unknown_threshold"]), unk_names17),
            "extra": eval_detection_block(gt17_0["unknown_score"], ge17_0["unknown_score"], float(gsn_b["thresholds"]["unknown_threshold"]), ex_names17),
        }
    }
    for name, (_, ts, us, es, pr) in base17_2018pp.items():
        if name == "RPM-Net":
            thr0 = float(rpm_b["threshold"])
        elif name == "CADE":
            thr0 = cade_thr0
        else:
            bkey = name.replace(" (2018)", "")
            thr0 = float(base_b["calibration"][bkey]["threshold"])
        c17_r0[name] = {
            **post_rejection_f1(y_t17, pr, ts, thr0, present_labels17),
            "primary": eval_detection_block(ts, us, thr0, unk_names17),
            "primary_benign_only_eval": eval_detection_block(ts[test_b_mask17], us, thr0, unk_names17),
            "extra": eval_detection_block(ts, es, thr0, ex_names17),
        }
    cic17_res["regimes"]["0_static_zero_shot"] = c17_r0

    gsn17_1 = make_gsn()
    upd17_1 = recalibrate_gsn_scales(gsn17_1, x_v17, y_v17, device)
    gv17_1 = score_numpy(gsn17_1, x_v17, device, 32768)
    thr17_1 = p95(gv17_1["unknown_score"])
    gt17_1 = score_numpy(gsn17_1, x_t17, device, 32768)
    gu17_1 = score_numpy(gsn17_1, x_u17, device, 32768)
    ge17_1 = score_numpy(gsn17_1, x_e17, device, 32768)

    tb17 = ecdf_map(gv17_1["unknown_score"], gv17_1["predictions"], gt17_1["unknown_score"], gt17_1["predictions"])
    ub17 = ecdf_map(gv17_1["unknown_score"], gv17_1["predictions"], gu17_1["unknown_score"], gu17_1["predictions"])
    eb17 = ecdf_map(gv17_1["unknown_score"], gv17_1["predictions"], ge17_1["unknown_score"], ge17_1["predictions"])

    tc17 = ecdf_map(gv17_1["sum_prototype_distance"], gv17_1["predictions"], gt17_1["sum_prototype_distance"], gt17_1["predictions"])
    uc17 = ecdf_map(gv17_1["sum_prototype_distance"], gv17_1["predictions"], gu17_1["sum_prototype_distance"], gu17_1["predictions"])
    ec17 = ecdf_map(gv17_1["sum_prototype_distance"], gv17_1["predictions"], ge17_1["sum_prototype_distance"], ge17_1["predictions"])

    c17_r1 = {
        "GroupSpliceNet (A Recal)": {
            "updated_classes": upd17_1,
            **post_rejection_f1(y_t17, gt17_1["predictions"], gt17_1["unknown_score"], thr17_1, present_labels17),
            "primary": eval_detection_block(gt17_1["unknown_score"], gu17_1["unknown_score"], thr17_1, unk_names17),
            "extra": eval_detection_block(gt17_1["unknown_score"], ge17_1["unknown_score"], thr17_1, ex_names17),
        },
        "GroupSpliceNet (B ECDF)": {
            **post_rejection_f1(y_t17, gt17_1["predictions"], tb17, 0.95, present_labels17),
            "primary": eval_detection_block(tb17, ub17, 0.95, unk_names17),
            "extra": eval_detection_block(tb17, eb17, 0.95, ex_names17),
        },
        "GroupSpliceNet (C Raw+ECDF)": {
            **post_rejection_f1(y_t17, gt17_1["predictions"], tc17, 0.95, present_labels17),
            "primary": eval_detection_block(tc17, uc17, 0.95, unk_names17),
            "extra": eval_detection_block(tc17, ec17, 0.95, ex_names17),
        },
    }
    for name, (vs, ts, us, es, pr) in {
        **base17_2018pp,
        "CE-MLP + Mahalanobis (2017 Bank)": (maha17_tgt_v, maha17_tgt_t, maha17_tgt_u, maha17_tgt_e, mlp_t17_p),
        "CE-MLP + Deep kNN (2017 Bank)": (knn17_tgt_v, knn17_tgt_t, knn17_tgt_u, knn17_tgt_e, mlp_t17_p),
        "CADE (2017 MAD Recal)": (c17_mad_vs, c17_mad_ts, c17_mad_us, c17_mad_es, cade17_tp),
        "CADE (2017 Centroid+MAD)": (c17_cm_vs, c17_cm_ts, c17_cm_us, c17_cm_es, cade17_tp),
    }.items():
        th = p95(vs)
        c17_r1[name] = {
            **post_rejection_f1(y_t17, pr, ts, th, present_labels17),
            "primary": eval_detection_block(ts, us, th, unk_names17),
            "extra": eval_detection_block(ts, es, th, ex_names17),
        }
    cic17_res["regimes"]["1_post_encoder_recal_2018pp"] = c17_r1

    val_b_mask17 = y_v17 == 0
    gsn17_b = make_gsn()
    recalibrate_gsn_scales(gsn17_b, x_v17[val_b_mask17], np.zeros(int(val_b_mask17.sum()), dtype=np.int64), device)
    gvb17 = score_numpy(gsn17_b, x_v17[val_b_mask17], device, 32768)
    thr_b17 = p95(gvb17["unknown_score"])
    gtb17_all = score_numpy(gsn17_b, x_t17, device, 32768)
    gub17 = score_numpy(gsn17_b, x_u17, device, 32768)
    c17_r1b = {
        "GroupSpliceNet (Benign-Only)": {
            **eval_detection_block(gtb17_all["unknown_score"][test_b_mask17], gub17["unknown_score"], thr_b17, unk_names17),
            "all_known_eval": eval_detection_block(gtb17_all["unknown_score"], gub17["unknown_score"], thr_b17, unk_names17),
        }
    }
    for name, (vs, ts, us, _, _) in base17_2018pp.items():
        th_b17 = p95(vs[val_b_mask17])
        c17_r1b[name] = {
            **eval_detection_block(ts[test_b_mask17], us, th_b17, unk_names17),
            "all_known_eval": eval_detection_block(ts, us, th_b17, unk_names17),
        }
    c17_b_c, c17_b_m, c17_b_mad = recalibrate_cade_benign_stats(cade17_zv[val_b_mask17], cade_cents0, cade_meds0, cade_mads0)
    _, _, c17_b_vs, _ = score_cade_detector(cade17_zv[val_b_mask17], c17_b_c, c17_b_m, c17_b_mad)
    _, _, c17_b_ts, _ = score_cade_detector(cade17_zt, c17_b_c, c17_b_m, c17_b_mad)
    _, _, c17_b_us, _ = score_cade_detector(cade17_zu, c17_b_c, c17_b_m, c17_b_mad)
    c17_th_b = p95(c17_b_vs)
    c17_r1b["CADE (Benign MAD Recal)"] = {
        **eval_detection_block(c17_b_ts[test_b_mask17], c17_b_us, c17_th_b, unk_names17),
        "all_known_eval": eval_detection_block(c17_b_ts, c17_b_us, c17_th_b, unk_names17),
    }
    cic17_res["regimes"]["1b_unsupervised_benign_only_vs_primary_unknown"] = c17_r1b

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

    gsn17_2 = make_gsn()
    upd17_2 = recalibrate_gsn_scales(gsn17_2, xv2, y_v17, device)
    gv2 = score_numpy(gsn17_2, xv2, device, 32768)
    thr2_17 = p95(gv2["unknown_score"])
    gt2 = score_numpy(gsn17_2, xt2, device, 32768)
    gu2 = score_numpy(gsn17_2, xu2, device, 32768)
    ge2 = score_numpy(gsn17_2, xe2, device, 32768)
    tc2_17 = ecdf_map(gv2["sum_prototype_distance"], gv2["predictions"], gt2["sum_prototype_distance"], gt2["predictions"])
    uc2_17 = ecdf_map(gv2["sum_prototype_distance"], gv2["predictions"], gu2["sum_prototype_distance"], gu2["predictions"])
    ec2_17 = ecdf_map(gv2["sum_prototype_distance"], gv2["predictions"], ge2["sum_prototype_distance"], ge2["predictions"])

    v2_log, v2_pen = mlp.predict_logits_and_penultimate(xv2, device, 8192)
    t2_log, t2_pen = mlp.predict_logits_and_penultimate(xt2, device, 8192)
    u2_log, u2_pen = mlp.predict_logits_and_penultimate(xu2, device, 8192)
    e2_log, e2_pen = mlp.predict_logits_and_penultimate(xe2, device, 8192)
    mlp2_p = t2_log.argmax(axis=1)
    _, rpm2_v = score_rpm(rpm, xv2, device)
    rpm2_p, rpm2_t = score_rpm(rpm, xt2, device)
    _, rpm2_u = score_rpm(rpm, xu2, device)
    _, rpm2_e = score_rpm(rpm, xe2, device)

    _, c2_17_zv, _, c2_17_vs = eval_cade(cade_cae, cade_mlp, xv2, cade_cents0, cade_meds0, cade_mads0, device)
    c2_17_tp, c2_17_zt, _, c2_17_ts = eval_cade(cade_cae, cade_mlp, xt2, cade_cents0, cade_meds0, cade_mads0, device)
    _, c2_17_zu, _, c2_17_us = eval_cade(cade_cae, cade_mlp, xu2, cade_cents0, cade_meds0, cade_mads0, device)
    _, c2_17_ze, _, c2_17_es = eval_cade(cade_cae, cade_mlp, xe2, cade_cents0, cade_meds0, cade_mads0, device)

    c2_cm_c, c2_cm_m, c2_cm_mad = fit_cade_target_stats(c2_17_zv, y_v17, cade_cents0, cade_meds0, cade_mads0, min_support=8, update_centroids=True)
    _, _, c2_cm_vs, _ = score_cade_detector(c2_17_zv, c2_cm_c, c2_cm_m, c2_cm_mad)
    _, _, c2_cm_ts, _ = score_cade_detector(c2_17_zt, c2_cm_c, c2_cm_m, c2_cm_mad)
    _, _, c2_cm_us, _ = score_cade_detector(c2_17_zu, c2_cm_c, c2_cm_m, c2_cm_mad)
    _, _, c2_cm_es, _ = score_cade_detector(c2_17_ze, c2_cm_c, c2_cm_m, c2_cm_mad)

    maha2_17 = SharedMahalanobisScorer.fit(v2_pen, y_v17_compact)
    bank2_17 = build_reference_bank(v2_pen, y_v17_compact, np.arange(len(y_v17_compact)), max_per_class=15000, seed=SEED)
    knn2_17 = DeepKNNScorer.from_bank({"features": bank2_17["features"]}, k=20)
    raw2_17 = RawMahalanobisDetector.fit(xv2, y_v17_compact)

    r2v_s, _ = gpu_mahalanobis(raw2_17, xv2, device)
    r2t_s, r2t_p = gpu_mahalanobis(raw2_17, xt2, device)
    r2u_s, _ = gpu_mahalanobis(raw2_17, xu2, device)
    r2e_s, _ = gpu_mahalanobis(raw2_17, xe2, device)

    c17_r2 = {
        "GroupSpliceNet (A Recal)": {
            "updated_classes": upd17_2,
            **post_rejection_f1(y_t17, gt2["predictions"], gt2["unknown_score"], thr2_17, present_labels17),
            "primary": eval_detection_block(gt2["unknown_score"], gu2["unknown_score"], thr2_17, unk_names17),
            "extra": eval_detection_block(gt2["unknown_score"], ge2["unknown_score"], thr2_17, ex_names17),
        },
        "GroupSpliceNet (C Raw+ECDF)": {
            **post_rejection_f1(y_t17, gt2["predictions"], tc2_17, 0.95, present_labels17),
            "primary": eval_detection_block(tc2_17, uc2_17, 0.95, unk_names17),
            "extra": eval_detection_block(tc2_17, ec2_17, 0.95, ex_names17),
        },
    }
    for name, (vs, ts, us, es, pr) in {
        "Raw Mahalanobis (2017)": (r2v_s, r2t_s, r2u_s, r2e_s, r2t_p),
        "CE-MLP + MSP": (score_msp(v2_log), score_msp(t2_log), score_msp(u2_log), score_msp(e2_log), mlp2_p),
        "CE-MLP + MaxLogit": (score_maxlogit(v2_log), score_maxlogit(t2_log), score_maxlogit(u2_log), score_maxlogit(e2_log), mlp2_p),
        "CE-MLP + Energy": (score_energy(v2_log), score_energy(t2_log), score_energy(u2_log), score_energy(e2_log), mlp2_p),
        "CE-MLP + Mahalanobis (2017 Bank)": (
            gpu_mahalanobis(maha2_17.detector, v2_pen, device)[0],
            gpu_mahalanobis(maha2_17.detector, t2_pen, device)[0],
            gpu_mahalanobis(maha2_17.detector, u2_pen, device)[0],
            gpu_mahalanobis(maha2_17.detector, e2_pen, device)[0],
            mlp2_p,
        ),
        "CE-MLP + Deep kNN (2017 Bank)": (
            gpu_knn(knn2_17, v2_pen, device),
            gpu_knn(knn2_17, t2_pen, device),
            gpu_knn(knn2_17, u2_pen, device),
            gpu_knn(knn2_17, e2_pen, device),
            mlp2_p,
        ),
        "RPM-Net": (rpm2_v, rpm2_t, rpm2_u, rpm2_e, rpm2_p),
        "CADE": (c2_17_vs, c2_17_ts, c2_17_us, c2_17_es, c2_17_tp),
        "CADE (2017 Centroid+MAD)": (c2_cm_vs, c2_cm_ts, c2_cm_us, c2_cm_es, c2_17_tp),
    }.items():
        th = p95(vs)
        c17_r2[name] = {
            **post_rejection_f1(y_t17, pr, ts, th, present_labels17),
            "primary": eval_detection_block(ts, us, th, unk_names17),
            "extra": eval_detection_block(ts, es, th, ex_names17),
        }
    cic17_res["regimes"]["2_target_pp_and_recal"] = c17_r2

    final_payload = {
        "experiment_code": "BC8",
        "source_bundles": {
            "GroupSpliceNet": str(GSN_BUNDLE),
            "Baselines": str(BASE_BUNDLE),
            "RPM-Net": str(RPM_BUNDLE),
            "CADE": str(CADE_BUNDLE),
        },
        "zero_weight_updates": True,
        "zero_unknown_calibration": True,
        "insdn": insdn_res,
        "cicids2017": cic17_res,
    }
    (OUT_DIR / "bc8_metrics.json").write_text(
        json.dumps(final_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("BC8 DONE! Saved to", OUT_DIR / "bc8_metrics.json", flush=True)


if __name__ == "__main__":
    main()
