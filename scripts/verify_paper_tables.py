#!/usr/bin/env python3
"""Verify that all key numbers reported in the GroupSpliceNet paper match the raw JSON logs in results/."""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"


def load(rel: str) -> dict:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def check(label: str, actual: float, expected: float, tol: float = 1e-4) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: actual={actual:.6f} vs expected={expected:.6f} (tol={tol})")


def main() -> int:
    passed = 0

    # 1. Table 4: Main split (seed=42) & multi-seed (43, 44)
    gs42 = load("main_seed42/groupsplicenet_metrics.json")
    s42 = gs42["scores"]["standardized_prototype_distance"]["overall"]
    check("GS42 pre-F1", gs42["known_macro_f1_pre_rejection"], 0.8916)
    check("GS42 post-F1", gs42["known_macro_f1_post_rejection"], 0.8543)
    check("GS42 AUROC", s42["auroc"], 0.8617)
    check("GS42 AUPR-OUT", s42["aupr_unknown"], 0.5738)
    check("GS42 overall recall", s42["unknown_detection_rate"], 0.5808)
    check("GS42 known FRR", gs42["known_reject_rate_test"], 0.0534)
    passed += 6

    gs43 = load("multiseed/seed_43_metrics.json")
    s43 = gs43["scores"]["standardized_prototype_distance"]["overall"]
    check("GS43 AUROC", s43["auroc"], 0.8831)
    check("GS43 AUPR-OUT", s43["aupr_unknown"], 0.3931)
    check("GS43 overall recall", s43["unknown_detection_rate"], 0.7470)

    gs44 = load("multiseed/seed_44_metrics.json")
    s44 = gs44["scores"]["standardized_prototype_distance"]["overall"]
    check("GS44 AUROC", s44["auroc"], 0.8576)
    check("GS44 AUPR-OUT", s44["aupr_unknown"], 0.5292)
    check("GS44 overall recall", s44["unknown_detection_rate"], 0.5442)
    passed += 6

    # General baselines (Deep kNN)
    bl = load("main_seed42/baselines_metrics.json")["methods"]
    knn = bl["CE-MLP + Deep kNN"]["overall"]
    check("Deep kNN AUROC", knn["auroc"], 0.8609)
    check("Deep kNN AUPR-OUT", knn["aupr_unknown"], 0.1166)
    check("Deep kNN recall", knn["unknown_detection_rate_p95"], 0.4151)
    passed += 3

    # SOTA 1: RPM-Net
    rpm = load("main_seed42/rpmnet_metrics.json")
    check("RPM-Net pre-F1", rpm["known_macro_f1_pre_rejection"], 0.8887)
    check("RPM-Net post-F1", rpm["known_macro_f1_post_rejection"], 0.8892)
    check("RPM-Net AUROC", rpm["overall"]["auroc"], 0.5600)
    check("RPM-Net AUPR-OUT", rpm["overall"]["aupr_unknown"], 0.0272)
    check("RPM-Net recall", rpm["overall"]["unknown_detection_rate"], 0.0015)
    check("RPM-Net FRR", rpm["overall"]["known_rejection_rate"], 0.0067)
    passed += 6

    # SOTA 2: CADE
    cade = load("main_seed42/cade_metrics.json")
    check("CADE pre-F1", cade["known_macro_f1_pre_rejection"], 0.8647)
    check("CADE post-F1", cade["known_macro_f1_post_rejection"], 0.7762)
    check("CADE AUROC", cade["overall"]["auroc"], 0.6935)
    check("CADE AUPR-OUT", cade["overall"]["aupr_unknown"], 0.0395)
    check("CADE recall", cade["overall"]["unknown_detection_rate"], 0.0104)
    check("CADE FRR", cade["overall"]["known_rejection_rate"], 0.0535)
    passed += 6

    # SOTA 3: EFC
    efc = load("main_seed42/efc_metrics.json")
    check("EFC pre-F1", efc["known_macro_f1_pre_rejection"], 0.6188)
    check("EFC post-F1", efc["known_macro_f1_post_rejection"], 0.6127)
    check("EFC AUROC", efc["overall"]["auroc"], 0.5446)
    check("EFC AUPR-OUT", efc["overall"]["aupr_unknown"], 0.0609)
    check("EFC recall", efc["overall"]["unknown_detection_rate"], 0.3910)
    check("EFC FRR", efc["overall"]["known_rejection_rate"], 0.0489)
    passed += 6

    # 2. Ablations (Fig. 5 & Appendix Table B.1)
    for name, exp_aupr in [
        ("random_groups", 0.0618),
        ("no_compact", 0.2987),
        ("no_prototype_separation", 0.5412),
        ("no_group_swap", 0.3891),
    ]:
        ab = load(f"ablations/{name}/metrics.json")
        ab_ov = ab["scores"]["standardized_prototype_distance"]["overall"]
        check(f"Ablation {name} AUPR-OUT", ab_ov["aupr_unknown"], exp_aupr)
        passed += 1

    # 3. Table 6: Inference-time calibration strategies A–D
    audit = load("calibration_strategies/seed_42_audit_metrics.json")["rules"]
    expected_rules = {
        "A": (0.8617, 0.5738, 0.5808, 0.0534, 0.8543),
        "B": (0.8584, 0.3597, 0.5865, 0.0497, 0.8878),
        "C": (0.8797, 0.5441, 0.7305, 0.0496, 0.8970),
        "D": (0.8370, 0.4189, 0.4011, 0.0497, 0.8996),
    }
    for r, (auroc, aupr, rec, frr, pf1) in expected_rules.items():
        check(f"Strategy {r} AUROC", audit[r]["auroc"], auroc)
        check(f"Strategy {r} AUPR-OUT", audit[r]["aupr_out"], aupr)
        check(f"Strategy {r} recall", audit[r]["unknown_recall"], rec)
        check(f"Strategy {r} FRR", audit[r]["known_rejection_rate"], frr)
        check(f"Strategy {r} post-F1", audit[r]["known_macro_f1_post_rejection"], pf1)
        passed += 5

    # 4. Tables 7–11: Cross-domain transfer (CICIDS2017 & InSDN)
    bc8 = load("transfer/bc8_metrics.json")
    c17_r0 = bc8["cicids2017"]["regimes"]["0_static_zero_shot"]["GroupSpliceNet"]["primary"]["overall"]
    c17_r1b = bc8["cicids2017"]["regimes"]["1b_unsupervised_benign_only_vs_primary_unknown"]["GroupSpliceNet (Benign-Only)"]
    c17_r1 = bc8["cicids2017"]["regimes"]["1_post_encoder_recal_2018pp"]["GroupSpliceNet (A Recal)"]["primary"]["overall"]
    check("CICIDS2017 R0 AUROC", c17_r0["auroc"], 0.5039)
    check("CICIDS2017 R1B benign-only AUROC", c17_r1b["overall"]["auroc"], 0.6912)
    check("CICIDS2017 R1B all-known AUROC", c17_r1b["all_known_eval"]["overall"]["auroc"], 0.6298)
    check("CICIDS2017 R1 AUROC", c17_r1["auroc"], 0.6817)

    ins_r0 = bc8["insdn"]["regimes"]["0_static_zero_shot"]["GroupSpliceNet"]["overall"]
    ins_r1b = bc8["insdn"]["regimes"]["1b_unsupervised_benign_only_vs_unknown"]["GroupSpliceNet (Benign-Only)"]
    ins_r2 = bc8["insdn"]["regimes"]["2_target_pp_and_recal"]["GroupSpliceNet (A Recal)"]["overall"]
    check("InSDN R0 AUROC", ins_r0["auroc"], 0.5005)
    check("InSDN R1B benign-only AUROC", ins_r1b["overall"]["auroc"], 0.7939)
    check("InSDN R1B all-known AUROC", ins_r1b["all_known_eval"]["overall"]["auroc"], 0.6239)
    check("InSDN R2 AUROC", ins_r2["auroc"], 0.7879)
    passed += 8

    print(f"[PASS] All {passed} key paper table assertions matched raw JSON logs exactly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
