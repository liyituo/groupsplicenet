"""Audit frozen category mappings, time-bin assignments and expected row identities."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root
    main_bundle = torch.load(root / "LW4/CICIDS2018_A_group_swap/seed_42/freeze_bundle.pt",
                             map_location="cpu", weights_only=True)
    plan = json.loads((root / "LW4/known_time_group_plan_seed_42.json").read_text())
    new = json.loads((args.run_root / "seed_42/protocol_frozen.json").read_text())
    cache = json.loads((root / "LW4/ablations/shared_known_seed42_loss_20261107/manifest.json").read_text())
    identity = json.loads((root / "LW4/baselines/seed_42/split_identity.json").read_text())
    expected_test = json.loads((root / "LW4/rejection_calibration/seed_42_audit/metrics.json").read_text())
    known, unknown = main_bundle["known_classes"], main_bundle["unknown_classes"]
    if (len(known) != 8 or len(unknown) != 4 or set(known) & set(unknown)
            or new["known_classes"] != known or new["unknown_classes"] != unknown):
        raise ValueError("Known/unknown categories or their index order differ")
    if plan != main_bundle["strict_split"] or new["strict_split"] != plan:
        raise ValueError("Original and corrected time-bin plans differ")
    if (new["preprocessor"] != main_bundle["preprocessor"]
            or new["feature_hash"] != main_bundle["feature_hash"]):
        raise ValueError("The corrected run uses a different feature schema/preprocessor")
    assignments = np.asarray(plan["known_group_plan"], dtype=np.int64)
    if (assignments.shape != (9790, 2) or not np.isin(assignments[:, 1], [0, 1, 2]).all()
            or np.unique(assignments[:, 0]).size != len(assignments)):
        raise ValueError("Invalid or repeated time-bin assignment")
    groups = [assignments[assignments[:, 1] == index, 0] for index in range(3)]
    if any(np.intersect1d(groups[a], groups[b]).size for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("A time bin appears in multiple partitions")
    if (plan["seed"] != 42 or plan["group_time_bin_seconds"] != 30
            or [plan[f"{name}_ratio"] for name in ("train", "val", "test")] != [.7, .15, .15]):
        raise ValueError("Unexpected split seed, bin width or target ratios")
    if (new["expected_known_split_identity"] != identity
            or any(identity[key] != value for key, value in cache["known_split_identity"].items())):
        raise ValueError("Known train/validation identities differ")
    if new["expected_test_row_ids_sha256"] != expected_test["test_row_ids_sha256"]:
        raise ValueError("Expected known/unknown test row identities differ")
    new_known = args.run_root / "seed_42/known_split_verification.json"
    result = {
        "category_order_identical": True, "known_classes": known, "unknown_classes": unknown,
        "known_unknown_disjoint": True, "split_version": plan["version"], "split_seed": plan["seed"],
        "time_bin_seconds": 30, "target_known_ratios": [.7, .15, .15],
        "group_counts": dict(zip(("train", "val", "test"), map(len, groups))),
        "all_time_bins_have_one_assignment": True, "time_bin_sets_disjoint": True,
        "preprocessor_and_feature_order_identical": True,
        "known_split_identity": identity,
        "known_row_reconstruction_verified": new_known.exists(),
        "expected_test_row_ids_sha256": expected_test["test_row_ids_sha256"],
        "test_rows_rechecked_after_current_model_freeze": False,
        "note": "The current trainer verifies reconstructed known rows before its first update, "
                "and known/unknown test row IDs after freezing the model and validation threshold.",
    }
    if new_known.exists():
        actual = json.loads(new_known.read_text())
        if (actual.get("matched") is not True or actual.get("preprocessor_matches") is not True
                or any(actual[key] != value for key, value in cache["known_split_identity"].items())):
            raise ValueError("Current reconstructed known rows do not match")
    (args.run_root / "split_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
