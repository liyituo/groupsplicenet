"""Verify the corrected run against author sources and the audited LW4 cache."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    sys.path.insert(0, str(code))
    sys.path.insert(0, str(args.project_root / "LW4/code"))
    sys.path.insert(0, str(args.project_root / "LW4/ablations"))
    import train_lw4_strict as training
    from group_splice_data import StrictTimeDataModule
    from rpmnet import RPMModel, compute_rpm_loss
    from rpmnet.evaluation import compute_detection_metrics
    from run_lw4_loss_ablations import open_cache

    expected = json.loads((code / "author_source_sha256.json").read_text())
    for relative, sha in expected["source_sha256"].items():
        if digest(code / relative) != sha:
            raise ValueError(f"Author source differs: {relative}")
    root = args.project_root
    bundle_path = root / "LW4/CICIDS2018_A_group_swap/seed_42/freeze_bundle.pt"
    reference = torch.load(bundle_path, map_location="cpu", weights_only=True)
    module = StrictTimeDataModule(training.make_config(reference, root / "data/raw", args.output.parent))
    module._restore_plan(reference["strict_split"])
    module._check_provenance(reference["strict_split"])
    arrays, manifest = open_cache(SimpleNamespace(
        bundle=bundle_path, cache=root / "LW4/ablations/shared_known_seed42_loss_20261107",
        split_identity=root / "LW4/baselines/seed_42/split_identity.json",
    ), reference)
    counts, weights = training.author_class_weights(arrays["y_train"], len(reference["known_classes"]))
    torch.manual_seed(42)
    rows = np.concatenate([np.flatnonzero(arrays["y_train"] == label)[:2] for label in range(8)])
    features = torch.tensor(arrays["X_train"][rows], device="cuda", dtype=torch.float32)
    labels = torch.tensor(arrays["y_train"][rows], device="cuda", dtype=torch.long)
    model = RPMModel(71, 256, 64, 8).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    embedding, _, logits = model(features)
    loss, classification, margin, fisher = compute_rpm_loss(
        logits, labels, embedding, model.reciprocal_points, model.margins,
        lambda_weight=1.0, fisher_lambda=1.0, class_weights=weights,
    )
    expected_ce = F.cross_entropy(logits, labels, weight=torch.tensor(
        [weights[index] for index in range(8)], device="cuda", dtype=torch.float32
    ))
    torch.testing.assert_close(classification, expected_ce, rtol=0, atol=0)
    loss.backward()
    if not bool(torch.isfinite(loss)) or any(
        not bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters() if parameter.grad is not None
    ):
        raise FloatingPointError("Nonfinite loss or gradients in the GPU check")
    optimizer.step()
    scheduler.step()
    if not 0 < optimizer.param_groups[0]["lr"] < 0.001:
        raise ValueError("Cosine learning rate did not decrease")

    previous = root / "LW4/sota/RPM-Net/seed_42"
    old_metrics = json.loads((previous / "metrics.json").read_text())
    with np.load(previous / "test_scores.npz", allow_pickle=False) as saved:
        replay = compute_detection_metrics(-saved["known_scores"], -saved["unknown_scores"])
    if (replay["auroc"] != old_metrics["overall"]["auroc"]
            or replay["aupr_out"] != old_metrics["overall"]["aupr_unknown"]):
        raise ValueError("Old metric replay differs from the author evaluation")
    results = {
        "training_revision": training.TRAINING_REVISION,
        "author_commit": expected["author_commit"],
        "author_sources_match": True,
        "source_sha256": expected["source_sha256"],
        "corrected_driver_sha256": digest(code / "train_lw4_strict.py"),
        "reference_bundle_sha256": digest(bundle_path),
        "known_split_identity": manifest["known_split_identity"],
        "cache_files_sha256_verified": True,
        "raw_file_provenance_matches": True,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "weighted_cross_entropy_matches_author_formula": True,
        "loss_and_gradients_finite": True,
        "class_counts": counts.tolist(),
        "class_weights": weights,
        "cosine_lr_after_one_epoch": optimizer.param_groups[0]["lr"],
        "old_auroc_recomputed_by_author": replay["auroc"],
        "old_aupr_out_recomputed_by_author": replay["aupr_out"],
        "protocol": "LW4 strict Protocol A adaptation",
        "selection": "known-validation macro-F1, then known-validation P95 rejection threshold",
    }
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
