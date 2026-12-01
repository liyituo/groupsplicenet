"""Train or re-evaluate the seed-42 LW4 swap and feature-group ablations."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from config import ExperimentConfig, GROUP_ORDER
from group_splice import GroupSpliceNet
from group_splice_data import StrictTimeDataModule
from train_group_splice import (
    evaluate_open_set,
    fit_arrays,
    save_checkpoint,
    save_freeze_bundle,
)

SEED = 42
EPOCHS = 30
PATIENCE = 8
BATCH_SIZE = 512
LEARNING_RATE = 1e-3


def row_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def input_columns(features, permutation):
    if permutation is None:
        return features
    return np.ascontiguousarray(features[:, permutation])


def configuration(bundle, data_dir, output_dir):
    split = bundle["strict_split"]
    if bundle["seed"] != SEED or split["seed"] != SEED:
        raise ValueError("Expected the LW4 seed-42 freeze bundle")
    return ExperimentConfig(
        data_dir=data_dir, output_dir=output_dir, dataset="CICIDS2018", protocol="A",
        known_classes=tuple(bundle["known_classes"]), unknown_classes=tuple(bundle["unknown_classes"]),
        seed=SEED, split_strategy=bundle["split_strategy"], group_key="time",
        group_time_bin_seconds=split["group_time_bin_seconds"],
        train_ratio=split["train_ratio"], val_ratio=split["val_ratio"], test_ratio=split["test_ratio"],
        duplicate_conflict_policy=split["duplicate_conflict_policy"], use_log1p=split["use_log1p"],
        materialize_test_splits=False, make_figures=False, device="cuda",
    )


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run_fit(args, bundle, config):
    if args.variant is None or args.split_identity is None:
        raise ValueError("--variant and --split-identity are required for training")
    if bundle["splice_mode"] != "swap" or bundle["conditional_probe_trained"]:
        raise ValueError("Expected the original LW4 swap model without the optional probe")
    module = StrictTimeDataModule(config)
    module._restore_plan(bundle["strict_split"])
    module._check_provenance(bundle["strict_split"])
    group_dims = tuple(bundle["group_dims"])
    if group_dims != tuple(module.schema.group_dims) or bundle["feature_hash"] != module.schema.feature_hash:
        raise ValueError("Frozen LW4 feature schema does not match the data")
    names = module.schema.feature_names
    permutation = None
    if args.variant == "random_groups":
        permutation = np.random.default_rng(SEED).permutation(len(names)).tolist()
    assignments = {}
    start = 0
    column_order = list(range(len(names))) if permutation is None else permutation
    for group, width in zip(GROUP_ORDER, group_dims):
        assignments[group] = [names[index] for index in column_order[start : start + width]]
        start += width
    swap_weight = 0.0 if args.variant == "no_group_swap" else float(bundle["lambda_surprise"])
    metadata = {
        "variant": args.variant,
        "seed": SEED,
        "feature_group_seed": SEED if permutation is not None else None,
        "feature_permutation": permutation,
        "group_dims": list(group_dims),
        "assigned_features": assignments,
        "reference_bundle": str(args.bundle.resolve()),
        "reference_bundle_sha256": hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "lambda_splice": swap_weight,
        "splice_margin": float(bundle["splice_margin"]),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "experiment.json", metadata)
    print(f"{args.variant}: seed={SEED}, widths={group_dims}, swap weight={swap_weight}", flush=True)
    prepared = module.prepare()
    module._check_provenance(bundle["strict_split"])
    if prepared.preprocessor.to_dict() != bundle["preprocessor"]:
        raise ValueError("Reconstructed training preprocessor differs from the LW4 frozen preprocessor")
    identity = json.loads(args.split_identity.read_text(encoding="utf-8"))
    reconstructed = {
        "feature_hash": prepared.schema.feature_hash,
        "train_count": len(prepared.y_train), "val_count": len(prepared.y_val),
        **{f"{split}_row_ids_sha256": row_hash(prepared.split_row_ids[split]) for split in ("train", "val")},
    }
    if any(identity[key] != value for key, value in reconstructed.items()):
        raise ValueError("Training or validation rows differ from the audited LW4 splits")
    metadata["split_identity"] = reconstructed
    write_json(args.output_dir / "experiment.json", metadata)
    prepared.X_train = input_columns(prepared.X_train, permutation)
    prepared.X_val = input_columns(prepared.X_val, permutation)
    print(f"Verified LW4 split: train={len(prepared.y_train):,} val={len(prepared.y_val):,}. Starting training.",
          flush=True)
    result = fit_arrays(
        prepared.X_train, prepared.y_train, prepared.X_val, prepared.y_val, group_dims,
        epochs=EPOCHS, batch_size=BATCH_SIZE, embed_dim=int(bundle["embed_dim"]),
        learning_rate=LEARNING_RATE, patience=PATIENCE, splice_mode=bundle["splice_mode"],
        lambda_surprise=swap_weight, splice_margin=float(bundle["splice_margin"]),
        train_conditional_probe=False, threshold_quantile=0.95,
        device=torch.device("cuda"), seed=SEED, checkpoint_path=args.output_dir / "model_best.pt",
    )
    save_checkpoint(result, args.output_dir / "model_best.pt")
    tmp_bundle = args.output_dir / "freeze_bundle.tmp"
    save_freeze_bundle(result, prepared, tmp_bundle)
    frozen = torch.load(tmp_bundle, map_location="cpu", weights_only=True)
    frozen["ablation"] = metadata
    torch.save(frozen, tmp_bundle)
    tmp_bundle.replace(args.output_dir / "freeze_bundle.pt")
    write_json(args.output_dir / "training_history.json", result["history"])
    return frozen


def run_eval(args, frozen, config):
    metadata = frozen["ablation"]
    permutation = metadata["feature_permutation"]
    if permutation is not None and sorted(permutation) != list(range(sum(frozen["group_dims"]))):
        raise ValueError("Invalid feature permutation in ablation bundle")
    print("Training and validation calibration frozen. Loading LW4 test rows.", flush=True)
    prepared = StrictTimeDataModule(config).prepare_test_from_frozen(frozen)
    test_ids = {key: row_hash(prepared.split_row_ids[key]) for key in ("test", "unknown_test")}
    if args.test_identity is not None:
        reference = json.loads(args.test_identity.read_text(encoding="utf-8"))
        if test_ids != reference["test_row_ids_sha256"]:
            raise ValueError("Test rows differ from the audited LW4 evaluation")
    device = torch.device("cuda")
    model = GroupSpliceNet(tuple(frozen["group_dims"]), frozen["num_classes"], embed_dim=frozen["embed_dim"])
    model.load_state_dict(frozen["state_dict"])
    model.to(device)
    bins = prepared.manifest.iloc[prepared.split_positions["unknown_test"]]["group_id_code"].to_numpy()
    report = evaluate_open_set(
        model, input_columns(prepared.X_known_test, permutation), prepared.y_known_test,
        input_columns(prepared.X_unknown_test, permutation), prepared.y_unknown_names,
        device, BATCH_SIZE, infiltration_bins=bins,
    )
    report.update({
        "ablation": metadata,
        "test_row_ids_sha256": test_ids,
        "best_epoch": frozen["best_epoch"],
        "best_val_macro_f1": frozen["best_val_macro_f1"],
    })
    write_json(args.output_dir / "metrics.json", report)
    print(f"Saved {args.output_dir / 'metrics.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("no_group_swap", "random_groups"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-identity", type=Path)
    parser.add_argument("--test-identity", type=Path)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    if args.eval_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if (args.output_dir / "metrics.json").exists():
            parser.error("evaluation output already exists")
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
    config = configuration(bundle, args.data_dir, args.output_dir)
    frozen = bundle if args.eval_only else run_fit(args, bundle, config)
    gc.collect()
    torch.cuda.empty_cache()
    run_eval(args, frozen, config)


if __name__ == "__main__":
    main()
