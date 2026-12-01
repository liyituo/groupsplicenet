"""Run LW4 A2/A3 using one audited known-only cache and parallel GPU workers."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dataset import FeaturePreprocessor
from group_splice import GroupSpliceLoss, GroupSpliceNet, squared_distance_to_class
from group_splice_data import StrictTimeDataModule
from run_lw4_ablation import configuration, row_hash, run_eval
import train_group_splice as training


VARIANTS = {
    "no_compact": {"lambda_compact": 0.0, "lambda_sep": 0.05},
    "no_prototype_separation": {"lambda_compact": 0.1, "lambda_sep": 0.0},
}
EPOCHS = 30
BATCH_SIZE = 512
PATIENCE = 8
SEED = 42


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def verify_prepared(prepared, bundle, expected):
    if len(prepared.X_known_test) or len(prepared.X_unknown_test):
        raise ValueError("Test features must not be materialized before model freeze")
    if prepared.preprocessor.to_dict() != bundle["preprocessor"]:
        raise ValueError("Prepared data preprocessor differs from LW4")
    actual = {
        "feature_hash": prepared.schema.feature_hash,
        "train_count": len(prepared.y_train),
        "val_count": len(prepared.y_val),
        **{f"{s}_row_ids_sha256": row_hash(prepared.split_row_ids[s]) for s in ("train", "val")},
    }
    if prepared.schema.feature_hash != bundle["feature_hash"]:
        raise ValueError("Feature hash differs from the LW4 reference")
    mismatch = {key: {"expected": expected.get(key), "actual": value}
                for key, value in actual.items() if expected.get(key) != value}
    if mismatch:
        raise ValueError(f"Known train/validation rows differ from LW4: {mismatch}")
    return actual


def prepare_cache(args, reference):
    if args.cache.exists():
        raise FileExistsError(f"Refusing to overwrite cache: {args.cache}")
    config = configuration(reference, args.data_dir, args.output_root)
    module = StrictTimeDataModule(config)
    module._restore_plan(reference["strict_split"])
    module._check_provenance(reference["strict_split"])
    prepared = module.prepare()
    expected = json.loads(args.split_identity.read_text(encoding="utf-8"))
    actual = verify_prepared(prepared, reference, expected)
    module._check_provenance(reference["strict_split"])
    args.cache.mkdir(parents=True, exist_ok=False)
    items = {"X_train": prepared.X_train, "y_train": prepared.y_train,
             "X_val": prepared.X_val, "y_val": prepared.y_val}
    files = {}
    for name, array in items.items():
        target = args.cache / f"{name}.npy"
        np.save(target, array, allow_pickle=False)
        files[name] = {"shape": list(array.shape), "dtype": str(array.dtype),
                       "sha256": sha_file(target), "size": target.stat().st_size}
        print(f"saved and verified {name}: shape={array.shape}", flush=True)
    write_json(args.cache / "manifest.json", {
        "reference_bundle_sha256": sha_file(args.bundle),
        "known_split_identity": actual,
        "features": reference["feature_hash"],
        "preprocessor_matches_lw4": True,
        "test_features_materialized": False,
        "files": files,
    })
    print(f"Verified known-only LW4 cache ready: {args.cache}", flush=True)


def open_cache(args, reference):
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["reference_bundle_sha256"] != sha_file(args.bundle):
        raise ValueError("Cache is linked to a different reference checkpoint")
    expected = json.loads(args.split_identity.read_text(encoding="utf-8"))
    for k, v in manifest["known_split_identity"].items():
        if expected.get(k) != v:
            raise ValueError(f"Cached split identity differs from LW4: {k}")
    if (manifest["features"] != reference["feature_hash"] or manifest["test_features_materialized"]
            or manifest["preprocessor_matches_lw4"] is not True):
        raise ValueError("Unexpected cache schema or test materialization")
    arrays = {}
    for name in ("X_train", "y_train", "X_val", "y_val"):
        target = args.cache / f"{name}.npy"
        info = manifest["files"][name]
        if target.stat().st_size != info["size"] or sha_file(target) != info["sha256"]:
            raise ValueError(f"Corrupt cache file: {name}")
        data = np.load(target, mmap_mode="r", allow_pickle=False)
        if list(data.shape) != info["shape"] or str(data.dtype) != info["dtype"]:
            raise ValueError(f"Cache shape or dtype differs: {name}")
        arrays[name] = data
    if arrays["X_train"].shape != (expected["train_count"], 71) or arrays["X_val"].shape != (expected["val_count"], 71):
        raise ValueError("Cached feature shapes are inconsistent with LW4")
    if arrays["y_train"].shape != (expected["train_count"],) or arrays["y_val"].shape != (expected["val_count"],):
        raise ValueError("Cached label shapes are inconsistent with LW4")
    return arrays, manifest


def make_loss_factory(variant):
    weights = VARIANTS[variant]

    def create(*pos, **kw):
        if "lambda_compact" in kw or "lambda_sep" in kw:
            raise ValueError("The loss trainer unexpectedly supplies an ablated parameter")
        return GroupSpliceLoss(*pos, **kw, **weights)

    return create


def freeze_result(result, reference, config, metadata, output: Path):
    empty = np.empty((0, sum(reference["group_dims"])), dtype=np.float32)
    prepared_meta = SimpleNamespace(
        X_known_test=empty, X_unknown_test=empty,
        known_classes=reference["known_classes"], unknown_classes=reference["unknown_classes"],
        schema=SimpleNamespace(feature_hash=reference["feature_hash"]), config=config,
        preprocessor=FeaturePreprocessor.from_dict(reference["preprocessor"]),
        audit={"strict_split": reference["strict_split"]},
    )
    target = output / "freeze_bundle.pt"
    temporary = output / "freeze_bundle.tmp"
    training.save_freeze_bundle(result, prepared_meta, temporary)
    frozen = torch.load(temporary, map_location="cpu", weights_only=True)
    frozen["ablation"] = metadata
    torch.save(frozen, temporary)
    temporary.replace(target)
    return frozen


def score_mmap(model, features, device, batch_size=4096):
    model.eval()
    collected = {key: [] for key in training._SCORE_KEYS}
    with torch.no_grad():
        for start in range(0, int(features.shape[0]), batch_size):
            chunk = torch.as_tensor(
                np.ascontiguousarray(features[start : start + batch_size]),
                dtype=torch.float32, device=device,
            )
            outputs = model(chunk)
            for key in training._SCORE_KEYS:
                if key in outputs:
                    collected[key].append(outputs[key].detach().cpu())
            del chunk, outputs
    return {key: torch.cat(values).numpy() for key, values in collected.items() if values}


def freeze_from_best_checkpoint(args, reference, checkpoint_path: Path, metadata_path: Path):
    """Finish calibration from an early-stopped best checkpoint. No optimizer state exists."""

    variant = args.variant
    output = args.output_root / variant / "seed_42"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "freeze_bundle.pt").exists() or (output / "metrics.json").exists():
        raise FileExistsError(f"Refusing to overwrite a finished run: {output}")
    config = configuration(reference, args.data_dir, args.output_root)
    arrays, manifest = open_cache(args, reference)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update({
        "continuation": "calibration_from_best_checkpoint",
        "exact_resume": False,
        "source_checkpoint": str(checkpoint_path.resolve()),
        "source_best_epoch": int(checkpoint["best_epoch"]),
        "source_best_val_macro_f1": float(checkpoint["best_val_macro_f1"]),
        "reason": "Training already early-stopped; original crash was CUDA OOM during validation calibration. Optimizer/RNG were never saved.",
        "known_split_identity": manifest["known_split_identity"],
        "cache_manifest_sha256": sha_file(args.cache / "manifest.json"),
    })
    write_json(output / "experiment.json", metadata)
    device = torch.device("cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    model = GroupSpliceNet(
        tuple(reference["group_dims"]), len(reference["known_classes"]),
        embed_dim=int(reference["embed_dim"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    x_val, y_val = arrays["X_val"], arrays["y_val"]
    distances = []
    labels_gpu = []
    with torch.no_grad():
        for start in range(0, int(y_val.shape[0]), 4096):
            features = torch.as_tensor(
                np.ascontiguousarray(x_val[start : start + 4096]),
                dtype=torch.float32, device=device,
            )
            labels = torch.as_tensor(
                np.ascontiguousarray(y_val[start : start + 4096]),
                dtype=torch.long, device=device,
            )
            distances.append(
                squared_distance_to_class(
                    model.encode(features), model.prototypes, labels, model.valid_mask
                )
            )
            labels_gpu.append(labels)
            del features
    model.fit_residual_scale(torch.cat(distances, dim=0), torch.cat(labels_gpu, dim=0))
    print("calibration scales fitted from best checkpoint", flush=True)
    print("scoring validation set for threshold freeze", flush=True)
    val_scores = score_mmap(model, x_val, device)
    thresholds = training.calibrate_thresholds(model, val_scores, 0.95)
    result = {
        "model": model, "threshold": thresholds["unknown_threshold"], "thresholds": thresholds,
        "best_epoch": int(checkpoint["best_epoch"]),
        "best_val_macro_f1": float(checkpoint["best_val_macro_f1"]),
        "val_reject_rate": float((val_scores["unknown_score"] > thresholds["unknown_threshold"]).mean()),
        "context_weight_rms": float(model.context_weight_rms()),
        "history": checkpoint.get("history", []),
        "splice_mode": reference["splice_mode"],
        "lambda_surprise": float(reference["lambda_surprise"]),
        "splice_margin": float(reference["splice_margin"]),
        "conditional_probe_trained": False,
        "group_dims": tuple(int(v) for v in reference["group_dims"]),
        "calibration_counts": dict(model.calibration_counts),
    }
    training.save_checkpoint(result, output / "model_best.pt")
    freeze_result(result, reference, config, metadata, output)
    write_json(output / "training_history.json", result["history"])
    print(f"{variant}: model and four known-validation thresholds frozen from best checkpoint", flush=True)


def train_variant(args, reference):
    variant = args.variant
    if variant not in VARIANTS:
        raise ValueError("An A2/A3 variant is required")
    if reference["splice_mode"] != "swap" or reference["conditional_probe_trained"]:
        raise ValueError("Expected the frozen LW4 model without the conditional probe")
    oom_dir = args.output_root / variant / "seed_42_oom_20261108"
    oom_ckpt, oom_meta = oom_dir / "model_best.pt", oom_dir / "experiment.json"
    if variant == "no_compact" and oom_ckpt.is_file() and oom_meta.is_file():
        print(
            "no_compact already early-stopped at the saved best checkpoint; "
            "finishing calibration instead of training from scratch",
            flush=True,
        )
        freeze_from_best_checkpoint(args, reference, oom_ckpt, oom_meta)
        return
    config = configuration(reference, args.data_dir, args.output_root)
    module = StrictTimeDataModule(config)
    module._restore_plan(reference["strict_split"])
    module._check_provenance(reference["strict_split"])
    arrays, manifest = open_cache(args, reference)
    output = args.output_root / variant / "seed_42"
    output.mkdir(parents=True, exist_ok=False)
    weights = VARIANTS[variant]
    metadata = {
        "variant": variant, "seed": SEED, "feature_permutation": None,
        "group_dims": list(reference["group_dims"]),
        "reference_bundle": str(args.bundle.resolve()), "reference_bundle_sha256": sha_file(args.bundle),
        "known_split_identity": manifest["known_split_identity"],
        "cache_manifest_sha256": sha_file(args.cache / "manifest.json"),
        "epochs": EPOCHS, "patience": PATIENCE, "batch_size": BATCH_SIZE,
        "learning_rate": 1e-3, "lambda_cls": 1.0,
        **weights, "lambda_splice": float(reference["lambda_surprise"]),
        "splice_margin": float(reference["splice_margin"]), "conditional_predictor_trained": False,
        "model_selection": "known-validation macro-F1",
    }
    write_json(output / "experiment.json", metadata)
    training.GroupSpliceLoss = make_loss_factory(variant)
    print(f"Starting {variant}; split IDs and preprocessor match LW4; loss weights: {weights}", flush=True)
    result = training.fit_arrays(
        arrays["X_train"], arrays["y_train"], arrays["X_val"], arrays["y_val"],
        tuple(reference["group_dims"]), epochs=EPOCHS, batch_size=BATCH_SIZE,
        embed_dim=int(reference["embed_dim"]), learning_rate=1e-3, patience=PATIENCE,
        splice_mode=reference["splice_mode"], lambda_surprise=float(reference["lambda_surprise"]),
        splice_margin=float(reference["splice_margin"]), train_conditional_probe=False,
        threshold_quantile=0.95, device=torch.device("cuda"), seed=SEED,
        checkpoint_path=output / "model_best.pt",
    )
    training.save_checkpoint(result, output / "model_best.pt")
    freeze_result(result, reference, config, metadata, output)
    write_json(output / "training_history.json", result["history"])
    print(f"{variant}: model and four known-validation thresholds frozen", flush=True)


def evaluate_variant(args, reference):
    output = args.output_root / args.variant / "seed_42"
    if (output / "metrics.json").exists():
        raise FileExistsError(f"Evaluation already exists: {output}")
    frozen = torch.load(output / "freeze_bundle.pt", map_location="cpu", weights_only=True)
    if frozen["ablation"]["variant"] != args.variant:
        raise ValueError("Variant does not match frozen model")
    config = configuration(reference, args.data_dir, output)
    run_eval(SimpleNamespace(output_dir=output, test_identity=args.test_identity), frozen, config)


def orchestrate(args):
    status_path = args.output_root / "loss_ablations_seed42_status.json"
    prep_log = args.output_root / "loss_ablations_seed42_prepare.log"
    if status_path.exists() or prep_log.exists() or args.cache.exists():
        raise FileExistsError("A loss-ablation run or its cache already exists")
    for variant in VARIANTS:
        if (args.output_root / variant / "seed_42").exists() or (args.output_root / f"{variant}_seed42.log").exists():
            raise FileExistsError(f"Output already exists for {variant}")
    status = {"phase": "preparing_known_only_cache", "variants": list(VARIANTS),
              "cache": str(args.cache), "unknown_test_opened": False}
    write_json(status_path, status)
    base = [sys.executable, "-u", str(Path(__file__).resolve()),
            "--bundle", str(args.bundle), "--data-dir", str(args.data_dir),
            "--split-identity", str(args.split_identity), "--test-identity", str(args.test_identity),
            "--output-root", str(args.output_root), "--cache", str(args.cache)]
    with prep_log.open("x", encoding="utf-8") as stream:
        prep = subprocess.run(base + ["--stage", "prepare"], stdin=subprocess.DEVNULL,
                              stdout=stream, stderr=subprocess.STDOUT)
    if prep.returncode:
        status.update(phase="cache_failed", exit_code=prep.returncode)
        write_json(status_path, status)
        raise RuntimeError(f"Known-only data preparation failed: {prep.returncode}")
    processes = {}
    for variant in VARIANTS:
        log = args.output_root / f"{variant}_seed42.log"
        with log.open("x", encoding="utf-8") as stream:
            processes[variant] = subprocess.Popen(base + ["--stage", "train", "--variant", variant],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    status.update(phase="training", pids={name: proc.pid for name, proc in processes.items()})
    write_json(status_path, status)
    print("Started both GPU training workers:", status["pids"], flush=True)
    exits = {name: proc.wait() for name, proc in processes.items()}
    status["train_exit_codes"] = exits
    if any(exits.values()):
        status["phase"] = "training_failed"
        write_json(status_path, status)
        raise RuntimeError(f"At least one ablation training worker failed: {exits}")
    for variant in VARIANTS:
        if not (args.output_root / variant / "seed_42" / "freeze_bundle.pt").is_file():
            raise FileNotFoundError(f"Frozen model is missing: {variant}")
    status["phase"] = "evaluating_frozen_models"
    status["both_models_frozen_before_test_opened"] = True
    # Mark test access conservatively before launching the first evaluator.
    status["unknown_test_opened"] = True
    write_json(status_path, status)
    for variant in VARIANTS:
        log = args.output_root / f"{variant}_seed42.log"
        with log.open("a", encoding="utf-8") as stream:
            result = subprocess.run(base + ["--stage", "evaluate", "--variant", variant],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(phase="evaluation_failed", failed_variant=variant, exit_code=result.returncode)
            write_json(status_path, status)
            raise RuntimeError(f"Ablation evaluation failed: {variant}")
    status.update(phase="completed", unknown_test_opened=True)
    write_json(status_path, status)
    print("Both ablations completed and evaluated.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-identity", type=Path, required=True)
    parser.add_argument("--test-identity", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "train", "evaluate", "orchestrate"), required=True)
    parser.add_argument("--variant", choices=tuple(VARIANTS))
    args = parser.parse_args()
    if args.stage == "orchestrate":
        orchestrate(args)
        return
    reference = torch.load(args.bundle, map_location="cpu", weights_only=True)
    if args.stage == "prepare":
        prepare_cache(args, reference)
    elif args.stage == "train":
        train_variant(args, reference)
    else:
        if args.variant is None:
            parser.error("--variant is required for evaluation")
        evaluate_variant(args, reference)
    gc.collect()


if __name__ == "__main__":
    main()
