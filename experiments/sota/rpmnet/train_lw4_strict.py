"""Train RPM on the frozen LW4 protocol, with strict split and row-ID checks."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from rpmnet import RPMModel, compute_rpm_loss
from config import ExperimentConfig
from group_splice_data import StrictTimeDataModule

TRAINING_REVISION = "weighted_ce_cosine_v2"


def author_class_weights(labels, num_classes):
    """Match rpmnet.data_utils.compute_class_weights without a full loader pass."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    if counts.shape != (num_classes,) or np.any(counts == 0):
        raise ValueError("Training labels must cover exactly the configured known classes")
    weights = counts.max() / counts
    weights = weights / weights.sum() * num_classes
    return counts, {index: float(weight) for index, weight in enumerate(weights)}


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_hash(values) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def write_json(path: Path, value) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def write_torch(path: Path, value) -> None:
    temp = path.with_name(path.name + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def make_config(reference, data_dir: Path, output: Path) -> ExperimentConfig:
    split = reference["strict_split"]
    if split["version"] != "group-splice-time30-known-stratified-v2" or split["seed"] != 42:
        raise ValueError("Expected the LW4 seed-42 strict time-bin plan")
    return ExperimentConfig(
        data_dir=data_dir, output_dir=output, dataset="CICIDS2018", protocol="A",
        known_classes=tuple(reference["known_classes"]),
        unknown_classes=tuple(reference["unknown_classes"]),
        seed=split["seed"], split_strategy="group", group_key="time",
        group_time_bin_seconds=split["group_time_bin_seconds"],
        train_ratio=split["train_ratio"], val_ratio=split["val_ratio"], test_ratio=split["test_ratio"],
        duplicate_conflict_policy=split["duplicate_conflict_policy"], use_log1p=split["use_log1p"],
        materialize_test_splits=False, make_figures=False, device="cuda",
    )


def verify_known_splits(prepared, reference, expected):
    if len(prepared.X_known_test) or len(prepared.X_unknown_test):
        raise RuntimeError("Test features were materialized before model freeze")
    if prepared.preprocessor.to_dict() != reference["preprocessor"]:
        raise ValueError("Known-training preprocessor does not match the LW4 reference")
    if prepared.schema.feature_hash != reference["feature_hash"]:
        raise ValueError("Feature schema differs from the LW4 reference")
    actual = {
        "feature_hash": prepared.schema.feature_hash,
        "train_count": len(prepared.y_train),
        "val_count": len(prepared.y_val),
        **{f"{s}_row_ids_sha256": row_hash(prepared.split_row_ids[s]) for s in ("train", "val")},
    }
    differences = {k: (expected.get(k), v) for k, v in actual.items() if expected.get(k) != v}
    if differences:
        raise ValueError(f"Known train/validation rows differ from LW4: {differences}")
    return actual


@torch.inference_mode()
def scores(model, x: torch.Tensor, batch_size: int = 8192):
    model.eval()
    predictions, unknown = [], []
    for start in range(0, len(x), batch_size):
        pred, distance = model.predict(x[start : start + batch_size])
        predictions.append(pred.cpu().numpy())
        unknown.append((-distance).cpu().numpy())
    if not predictions:
        raise ValueError("Empty evaluation split")
    predictions, unknown = np.concatenate(predictions), np.concatenate(unknown)
    if not np.isfinite(unknown).all():
        raise FloatingPointError("Nonfinite RPM rejection score")
    return predictions, unknown


def binary_metrics(known, unknown, threshold):
    if not len(known) or not len(unknown):
        return {"available": False, "n_known": int(len(known)), "n_unknown": int(len(unknown))}
    labels = np.concatenate((np.zeros(len(known), dtype=np.int8), np.ones(len(unknown), dtype=np.int8)))
    values = np.concatenate((known, unknown))
    return {"available": True, "n_known": int(len(known)), "n_unknown": int(len(unknown)),
            "auroc": float(roc_auc_score(labels, values)),
            "aupr_unknown": float(average_precision_score(labels, values)),
            "known_rejection_rate": float((known > threshold).mean()),
            "unknown_detection_rate": float((unknown > threshold).mean()),
            "threshold": float(threshold), "score_direction": "higher_is_more_unknown"}


def evaluate_test(model, test, frozen, output: Path, expected_test, device):
    identity = {key: row_hash(test.split_row_ids[key]) for key in ("test", "unknown_test")}
    if identity != expected_test:
        raise ValueError("Held-out test row IDs differ from the LW4 audited comparison")
    write_json(output / "test_split_verification.json", {"matched": True, "test_row_ids_sha256": identity})
    xt = torch.as_tensor(test.X_known_test, dtype=torch.float32, device=device)
    xu = torch.as_tensor(test.X_unknown_test, dtype=torch.float32, device=device)
    pred, known = scores(model, xt)
    _, unknown = scores(model, xu)
    y = np.asarray(test.y_known_test)
    names = np.asarray(test.y_unknown_names).astype(str)
    if len(y) != len(pred) or len(names) != len(unknown):
        raise ValueError("Test scores and labels differ in length")
    threshold = float(frozen["threshold"])
    rejected = pred.copy()
    rejected[known > threshold] = -1
    labels = np.arange(len(frozen["known_classes"]))
    per_unknown = {name: binary_metrics(known, unknown[names == name], threshold)
                   for name in frozen["unknown_classes"]}
    per_known = {}
    for index, name in enumerate(frozen["known_classes"]):
        mask = y == index
        per_known[name] = {"n": int(mask.sum()),
                           "rejection_rate": float((known[mask] > threshold).mean()) if mask.any() else None}
    report = {
        "method": "RPM-Net",
        "training_revision": frozen.get("training_revision", "legacy"),
        "split_version": frozen["strict_split"]["version"],
        "best_epoch": int(frozen["best_epoch"]),
        "best_val_macro_f1": float(frozen["best_val_macro_f1"]),
        "known_macro_f1_pre_rejection": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "known_macro_f1_post_rejection": float(f1_score(y, rejected, labels=labels, average="macro", zero_division=0)),
        "overall": binary_metrics(known, unknown, threshold),
        "per_unknown_class": per_unknown,
        "per_known_class": per_known,
        "test_row_ids_sha256": identity,
        "checkpoint_and_threshold_frozen_before_test_read": True,
    }
    aurocs = [x["auroc"] for x in per_unknown.values() if x["available"]]
    report["macro_auroc_four_unknown"] = float(np.mean(aurocs)) if aurocs else None
    np.savez_compressed(output / "test_scores.npz", known_scores=known, known_labels=y,
                        known_predictions=pred, unknown_scores=unknown, unknown_names=names)
    write_json(output / "metrics.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--split-identity", type=Path, required=True)
    p.add_argument("--test-identity", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error("Epochs and batch size must be positive")
    reference = torch.load(args.bundle, map_location="cpu", weights_only=True)
    expected = json.loads(args.split_identity.read_text(encoding="utf-8"))
    expected_test = json.loads(args.test_identity.read_text(encoding="utf-8"))["test_row_ids_sha256"]
    config = make_config(reference, args.data_dir, args.output_dir)
    reference_sha = sha_file(args.bundle)
    if args.resume:
        metadata = json.loads((args.output_dir / "protocol_frozen.json").read_text(encoding="utf-8"))
        if metadata.get("training_revision") != TRAINING_REVISION:
            raise ValueError("This run requires a fresh weighted-CE/cosine experiment; legacy runs cannot resume")
        if (metadata["reference_bundle_sha256"] != reference_sha or metadata["seed"] != args.seed
                or metadata["epochs"] != args.epochs or metadata["batch_size"] != args.batch_size
                or metadata["expected_known_split_identity"] != expected
                or metadata["expected_test_row_ids_sha256"] != expected_test):
            raise ValueError("Resume parameters differ from the frozen run")
        if (args.output_dir / "metrics.json").exists():
            raise FileExistsError("This experiment already completed")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(args.bundle, args.output_dir / "lw4_reference_bundle.pt")
        if sha_file(args.output_dir / "lw4_reference_bundle.pt") != reference_sha:
            raise ValueError("Reference bundle copy failed integrity verification")
        metadata = {
            "dataset": "CICIDS2018", "protocol": "A", "method": "RPM-Net", "seed": args.seed,
            "training_revision": TRAINING_REVISION,
            "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": 0.001,
            "class_weighting": "author max_count/count normalized to sum=num_classes",
            "scheduler": {"name": "CosineAnnealingLR", "T_max": args.epochs, "eta_min": 0.0},
            "lambda_margin": 1.0, "lambda_fisher": 1.0,
            "reference_bundle_sha256": reference_sha, "feature_hash": reference["feature_hash"],
            "known_classes": reference["known_classes"], "unknown_classes": reference["unknown_classes"],
            "strict_split": reference["strict_split"], "expected_known_split_identity": expected,
            "expected_test_row_ids_sha256": expected_test,
            "preprocessor": reference["preprocessor"],
            "checkpoint_selection": "known-validation macro-F1",
            "threshold": "known-validation score p95 (inverted CDF), reject only if score > threshold",
            "unknown_features_used_before_freeze": False,
            "test_features_used_before_freeze": False,
        }
        write_json(args.output_dir / "protocol_frozen.json", metadata)
    module = StrictTimeDataModule(config)
    module._restore_plan(reference["strict_split"])
    module._check_provenance(reference["strict_split"])
    prepared = module.prepare()
    actual = verify_known_splits(prepared, reference, expected)
    module._check_provenance(reference["strict_split"])
    write_json(args.output_dir / "known_split_verification.json",
               {"matched": True, "preprocessor_matches": True, **actual})
    counts, class_weights = author_class_weights(prepared.y_train, len(reference["known_classes"]))
    weight_record = {
        name: {"count": int(counts[index]), "weight": class_weights[index]}
        for index, name in enumerate(reference["known_classes"])
    }
    if args.resume and metadata.get("known_class_weights") != weight_record:
        raise ValueError("Training class frequencies or weights differ from the frozen run")
    metadata["known_class_weights"] = weight_record
    write_json(args.output_dir / "protocol_frozen.json", metadata)
    print(f"LW4 split and preprocessing verified: train={len(prepared.y_train):,}, "
          f"val={len(prepared.y_val):,}. No test features loaded.", flush=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    x_train = torch.as_tensor(prepared.X_train, dtype=torch.float32, device=device)
    y_train = torch.as_tensor(prepared.y_train, dtype=torch.long, device=device)
    x_val = torch.as_tensor(prepared.X_val, dtype=torch.float32, device=device)
    y_val = np.asarray(prepared.y_val).copy()
    del prepared
    gc.collect()
    model = RPMModel(71, 256, 64, len(reference["known_classes"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    rng = np.random.default_rng(args.seed)
    history = []
    best_value, best_epoch, start_epoch = -1.0, 0, 0
    if args.resume:
        state = torch.load(args.output_dir / "last_state.pt", map_location="cpu", weights_only=True)
        if state.get("training_revision") != TRAINING_REVISION or "scheduler" not in state:
            raise ValueError("The checkpoint does not contain the weighted-CE/cosine training state")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rng.bit_generator.state = state["numpy_rng_state"]
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng_states"]])
        start_epoch, best_value, best_epoch = state["epoch"], state["best_value"], state["best_epoch"]
        history = state["history"]
        if scheduler.last_epoch != start_epoch:
            raise ValueError("Checkpoint epoch and scheduler progress differ")
    print(f"Training revision: {TRAINING_REVISION}; class weights: {weight_record}", flush=True)
    print(f"Starting RPM training from epoch {start_epoch + 1}/{args.epochs} on {device}.", flush=True)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        began = time.perf_counter()
        model.train()
        learning_rate = optimizer.param_groups[0]["lr"]
        loss_totals = torch.zeros(4, device=device)
        order = torch.as_tensor(rng.permutation(len(y_train)), dtype=torch.long, device=device)
        for start in range(0, len(order), args.batch_size):
            rows = order[start : start + args.batch_size]
            embedding, _, logits = model(x_train[rows])
            loss, classification, margin, fisher = compute_rpm_loss(
                logits, y_train[rows], embedding, model.reciprocal_points, model.margins,
                lambda_weight=1.0, fisher_lambda=1.0, class_weights=class_weights,
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite RPM loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_totals += torch.stack((loss, classification, margin, fisher)).detach()
            batch = start // args.batch_size + 1
            if batch == 1 or batch % 5000 == 0:
                print(f"epoch {epoch}/{args.epochs} batch {batch} loss={loss.detach().item():.6f} "
                      f"lr={learning_rate:.8f}", flush=True)
        scheduler.step()
        pred, _ = scores(model, x_val)
        value = float(f1_score(y_val, pred, labels=np.arange(len(reference["known_classes"])),
                               average="macro", zero_division=0))
        mean_losses = (loss_totals / batch).cpu().tolist()
        history.append({
            "epoch": epoch, "val_macro_f1": value, "seconds": time.perf_counter() - began,
            "learning_rate": learning_rate, "next_learning_rate": optimizer.param_groups[0]["lr"],
            **dict(zip(("loss", "classification_loss", "margin_loss", "fisher_loss"), mean_losses)),
        })
        if value > best_value:
            best_value, best_epoch = value, epoch
            write_torch(args.output_dir / "best_model.pt", {"model": model.state_dict(),
                        "epoch": epoch, "val_macro_f1": value})
        write_torch(args.output_dir / "last_state.pt", {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
            "training_revision": TRAINING_REVISION, "scheduler": scheduler.state_dict(),
            "best_value": best_value, "best_epoch": best_epoch, "history": history,
            "numpy_rng_state": rng.bit_generator.state, "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        })
        write_json(args.output_dir / "training_history.json", history)
        print(f"epoch {epoch}/{args.epochs} val_macro_f1={value:.6f} best={best_value:.6f}", flush=True)

    best = torch.load(args.output_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    _, val_scores = scores(model, x_val)
    threshold = float(np.quantile(val_scores, 0.95, method="inverted_cdf"))
    frozen = {"model_name": "RPM-Net", "state_dict": model.state_dict(), "best_epoch": best_epoch,
              "training_revision": TRAINING_REVISION, "training_configuration": metadata,
              "best_val_macro_f1": best_value, "threshold": threshold,
              "known_classes": reference["known_classes"], "unknown_classes": reference["unknown_classes"],
              "feature_hash": reference["feature_hash"], "strict_split": reference["strict_split"],
              "preprocessor": reference["preprocessor"], "test_materialized_at_freeze": False}
    write_torch(args.output_dir / "freeze_bundle.pt", frozen)
    print(f"Checkpoint and p95 threshold frozen; val_rejection={(val_scores > threshold).mean():.6f}. "
          "Loading held-out test data.", flush=True)
    del x_train, y_train, x_val, y_val, val_scores
    if "order" in locals():
        del order
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    test = StrictTimeDataModule(config).prepare_test_from_frozen(frozen)
    evaluate_test(model, test, frozen, args.output_dir, expected_test, device)


if __name__ == "__main__":
    main()
