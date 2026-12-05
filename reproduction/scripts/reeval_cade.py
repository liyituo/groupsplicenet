"""Re-evaluate released CADE seed-42 weights (MLP + contrastive AE + MAD) on the audited LW4 test split."""
import json, os, sys
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import accuracy_score, f1_score

R = Path(os.environ.get("GSN_REPO", "/root/autodl-tmp/PGE-ProtoNet/FX1/groupsplicenet")); FX1 = R.parent
sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "experiments/sota/cade"))
import train_cade_lw4_strict as C
from group_splice_data import StrictTimeDataModule

out = FX1 / "repro_results/sota/cade_seed42_cae250"; out.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")
C.set_all_seeds(C.SEED)

reference = torch.load(R / "weights/groupsplicenet/seed_42/freeze_bundle.pt", map_location="cpu", weights_only=True)
frozen = torch.load(R / "weights/sota/cade_seed42_cae250/freeze_bundle.pt", map_location="cpu", weights_only=True)
assert frozen["model_name"] == "CADE"
assert frozen["strict_split"] == reference["strict_split"]
assert frozen["preprocessor"] == reference["preprocessor"]
expected_test = json.loads((R / "results/calibration_strategies/seed_42_audit_metrics.json").read_text())["test_row_ids_sha256"]

num_classes = len(reference["known_classes"])
mlp_dims = list(frozen["mlp_dims"]); cae_dims = tuple(frozen["cae_dims"])
mlp = C.CADEMLPClassifier(input_dim=mlp_dims[0], hidden_dims=tuple(mlp_dims[1:-1]), num_classes=mlp_dims[-1]).to(device)
mlp.load_state_dict(frozen["mlp_state_dict"]); mlp.eval()
cae = C.CADEContrastiveAE(dims=cae_dims).to(device)
cae.load_state_dict(frozen["cae_state_dict"]); cae.eval()

centroids = np.asarray(frozen["centroids"], dtype=np.float64)
dis_medians = np.asarray(frozen["dis_medians"], dtype=np.float64)
mad_family = np.asarray(frozen["mad_family"], dtype=np.float64)
distance_lowerbounds = np.asarray(frozen["distance_lowerbounds"], dtype=np.float64)
closest_samples = np.asarray(frozen["closest_to_centroid_samples"], dtype=np.float32)
threshold_p95 = float(frozen["threshold"]); mad_threshold = float(frozen["mad_threshold"])

config = C.make_lw4_config(reference, R / "data/raw", out)
test_data = StrictTimeDataModule(config).prepare_test_from_frozen(reference)
identity = {k: C.row_hash(test_data.split_row_ids[k]) for k in ("test", "unknown_test")}
if identity != expected_test:
    raise ValueError(f"Held-out test row hashes differ from LW4: {identity} != {expected_test}")
C.write_json(out / "test_split_verification.json", {"matched": True, "test_row_ids_sha256": identity})

xk = np.ascontiguousarray(test_data.X_known_test, dtype=np.float32)
yk = np.asarray(test_data.y_known_test, dtype=np.int64)
xu = np.ascontiguousarray(test_data.X_unknown_test, dtype=np.float32)
unk_names = np.asarray(test_data.y_unknown_names).astype(str)
print(f"known_test={len(yk)} unknown_test={len(unk_names)}", flush=True)

mlp_pred_k, _ = C.predict_mlp_chunks(mlp, xk, device)
z_kt = C.encode_chunks(cae, xk, device); z_ut = C.encode_chunks(cae, xu, device)
kt_cf, kt_min_dis, known_scores, _ = C.score_cade_detector(z_kt, centroids, dis_medians, mad_family)
ut_cf, ut_min_dis, unknown_scores, _ = C.score_cade_detector(z_ut, centroids, dis_medians, mad_family)

labels_arr = np.arange(num_classes)
rejected_p95 = np.where(known_scores > threshold_p95, -1, mlp_pred_k)
rejected_mad = np.where(known_scores > mad_threshold, -1, mlp_pred_k)
per_unknown_p95 = {n: C.binary_metrics(known_scores, unknown_scores[unk_names == n], threshold_p95) for n in reference["unknown_classes"]}
per_unknown_mad = {n: C.binary_metrics(known_scores, unknown_scores[unk_names == n], mad_threshold) for n in reference["unknown_classes"]}
per_known = {n: {"n": int((yk == i).sum()),
                 "rejection_rate_p95": float((known_scores[yk == i] > threshold_p95).mean()),
                 "rejection_rate_mad35": float((known_scores[yk == i] > mad_threshold).mean())}
             for i, n in enumerate(reference["known_classes"])}
pr_curve = C.compute_cade_inspection_pr_curve(kt_min_dis, known_scores, ut_min_dis, unknown_scores, mad_threshold)
expl = C.run_module4_explanation(cae=cae, x_unknown=xu, unk_names=unk_names, unk_closest=ut_cf,
                                 unk_scores=unknown_scores, centroids=centroids, closest_samples=closest_samples,
                                 distance_lowerbounds=distance_lowerbounds, mad_threshold=mad_threshold,
                                 output_dir=out, device=device, max_per_class=50)
np.savez_compressed(out / "test_scores.npz", known_scores=known_scores, known_labels=yk,
                    known_predictions_mlp=mlp_pred_k, known_predictions_closest=kt_cf,
                    unknown_scores=unknown_scores, unknown_names=unk_names, unknown_closest=ut_cf)
report = {
    "method": "CADE", "training_revision": frozen["training_revision"],
    "split_version": reference["strict_split"]["version"],
    "mlp_meta": frozen["mlp_meta"], "cae_meta": frozen["cae_meta"],
    "known_acc_mlp_pre_rejection": float(accuracy_score(yk, mlp_pred_k)),
    "known_acc_closest_centroid": float(accuracy_score(yk, kt_cf)),
    "known_macro_f1_pre_rejection": float(f1_score(yk, mlp_pred_k, labels=labels_arr, average="macro", zero_division=0)),
    "known_macro_f1_post_rejection": float(f1_score(yk, rejected_p95, labels=labels_arr, average="macro", zero_division=0)),
    "known_macro_f1_post_rejection_mad35": float(f1_score(yk, rejected_mad, labels=labels_arr, average="macro", zero_division=0)),
    "overall": C.binary_metrics(known_scores, unknown_scores, threshold_p95),
    "overall_native_mad35": C.binary_metrics(known_scores, unknown_scores, mad_threshold),
    "macro_auroc_four_unknown": float(np.mean([v["auroc"] for v in per_unknown_p95.values() if v["available"]])),
    "per_unknown_class": per_unknown_p95, "per_unknown_class_native_mad35": per_unknown_mad,
    "per_known_class": per_known, "cade_inspection_effort_pr_mad35": pr_curve,
    "explanation_distance_mm1": expl, "test_row_ids_sha256": identity,
    "checkpoint_and_threshold_frozen_before_test_read": True,
    "eval_from_freeze_bundle": str(R / "weights/sota/cade_seed42_cae250/freeze_bundle.pt"),
}
C.write_json(out / "metrics.json", report)
print(json.dumps({k: report[k] for k in ("known_macro_f1_pre_rejection", "known_macro_f1_post_rejection")}), flush=True)
print("overall:", json.dumps(report["overall"]), flush=True)