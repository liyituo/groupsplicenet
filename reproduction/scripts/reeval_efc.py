"""Re-evaluate the released frozen EFC (30-bin inverse Potts) bundle on the audited LW4 test split."""
import os
import json, pickle, sys
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import accuracy_score, f1_score

R = Path(os.environ.get("GSN_REPO", "/root/autodl-tmp/PGE-ProtoNet/FX1/groupsplicenet")); FX1 = R.parent
sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "experiments/sota/efc"))
import fit_freeze_efc_lw4_strict as E
from group_splice_data import StrictTimeDataModule

out = FX1 / "repro_results/sota/efc_seed42_frozen"; out.mkdir(parents=True, exist_ok=True)
E.OUTPUT = out; E.DATA_DIR = R / "data/raw"
device = E.get_device()
E.verify_equivalence(device)

reference = torch.load(R / "weights/groupsplicenet/seed_42/freeze_bundle.pt", map_location="cpu", weights_only=True)
with open(R / "weights/sota/efc_seed42_frozen/freeze_bundle.pkl", "rb") as f:
    frozen = pickle.load(f)
assert frozen["method"] == "EFC"
clf = frozen["clf"]; threshold = float(frozen["threshold"])

prepared = StrictTimeDataModule(E.make_lw4_config(reference)).prepare_test_from_frozen(reference)
expected_test = json.loads((R / "results/calibration_strategies/seed_42_audit_metrics.json").read_text())["test_row_ids_sha256"]
actual_test = {k: E.row_hash(prepared.split_row_ids[k]) for k in ("test", "unknown_test")}
if actual_test != expected_test:
    raise ValueError(f"test row ids differ: {actual_test} != {expected_test}")
print(f"known_test={len(prepared.y_known_test)} unknown_test={len(prepared.y_unknown_names)}", flush=True)

pred_known, energy_known = E.min_class_energy_fast(clf, prepared.X_known_test, device=device)
_, energy_unknown = E.min_class_energy_fast(clf, prepared.X_unknown_test, device=device)
class_ids = np.arange(len(reference["known_classes"]))
rejected = pred_known.copy(); rejected[energy_known > threshold] = -1
names = np.asarray(prepared.y_unknown_names).astype(str)
per_unknown = {n: E.binary_metrics(energy_known, energy_unknown[names == n], threshold) for n in reference["unknown_classes"]}
report = {
    "method": "EFC", "training_revision": frozen["training_revision"],
    "split_version": reference["strict_split"]["version"],
    "known_accuracy": float(accuracy_score(prepared.y_known_test, pred_known)),
    "known_macro_f1_pre_rejection": float(f1_score(prepared.y_known_test, pred_known, labels=class_ids, average="macro", zero_division=0)),
    "known_macro_f1_post_rejection": float(f1_score(prepared.y_known_test, rejected, labels=class_ids, average="macro", zero_division=0)),
    "overall": E.binary_metrics(energy_known, energy_unknown, threshold),
    "per_unknown_class": per_unknown,
    "macro_auroc_four_unknown": float(np.mean([r["auroc"] for r in per_unknown.values()])),
    "test_row_ids_sha256": actual_test,
    "checkpoint_and_threshold_frozen_before_test_read": True,
    "eval_from_freeze_bundle": str(R / "weights/sota/efc_seed42_frozen/freeze_bundle.pkl"),
}
E.write_json(out / "metrics.json", report)
print(f"DONE acc={report['known_accuracy']:.4f} f1={report['known_macro_f1_pre_rejection']:.4f} "
      f"auroc={report['overall']['auroc']:.4f} aupr={report['overall']['aupr_unknown']:.4f} "
      f"det={report['overall']['unknown_detection_rate']:.4f}", flush=True)