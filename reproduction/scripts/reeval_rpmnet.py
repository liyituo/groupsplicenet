"""Re-evaluate the released RPM-Net seed-42 weights on the audited LW4 test split."""
import json, os, sys
from pathlib import Path
import numpy as np, torch

R = Path(os.environ.get("GSN_REPO", "/root/autodl-tmp/PGE-ProtoNet/FX1/groupsplicenet"))
FX1 = R.parent
sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "experiments/sota/rpmnet"))
sys.path.insert(0, str(R / "experiments/sota/rpmnet/src"))

import train_lw4_strict as rpm
from group_splice_data import StrictTimeDataModule
from rpmnet import RPMModel

out = FX1 / "repro_results/sota/rpmnet_seed42"
out.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

reference = torch.load(R / "weights/groupsplicenet/seed_42/freeze_bundle.pt", map_location="cpu", weights_only=True)
frozen = torch.load(R / "weights/sota/rpmnet_seed42/freeze_bundle.pt", map_location="cpu", weights_only=True)
assert frozen["model_name"] == "RPM-Net"
assert frozen["strict_split"] == reference["strict_split"], "split plan differs from reference"
assert frozen["preprocessor"] == reference["preprocessor"], "preprocessor differs from reference"

config = rpm.make_config(reference, R / "data/raw", out)
prepared = StrictTimeDataModule(config).prepare_test_from_frozen(reference)
expected_test = json.loads((R / "results/calibration_strategies/seed_42_audit_metrics.json").read_text())["test_row_ids_sha256"]

model = RPMModel(71, 256, 64, len(frozen["known_classes"])).to(device)
model.load_state_dict(frozen["state_dict"])
model.eval()
print(f"known_test={len(prepared.y_known_test)} unknown_test={len(prepared.y_unknown_names)}", flush=True)
rpm.evaluate_test(model, prepared, frozen, out, expected_test, device)
print("RPM-Net re-evaluation written to", out, flush=True)
