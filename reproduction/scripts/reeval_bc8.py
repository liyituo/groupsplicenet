"""Re-run BC8 cross-domain transfer (InSDN + CICIDS2017) from released frozen weights, outputs into FX1."""
import os, sys
from pathlib import Path

R = Path(os.environ.get("GSN_REPO", "/root/autodl-tmp/PGE-ProtoNet/FX1/groupsplicenet"))
FX1 = R.parent
sys.path.insert(0, str(R / "experiments/transfer"))
sys.path.insert(0, str(R / "src"))

import run_bc8 as B

B.OUT_DIR = FX1 / "repro_results/transfer"
B.GSN_BUNDLE = R / "weights/groupsplicenet/seed_42/freeze_bundle.pt"
B.BASE_BUNDLE = R / "weights/baselines/seed_42/freeze_bundle.pt"
B.RPM_BUNDLE = R / "weights/sota/rpmnet_seed42/freeze_bundle.pt"
B.CADE_BUNDLE = R / "weights/sota/cade_seed42_cae250/freeze_bundle.pt"
B.OUT_DIR.mkdir(parents=True, exist_ok=True)
print("BC8 output ->", B.OUT_DIR, flush=True)
B.main()