"""Re-run BC8 EFC transfer leg from the released frozen EFC bundle, merging into the FX1 BC8 metrics."""
import os, sys
from pathlib import Path

R = Path(os.environ.get("GSN_REPO", "/root/autodl-tmp/PGE-ProtoNet/FX1/groupsplicenet"))
FX1 = R.parent
sys.path.insert(0, str(R / "experiments/transfer"))
sys.path.insert(0, str(R / "experiments/sota/efc"))
sys.path.insert(0, str(R / "src"))

import run_bc8_efc as BE

BE.OUT_DIR = FX1 / "repro_results/transfer"
BE.BC8_JSON = BE.OUT_DIR / "bc8_metrics.json"
BE.GSN_BUNDLE = R / "weights/groupsplicenet/seed_42/freeze_bundle.pt"
BE.EFC_BUNDLE = R / "weights/sota/efc_seed42_frozen/freeze_bundle.pkl"
if not BE.BC8_JSON.is_file():
    raise SystemExit("run reeval_bc8.py first: bc8_metrics.json is missing")
print("BC8-EFC output ->", BE.OUT_DIR, flush=True)
BE.main()