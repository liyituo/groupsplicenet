#!/bin/bash
set -euo pipefail
export PYTHONPATH=/root/autodl-tmp/PGE-ProtoNet/LW4/code:/root/autodl-tmp/PGE-ProtoNet/LW4/ablations
export CUDA_VISIBLE_DEVICES=0
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/PGE-ProtoNet
ABL=$ROOT/LW4/ablations
cd "$ABL"

COMMON=(
  "$PY" -u "$ABL/run_lw4_loss_ablations.py"
  --bundle "$ROOT/LW4/CICIDS2018_A_group_swap/seed_42/freeze_bundle.pt"
  --data-dir "$ROOT/data/raw"
  --split-identity "$ROOT/LW4/baselines/seed_42/split_identity.json"
  --test-identity "$ROOT/LW4/ablations/no_group_swap/seed_42/metrics.json"
  --output-root "$ABL"
  --cache "$ABL/shared_known_seed42_loss_20261107"
)

echo "imports..."
"$PY" -c "import train_group_splice, run_lw4_ablation, group_splice_data, dataset; print('imports_ok')"

if [[ ! -f $ABL/no_prototype_separation/seed_42/metrics.json ]]; then
  echo "Evaluating frozen no_prototype_separation..."
  "${COMMON[@]}" --stage evaluate --variant no_prototype_separation
else
  echo "no_prototype_separation metrics already exist, skip eval"
fi

if [[ -f $ABL/no_compact/seed_42/model_best.pt && ! -f $ABL/no_compact/seed_42/freeze_bundle.pt ]]; then
  echo "Moving incomplete no_compact seed_42 aside"
  mv "$ABL/no_compact/seed_42" "$ABL/no_compact/seed_42_oom_20261108"
fi

if [[ -f $ABL/no_compact/seed_42/metrics.json ]]; then
  echo "no_compact already evaluated, nothing to train"
  exit 0
fi

if [[ ! -f $ABL/no_compact/seed_42/freeze_bundle.pt ]]; then
  echo "Training no_compact sequentially (single GPU worker)..."
  "${COMMON[@]}" --stage train --variant no_compact
fi

echo "Evaluating no_compact..."
"${COMMON[@]}" --stage evaluate --variant no_compact
echo "Both loss ablations finished."
