#!/bin/bash
# FX1 stage 1: pure re-evaluation from released freeze bundles (no training).
set -u
FX1=${FX1_ROOT:-/root/autodl-tmp/PGE-ProtoNet/FX1}
R=$FX1/groupsplicenet
PY=/root/miniconda3/bin/python
export PYTHONPATH=$R/src:$R/experiments/ablations
export CUDA_VISIBLE_DEVICES=0
SI=$R/splits/cse_cic_ids2018/split_identity_seed42.json
TI=$R/results/calibration_strategies/seed_42_audit_metrics.json
GSN=$R/weights/groupsplicenet/seed_42/freeze_bundle.pt
OUT=$FX1/repro_results
cd "$R"

# --- general OOD baselines: needs an lw4_root holding the main-model bundle ---
BL=$OUT/baselines
mkdir -p "$BL/lw4_root/CICIDS2018_A_group_swap/seed_42" "$BL/seed_42"
ln -sfn "$GSN" "$BL/lw4_root/CICIDS2018_A_group_swap/seed_42/freeze_bundle.pt"
ln -sfn "$R/weights/baselines/seed_42/freeze_bundle.pt" "$BL/seed_42/freeze_bundle.pt"
nohup $PY -u src/run_lw4_baselines.py --data-dir data/raw \
  --lw4-root "$BL/lw4_root" --output-dir "$BL/seed_42" --seed 42 --device cuda \
  --eval-only > $FX1/logs/baselines.log 2>&1 &
echo $! > $FX1/logs/baselines.pid

# --- inference-time calibration strategies A-D + attribution audit ---
mkdir -p "$OUT/calibration"
nohup $PY -u experiments/calibration/evaluate_lw4_rejection.py \
  --bundle "$GSN" --data-dir data/raw --output-dir "$OUT/calibration/seed_42_audit" \
  --device cuda --batch-size 8192 > $FX1/logs/calibration.log 2>&1 &
echo $! > $FX1/logs/calibration.pid

# --- swap / grouping ablations (eval-only) ---
for v in no_group_swap random_groups; do
  mkdir -p "$OUT/ablations/$v/seed_42"
  nohup $PY -u experiments/ablations/run_lw4_ablation.py --variant $v \
    --bundle "$GSN" --data-dir data/raw --output-dir "$OUT/ablations/$v/seed_42" \
    --split-identity "$SI" --test-identity "$TI" --eval-only \
    > $FX1/logs/abl_$v.log 2>&1 &
  echo $! > $FX1/logs/abl_$v.pid
done

# --- loss ablations: place released bundles then evaluate ---
for v in no_compact no_prototype_separation; do
  mkdir -p "$OUT/ablations/$v/seed_42"
  ln -sfn "$R/weights/ablations/$v/freeze_bundle.pt" "$OUT/ablations/$v/seed_42/freeze_bundle.pt"
  nohup $PY -u experiments/ablations/run_lw4_loss_ablations.py \
    --bundle "$GSN" --data-dir data/raw --split-identity "$SI" --test-identity "$TI" \
    --output-root "$OUT/ablations" --cache "$OUT/ablations/_shared_known_cache" \
    --stage evaluate --variant $v > $FX1/logs/abl_$v.log 2>&1 &
  echo $! > $FX1/logs/abl_$v.pid
done
echo "stage1 launched"
