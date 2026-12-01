#!/bin/bash
set -u
ROOT=/root/autodl-tmp/PGE-ProtoNet
CODE=$ROOT/LW4/code
OUT=$ROOT/LW5
PY=/root/miniconda3/bin/python
cd "$CODE"
for seed in 43 44; do
  nohup "$PY" -u train_group_splice.py \
    --dataset CICIDS2018 \
    --data-dir "$ROOT/data/raw" \
    --output-dir "$OUT" \
    --protocol A \
    --split-strategy group \
    --group-key time \
    --group-time-bin-seconds 30 \
    --seeds "$seed" \
    --epochs 30 \
    --patience 8 \
    --batch-size 512 \
    --device cuda \
    --resume \
    >> "$OUT/seed_${seed}.log" 2>&1 &
  echo $! > "$OUT/seed_${seed}.resume.pid"
  echo "resume seed $seed pid $(cat "$OUT/seed_${seed}.resume.pid")"
done
