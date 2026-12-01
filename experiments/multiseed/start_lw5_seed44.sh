#!/bin/bash
set -u
ROOT=/root/autodl-tmp/PGE-ProtoNet
cd "$ROOT/LW4/code"
nohup /root/miniconda3/bin/python -u train_group_splice.py \
  --dataset CICIDS2018 \
  --data-dir "$ROOT/data/raw" \
  --output-dir "$ROOT/LW5" \
  --protocol A \
  --split-strategy group \
  --group-key time \
  --group-time-bin-seconds 30 \
  --seeds 44 \
  --epochs 30 \
  --patience 8 \
  --batch-size 512 \
  --device cuda \
  --resume \
  >> "$ROOT/LW5/seed_44.log" 2>&1 &
echo $! > "$ROOT/LW5/seed_44.resume2.pid"
echo "resume seed 44 pid $(cat "$ROOT/LW5/seed_44.resume2.pid")"
