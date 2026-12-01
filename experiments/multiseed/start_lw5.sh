#!/bin/bash
# LW5: LW4 主实验协议，两个新种子并行。不改类别划分，不重跑 seed 42。
set -u
ROOT=/root/autodl-tmp/PGE-ProtoNet
CODE=$ROOT/LW4/code
DATA=$ROOT/data/raw
OUT=$ROOT/LW5
PY=/root/miniconda3/bin/python
mkdir -p "$OUT"
cd "$CODE"
for seed in 43 44; do
  if [[ -f "$OUT/seed_${seed}.pid" ]]; then
    old=$(cat "$OUT/seed_${seed}.pid")
    if [[ -d "/proc/$old" ]]; then
      echo "seed $seed already running pid $old"
      continue
    fi
  fi
  nohup "$PY" -u train_group_splice.py \
    --dataset CICIDS2018 \
    --data-dir "$DATA" \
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
    > "$OUT/seed_${seed}.log" 2>&1 &
  echo $! > "$OUT/seed_${seed}.pid"
  echo "started seed $seed pid $(cat "$OUT/seed_${seed}.pid")"
done
