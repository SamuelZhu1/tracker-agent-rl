#!/bin/sh
# Compact memory card that also lists the emails not opened yet. Same data and settings as
# sft_compact_all (every turn of the same 160 demonstrations).
set -x
export HF_HUB_OFFLINE=1 PYTHONPATH=. TRACKER_CARD=left
PY=${PY:-python}
$PY -m tracker_agent.sft --harness compact --episodes 160 --turns-per-episode 99 --epochs 1 --lr 3e-4 --batch-tokens 2048 --out runs/sft_compact_left > runs/sft_compact_left.out 2>&1
cp runs/sft_compact_left.log.jsonl results/sft_compact_left_log.jsonl
$PY -m tracker_agent.evaluate --adapter runs/sft_compact_left --harness compact --n 30 --out results/eval_sft_compact_left.json > runs/eval_sft_compact_left.out 2>&1
echo LEFT_DONE
