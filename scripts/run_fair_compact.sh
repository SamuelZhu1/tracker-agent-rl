#!/bin/sh
# Equal-data harness comparison: compact SFT on every turn of the same 160 demonstration episodes.
set -x
export HF_HUB_OFFLINE=1 PYTHONPATH=.
PY=${PY:-python}
$PY -m tracker_agent.sft --harness compact --episodes 160 --turns-per-episode 99 --epochs 1 --lr 3e-4 --batch-tokens 2048 --out runs/sft_compact_all > runs/sft_compact_all.out 2>&1
cp runs/sft_compact_all.log.jsonl results/sft_compact_all_log.jsonl
$PY -m tracker_agent.evaluate --adapter runs/sft_compact_all --harness compact --n 30 --out results/eval_sft_compact_all.json > runs/eval_sft_compact_all.out 2>&1
echo FAIR_DONE
