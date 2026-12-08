#!/bin/sh
# Tool fix for the main failure (wrong row when a company has two applications):
# find takes the role from the email. Same 160 demonstrations, same SFT settings as sft_full.
set -x
export HF_HUB_OFFLINE=1 PYTHONPATH=. TRACKER_TOOLS=role
PY=${PY:-python}
$PY -m tracker_agent.sft --harness full --episodes 160 --epochs 1 --lr 3e-4 --out runs/sft_full_role > runs/sft_full_role.out 2>&1
cp runs/sft_full_role.log.jsonl results/sft_full_role_log.jsonl
$PY -m tracker_agent.evaluate --adapter runs/sft_full_role --harness full --n 30 --out results/eval_sft_full_role.json > runs/eval_sft_full_role.out 2>&1
echo ROLE_DONE
