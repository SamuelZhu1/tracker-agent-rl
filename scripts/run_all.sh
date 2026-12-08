#!/bin/sh
# Everything after SFT, in order. Each stage writes into results/.
set -x
export HF_HUB_OFFLINE=1
PY=${PY:-python}
export PYTHONPATH=.
$PY -m tracker_agent.evaluate --adapter runs/sft_compact --harness compact --n 30 --out results/eval_sft_compact.json > runs/eval_sft_compact.out 2>&1
$PY -m tracker_agent.evaluate --adapter runs/sft_full --harness full --n 30 --out results/eval_sft_full.json > runs/eval_sft_full.out 2>&1
$PY scripts/memory_check.py full 1536 > results/memory_full.json 2> runs/memory_full.err
$PY scripts/memory_check.py targets 1536 > results/memory_targets.json 2> runs/memory_targets.err
$PY -m tracker_agent.grpo --init runs/sft_full --harness full --reward dense --steps 12 --batch-tokens 2048 --out runs/rl_dense > runs/rl_dense.out 2>&1
$PY -m tracker_agent.grpo --init runs/sft_full --harness full --reward sparse --steps 12 --batch-tokens 2048 --out runs/rl_sparse > runs/rl_sparse.out 2>&1
cp runs/rl_dense.log.jsonl results/rl_dense_log.jsonl; cp runs/rl_sparse.log.jsonl results/rl_sparse_log.jsonl
$PY -m tracker_agent.evaluate --adapter runs/rl_dense --harness full --n 30 --out results/eval_rl_dense.json > runs/eval_rl_dense.out 2>&1
$PY -m tracker_agent.evaluate --adapter runs/rl_sparse --harness full --n 30 --out results/eval_rl_sparse.json > runs/eval_rl_sparse.out 2>&1
echo ALL_DONE
