# Job Application Email Agent

A half-billion-parameter model trained to keep my internship application tracker in sync with my inbox, over many tool calls, on a 4-core CPU with no GPU.

My co-op application tracker used to send every recruiting email to an API and still left me fixing rows by hand: one company with two applications, an interview email that only names the role, a deadline buried in the last sentence. Doing that right takes several steps per email. I wanted a small model that runs on my own machine to do the whole update, and to find out what it takes to make a small model reliable over a long multi-turn task.

## What is in here

| Part | File | What it does |
|---|---|---|
| Environment | `tracker_agent/env.py` | Generates an inbox and a tracker sheet with a known correct final sheet. Tools: `inbox`, `open`, `find`, `set`, `add`, `done`. Scores episodes exactly. `TRACKER_TOOLS=role` makes `find` take the role as well as the company. |
| Harnesses | `tracker_agent/harness.py` | `full`: the whole chat history. `compact`: one message with a memory card (inbox list, the email being worked on, edits so far) plus the last 3 steps. `TRACKER_CARD=left` adds the emails not opened yet to the card. |
| Policy | `tracker_agent/policy.py` | Qwen2.5-0.5B-Instruct + LoRA in bfloat16 on CPU. Rollouts are batched across episodes. Log-probs are computed only on the action tokens. |
| SFT | `tracker_agent/sft.py` | LoRA fine-tuning on scripted demonstrations of 1 to 3 emails. |
| RL | `tracker_agent/grpo.py` | Group-relative policy gradient: 4 tasks x 4 sampled episodes per step, each action gets its episode's advantage. `--reward sparse` (all or nothing) or `--reward dense` (partial credit per sheet cell). |
| Eval | `tracker_agent/evaluate.py` | Greedy rollouts on held-out tasks with 1 to 4 emails. Success rate, deadline recall, prompt length, and a label for why each failed episode failed. |

```
task generator ──> Episode (tools + scorer) <──> harness (full | compact) <──> Qwen2.5-0.5B + LoRA
                                                                                   │
                         SFT on demonstrations ──> GRPO (sparse | dense reward) ──┘──> evaluate (success + failure labels)
```

## The task

The instruction is always the same: "Update my tracker for the new emails in my inbox." The agent has to:

- open each email and skip the ones that aren't about applications,
- find the right row, including when one company has two applications and only the role in the email tells them apart,
- set the new status (applied, oa, interview, rejected, offer),
- add a row for an application the sheet doesn't have yet,
- record the deadline an email gives ("book a slot by Dec 11"). Nobody asks for this. The only hint is that older rows carry deadlines. This is the proactive part, and it is scored on its own.

An episode succeeds only if the final sheet matches the target exactly and the agent said `done`.

## Results

All numbers come from running the scripts in this repo on a 4-core Intel Xeon (2.1 GHz, AMX bf16), 15 GB RAM, no GPU. Raw outputs are in `results/`.

| Model | 1 email | 2 | 3 | 4 | All | Deadline recall (4 emails) | Prompt tokens at end (4 emails) |
|---|---|---|---|---|---|---|---|
| SFT, full history | 87% | 63% | 57% | 40% | 62% | 78% | 692 |
| SFT, compact memory (3 sampled turns per demo) | 60% | 23% | 7% | 3% | 23% | 29% | 306 |
| SFT, compact memory (every turn) | 90% | 80% | 50% | 0% | 55% | 58% | 332 |
| SFT, compact memory + emails not opened yet (every turn) | 100% | 100% | 100% | 93% | 98% | 99% | 353 |
| SFT, full history, find takes the role | 100% | 80% | 77% | 73% | 82% | 92% | 690 |
| SFT full + RL, sparse reward | 87% | 67% | 60% | 40% | 63% | 81% | 705 |
| SFT full + RL, partial-credit reward | 90% | 67% | 60% | 47% | 66% | 82% | 705 |

Failure labels on failed episodes (all horizons):
- SFT, full history: 46 failed; wrong_status 41, wrong_row 38, missing_row 5, missed_email 4, touched_other 1, missed_deadline 1, bad_format 1
- SFT, compact memory (3 sampled turns per demo): 92 failed; wrong_status 73, missed_email 69, wrong_row 25, missing_row 17, bad_format 13, no_done 10, touched_other 8, missed_deadline 1
- SFT, compact memory (every turn): 54 failed; wrong_status 49, missed_email 38, wrong_row 31, missing_row 8, missed_deadline 1
- SFT, compact memory + emails not opened yet (every turn): 2 failed; wrong_row 2, wrong_status 2
- SFT, full history, find takes the role: 21 failed; wrong_status 13, missed_deadline 6, missed_email 5, bad_format 3, missing_row 3, wrong_row 2
- SFT full + RL, sparse reward: 44 failed; wrong_status 42, wrong_row 40, missing_row 3, bad_format 3, missed_email 2, touched_other 1, looping 1, no_done 1
- SFT full + RL, partial-credit reward: 41 failed; wrong_status 40, wrong_row 38, bad_format 2, missed_email 2, missing_row 2

- RL sparse: 12 steps, 31 of 48 groups gave no signal (all 4 samples scored the same), 27.5 min, peak 6.48 GB
- RL dense: 12 steps, 18 of 48 groups gave no signal (all 4 samples scored the same), 36.3 min, peak 6.99 GB
- memory check: {"mode": "full", "batch_seqs": 2, "batch_tokens": 1075, "peak_rss_gb": 6.15, "rss_before_step_gb": 0.88, "step_sec": 9.6}
- memory check: {"mode": "targets", "batch_seqs": 2, "batch_tokens": 1075, "peak_rss_gb": 4.45, "rss_before_step_gb": 0.88, "step_sec": 6.7}

What the numbers say:

- **Tool design beat RL.** After SFT, 38 of 46 failures were edits on the wrong row of a company with two applications. Neither RL reward fixed that. Letting `find` take the role (same demonstrations, same SFT) cut wrong-row failures to 2 and lifted overall success from 62% to 82%.
- **State in the prompt beat history.** The compact card on equal data won at 1 and 2 emails but quit after 3 emails on every 4-email task (one step past the longest demonstration). Adding the list of emails not opened yet fixed that: 98% overall and 93% at 4 emails, with about half the prompt tokens of full history.
- **Partial credit gives RL something to learn from.** With an all-or-nothing reward, 31 of 48 sample groups scored the same on every sample and carried no gradient; partial credit cut that to 18. The success change after 12 CPU steps is within noise.
- **Training memory.** Computing the 152k-token output layer only at positions that carry a loss cut one step's peak memory 28% and its time 30%.

## Run it

```
pip install -r requirements.txt
python -m pytest -q                       # environment tests, no model needed
python -m tracker_agent.sft --harness compact --episodes 160 --turns-per-episode 3 --epochs 1 --lr 3e-4 --out runs/sft_compact
python -m tracker_agent.evaluate --adapter runs/sft_compact --harness compact --out results/eval_sft_compact.json
python -m tracker_agent.sft --harness full --episodes 160 --epochs 1 --lr 3e-4 --out runs/sft_full
python -m tracker_agent.grpo --init runs/sft_full --harness full --reward dense --steps 12 --batch-tokens 2048 --out runs/rl_dense
sh scripts/run_fair_compact.sh   # compact harness on the same data as full
sh scripts/run_role_find.sh      # find takes the role
sh scripts/run_card_left.sh      # memory card lists unopened emails
python scripts/summarize.py      # the table above
```

## Limits

- The emails come from templates. A real inbox is messier, so these success rates are an upper bound for the same model on real mail.
- RL ran for a small number of steps because every step runs on a CPU. Its success gains (2 to 3 episodes out of 120) are within noise; the drop in tasks with no learning signal is the solid RL result. Each run is one seed.
- Demonstrations go up to 3 emails and evaluation goes to 4, so the 4-email column tests one step past the training length.
- The deadline format is fixed ("Dec 11"), so the proactive skill tested here is noticing the deadline, not parsing every date format.
