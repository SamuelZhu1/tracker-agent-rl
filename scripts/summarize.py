"""Print the results table for the README from results/*.json and the RL logs."""
import json
import os

R = "results"
rows = [("SFT, full history", "eval_sft_full.json"), ("SFT, compact memory (3 sampled turns per demo)", "eval_sft_compact.json"),
        ("SFT, compact memory (every turn)", "eval_sft_compact_all.json"),
        ("SFT, compact memory + emails not opened yet (every turn)", "eval_sft_compact_left.json"),
        ("SFT, full history, find takes the role", "eval_sft_full_role.json"),
        ("SFT full + RL, sparse reward", "eval_rl_sparse.json"), ("SFT full + RL, partial-credit reward", "eval_rl_dense.json")]
print("| Model | 1 email | 2 | 3 | 4 | All | Deadline recall (4 emails) | Prompt tokens at end (4 emails) |")
print("|---|---|---|---|---|---|---|---|")
for name, f in rows:
    p = os.path.join(R, f)
    if not os.path.exists(p):
        continue
    r = json.load(open(p))
    h = r["by_horizon"]
    cells = [f"{100 * h[k]['success']:.0f}%" if k in h else "-" for k in ("1", "2", "3", "4")]
    print(f"| {name} | " + " | ".join(cells) + f" | {100 * r['success_all']:.0f}% | "
          f"{100 * h['4']['deadline_recall']:.0f}% | {h['4']['final_prompt_tokens_mean']:.0f} |")
print()
print("Failure labels on failed episodes (all horizons):")
for name, f in rows:
    p = os.path.join(R, f)
    if not os.path.exists(p):
        continue
    r = json.load(open(p))
    tot, fails = {}, 0
    for k, h in r["by_horizon"].items():
        fails += round(h["episodes"] * (1 - h["success"]))
        for lab, n in h["failure_labels"].items():
            tot[lab] = tot.get(lab, 0) + n
    print(f"- {name}: {fails} failed; " + ", ".join(f"{k} {v}" for k, v in sorted(tot.items(), key=lambda x: -x[1])))
print()
for arm in ("sparse", "dense"):
    p = os.path.join(R, f"rl_{arm}_log.jsonl")
    if not os.path.exists(p):
        continue
    steps = [json.loads(l) for l in open(p) if '"step"' in l]
    flat = sum(s["flat_groups"] for s in steps)
    groups = sum(s["groups"] for s in steps)
    mins = [json.loads(l) for l in open(p) if '"done"' in l]
    print(f"- RL {arm}: {len(steps)} steps, {flat} of {groups} groups gave no signal (all 4 samples scored the same)"
          + (f", {mins[0]['minutes']} min, peak {mins[0]['peak_rss_gb']} GB" if mins else ""))
for f in ("memory_full.json", "memory_targets.json"):
    p = os.path.join(R, f)
    if os.path.exists(p):
        print("- memory check:", open(p).read().strip())
