"""Evaluation that says why an episode failed, not just whether it did.

Every failed episode gets every failure label that applies, read from the final
sheet and the action log:
  missed_email     a job email was never opened
  wrong_row        an edit landed on the other row of a company with two applications
  wrong_status     the right row ended with the wrong status
  missed_deadline  status right, but a deadline the email gave was not recorded (proactive part)
  missing_row      a new application was never added
  touched_other    a row unrelated to any email was changed, or a row was invented
  no_done          the turn budget ran out before `done`
  looping          the same action three times in a row
  bad_format       at least one action the environment could not parse
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import time

import torch

from .env import Episode, make_task, success
from .policy import load, prompt_ids, rollout, seed_all

EVAL_SEED = 900_000


def failure_labels(ep: Episode) -> list[str]:
    labels = []
    task = ep.task
    fin = {(r["company"], r["role"]): r for r in ep.sheet}
    init = {(r["company"], r["role"]): r for r in task.sheet}
    email_companies = set()
    for c in task.cases:
        if c.kind == "noise":
            continue
        email_companies.add(c.company)
        if c.email.eid not in ep.opened:
            labels.append("missed_email")
        if c.kind == "new_app":
            if (c.company, c.role) not in fin:
                labels.append("missing_row")
            continue
        row = fin.get((c.company, c.role))
        if row is None:
            continue
        if c.ambiguous:
            twin = next(r for k, r in fin.items() if k[0] == c.company and k[1] != c.role)
            if twin != init[(twin["company"], twin["role"])]:
                labels.append("wrong_row")
        if row["status"] != c.status:
            labels.append("wrong_status")
        elif (c.deadline or "-") != row["deadline"]:
            labels.append("missed_deadline")
    for k, r in fin.items():
        if k[0] in email_companies:
            continue
        if k not in init or r != init[k]:
            labels.append("touched_other")
    if not ep.finished:
        labels.append("no_done")
    acts = [a for a, _ in ep.turns]
    if any(acts[i] == acts[i + 1] == acts[i + 2] for i in range(len(acts) - 2)):
        labels.append("looping")
    if ep.n_invalid:
        labels.append("bad_format")
    return sorted(set(labels))


def evaluate(tok, model, harness: str, horizons: list[int], n: int, seed: int = EVAL_SEED) -> dict:
    report = {"harness": harness, "by_horizon": {}}
    all_eps = []
    for h in horizons:
        eps = [Episode.start(make_task(seed + 1000 * h + i, n_emails=h)) for i in range(n)]
        t = time.time()
        rollout(tok, model, eps, harness, sample=False)
        prompt_lens = [len(prompt_ids(tok, ep, harness)) for ep in eps]  # context at the end of each episode
        fails = collections.Counter(l for ep in eps if not success(ep) for l in failure_labels(ep))
        need_dl = [(ep, c) for ep in eps for c in ep.task.cases if c.deadline]
        dl_hit = sum(next(r for r in ep.sheet if r["company"] == c.company and r["role"] == c.role)["deadline"]
                     == c.deadline for ep, c in need_dl if any(r["company"] == c.company and r["role"] == c.role
                                                               for r in ep.sheet))
        report["by_horizon"][h] = {
            "episodes": n,
            "success": round(sum(map(success, eps)) / n, 3),
            "mean_turns": round(statistics.mean(len(ep.turns) for ep in eps), 2),
            "invalid_action_rate": round(sum(ep.n_invalid for ep in eps) / sum(len(ep.turns) for ep in eps), 4),
            "deadline_recall": round(dl_hit / max(1, len(need_dl)), 3),
            "final_prompt_tokens_mean": round(statistics.mean(prompt_lens), 1),
            "failure_labels": dict(fails.most_common()),
            "minutes": round((time.time() - t) / 60, 1),
        }
        print(json.dumps({h: report["by_horizon"][h]}), flush=True)
        all_eps += eps
    report["success_all"] = round(sum(map(success, all_eps)) / len(all_eps), 3)
    report["examples"] = [{"seed": ep.task.seed, "success": success(ep), "labels": failure_labels(ep),
                           "actions": [a for a, _ in ep.turns]} for ep in all_eps[:: max(1, len(all_eps) // 12)]]
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir; omit for the base model")
    ap.add_argument("--harness", choices=["full", "compact"], required=True)
    ap.add_argument("--horizons", default="1,2,3,4")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed_all(0)
    tok, model = load(args.adapter)
    rep = evaluate(tok, model, args.harness, [int(h) for h in args.horizons.split(",")], args.n)
    rep["adapter"] = args.adapter
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({"success_all": rep["success_all"]}))


if __name__ == "__main__":
    torch.set_num_threads(torch.get_num_threads())
    main()
