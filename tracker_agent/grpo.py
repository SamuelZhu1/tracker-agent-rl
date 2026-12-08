"""Group-relative policy gradient (GRPO-style) for the multi-turn agent, on CPU.

Each step: pick tasks, play G episodes per task with sampling, score each episode,
and give every action in an episode that episode's advantage (its reward minus the
group mean, divided by the group std). One on-policy update per batch, so the
importance ratio is 1 and no clipping is needed.

--reward sparse: 1 only for an exactly right sheet. A group where every episode
                 failed has zero variance and teaches nothing.
--reward dense:  partial credit per correct sheet cell, minus wrong edits, so a
                 group of failures still ranks better failures above worse ones.

LoRA layers below --train-from-layer are frozen, so backprop stops there.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time

import torch

from .env import Episode, make_task, reward, success
from .policy import load, rollout, seed_all, target_logprobs
from .sft import episode_sequence

TRAIN_SEED = 500_000


def freeze_lower(model, train_from: int) -> int:
    n = 0
    for name, p in model.named_parameters():
        if "lora_" not in name:
            continue
        layer = int(name.split(".layers.")[1].split(".")[0])
        p.requires_grad = layer >= train_from
        n += p.numel() if p.requires_grad else 0
    return n


def policy_loss(tok, model, seqs, batch_tokens: int) -> float:
    """seqs: (ids, labels, advantage), labels = -100 except on the agent's action tokens.
    Accumulates grads (token-mean over the whole batch); returns the loss."""
    total_tokens = sum(sum(t != -100 for t in lab) for _, lab, _ in seqs)
    seqs = sorted(seqs, key=lambda s: len(s[0]))
    batches, cur = [], []
    for s in seqs:
        if cur and (len(cur) + 1) * len(s[0]) > batch_tokens:
            batches.append(cur)
            cur = []
        cur.append(s)
    if cur:
        batches.append(cur)
    loss_sum = 0.0
    model.train()
    for b in batches:
        width = max(len(x) for x, _, _ in b)
        ids = torch.full((len(b), width), tok.pad_token_id)
        lab = torch.full((len(b), width), -100)
        att = torch.zeros((len(b), width), dtype=torch.long)
        w = []
        for j, (x, y, adv) in enumerate(b):
            ids[j, : len(x)] = torch.tensor(x)
            lab[j, : len(y)] = torch.tensor(y)
            att[j, : len(x)] = 1
            w += [adv] * sum(t != -100 for t in y[1:])
        lp = target_logprobs(model, ids, att, lab)
        loss = -(lp * torch.tensor(w)).sum() / total_tokens
        loss.backward()
        loss_sum += loss.item()
    return loss_sum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="SFT adapter to start from")
    ap.add_argument("--reward", choices=["sparse", "dense"], required=True)
    ap.add_argument("--harness", default="compact")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--tasks-per-step", type=int, default=4)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--horizons", default="2,3,4")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--train-from-layer", type=int, default=12)
    ap.add_argument("--batch-tokens", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed_all(args.seed)
    rng = random.Random(args.seed)
    tok, model = load(args.init, trainable=True)
    n_train = freeze_lower(model, args.train_from_layer)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    horizons = [int(h) for h in args.horizons.split(",")]
    logf = open(args.out + ".log.jsonl", "w")
    print(json.dumps({"trainable_params": n_train}), flush=True)
    t_all = time.time()
    for step in range(1, args.steps + 1):
        t0 = time.time()
        tasks = [make_task(TRAIN_SEED + step * 100 + k, n_emails=rng.choice(horizons))
                 for k in range(args.tasks_per_step)]
        eps = [Episode.start(t) for t in tasks for _ in range(args.group)]
        steps = rollout(tok, model, eps, args.harness, sample=True, temperature=args.temperature)
        t_roll = time.time() - t0
        rewards = [reward(ep, args.reward) for ep in eps]
        seqs, flat_groups = [], 0
        for g in range(args.tasks_per_step):
            rs = rewards[g * args.group:(g + 1) * args.group]
            mu, sd = statistics.mean(rs), statistics.pstdev(rs)
            if sd < 1e-6:
                flat_groups += 1
                continue
            for i in range(g * args.group, (g + 1) * args.group):
                adv = (rewards[i] - mu) / (sd + 1e-4)
                if args.harness == "full":  # one sequence per episode, every action is a target
                    ids, labels = episode_sequence(tok, eps[i])
                    seqs.append((ids, labels, adv))
                else:
                    seqs += [(s.prompt_ids + s.action_ids, [-100] * len(s.prompt_ids) + s.action_ids, adv)
                             for s in steps[i]]
        loss = 0.0
        if seqs:
            loss = policy_loss(tok, model, seqs, args.batch_tokens)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad()
        row = {"step": step, "reward_mean": round(statistics.mean(rewards), 3),
               "success": round(sum(map(success, eps)) / len(eps), 3),
               "flat_groups": flat_groups, "groups": args.tasks_per_step,
               "turns": sum(len(s) for s in steps), "loss": round(loss, 4),
               "rollout_sec": round(t_roll, 1), "step_sec": round(time.time() - t0, 1)}
        print(json.dumps(row), flush=True)
        logf.write(json.dumps(row) + "\n")
        logf.flush()
    model.save_pretrained(args.out)
    done = {"done": True, "minutes": round((time.time() - t_all) / 60, 1),
            "peak_rss_gb": round(__import__("resource").getrusage(0).ru_maxrss / 1e6, 2)}
    print(json.dumps(done))
    logf.write(json.dumps(done) + "\n")


if __name__ == "__main__":
    main()
