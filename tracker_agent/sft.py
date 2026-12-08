"""Supervised fine-tuning on expert demonstrations (LoRA, bf16, CPU).

full harness:    one sequence per episode, loss on every assistant turn.
compact harness: one short sequence per turn (the prompt changes every turn),
                 `turns_per_episode` turns sampled from each episode.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch

from .env import Episode, make_task
from .expert import expert_actions
from .harness import full_messages
from .policy import load, prompt_ids, seed_all, target_logprobs


def full_example(tok, task):
    ep = Episode.start(task)
    for a in expert_actions(task):
        ep.step(a)
    return episode_sequence(tok, ep)


def episode_sequence(tok, ep):
    """Whole episode as one chat sequence; labels mark the agent's own actions."""
    msgs = full_messages(ep)
    ids: list[int] = []
    labels: list[int] = []
    # Tokenize message by message so assistant tokens can be marked as targets.
    for i in range(len(msgs)):
        cur = tok.apply_chat_template(msgs[: i + 1], tokenize=True, return_dict=False)
        new = cur[len(ids):]
        is_target = msgs[i]["role"] == "assistant"
        if is_target:
            # the "<|im_start|>assistant\n" header is not a target
            head = len(tok.apply_chat_template(msgs[:i], add_generation_prompt=True, tokenize=True,
                                               return_dict=False)) - len(ids)
            labels += [-100] * head + new[head:]
        else:
            labels += [-100] * len(new)
        ids = cur
    return ids, labels


def compact_examples(tok, task, k: int, rng: random.Random):
    ep = Episode.start(task)
    out = []
    for a in expert_actions(task):
        p = prompt_ids(tok, ep, "compact")
        target = tok.encode(a) + [tok.convert_tokens_to_ids("<|im_end|>")]
        out.append((p + target, [-100] * len(p) + target))
        ep.step(a)
    return rng.sample(out, min(k, len(out)))


def build(tok, harness: str, n_episodes: int, seed: int, turns_per_episode: int):
    rng = random.Random(seed)
    data = []
    for s in range(n_episodes):
        task = make_task(seed * 1_000_000 + s, n_emails=rng.choice([1, 2, 3]))
        if harness == "full":
            data.append(full_example(tok, task))
        else:
            data += compact_examples(tok, task, turns_per_episode, rng)
    rng.shuffle(data)
    return data


def train(tok, model, data, epochs: int, lr: float, batch_tokens: int, log):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    model.train()
    step = 0
    total_steps = None
    for ep in range(epochs):
        batches, cur, cur_len = [], [], 0
        for ex in data:
            if cur and (len(cur) + 1) * max(cur_len, len(ex[0])) > batch_tokens:
                batches.append(cur)
                cur, cur_len = [], 0
            cur.append(ex)
            cur_len = max(cur_len, len(ex[0]))
        if cur:
            batches.append(cur)
        total_steps = total_steps or len(batches) * epochs
        for b in batches:
            width = max(len(x[0]) for x in b)
            ids = torch.full((len(b), width), tok.pad_token_id)
            lab = torch.full((len(b), width), -100)
            att = torch.zeros((len(b), width), dtype=torch.long)
            for j, (x, y) in enumerate(b):
                ids[j, : len(x)] = torch.tensor(x)
                lab[j, : len(y)] = torch.tensor(y)
                att[j, : len(x)] = 1
            for g in opt.param_groups:  # linear warmup then linear decay
                g["lr"] = lr * min(1.0, (step + 1) / 10) * max(0.1, 1 - step / total_steps)
            t = time.time()
            loss = -target_logprobs(model, ids, att, lab).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            log({"step": step, "epoch": ep, "loss": round(loss.item(), 4),
                 "tokens": int(att.sum()), "sec": round(time.time() - t, 2)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", choices=["full", "compact"], required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--turns-per-episode", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-tokens", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(torch.get_num_threads())
    seed_all(args.seed)
    tok, model = load(trainable=True)
    data = build(tok, args.harness, args.episodes, args.seed, args.turns_per_episode)
    n_tok = sum(len(x) for x, _ in data)
    n_tgt = sum(sum(t != -100 for t in y) for _, y in data)
    print(json.dumps({"examples": len(data), "tokens": n_tok, "target_tokens": n_tgt}), flush=True)
    logf = open(args.out + ".log.jsonl", "w")

    def log(row):
        print(json.dumps(row), flush=True)
        logf.write(json.dumps(row) + "\n")
        logf.flush()

    t0 = time.time()
    train(tok, model, data, args.epochs, args.lr, args.batch_tokens, log)
    log({"done": True, "train_minutes": round((time.time() - t0) / 60, 1),
         "peak_rss_gb": round(__import__("resource").getrusage(0).ru_maxrss / 1e6, 2)})
    model.save_pretrained(args.out)


if __name__ == "__main__":
    main()
