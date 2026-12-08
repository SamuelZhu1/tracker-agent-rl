"""Peak memory of one LoRA training step: full-vocabulary logits vs lm_head on target tokens only.

Run each mode in a fresh process:  python scripts/memory_check.py full|targets
"""
import json
import resource
import sys
import time

import torch

from tracker_agent.env import make_task
from tracker_agent.policy import load, target_logprobs
from tracker_agent.sft import full_example

mode = sys.argv[1]
tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 3072
tok, model = load(trainable=True)
ex = [full_example(tok, make_task(77_000 + i, n_emails=3)) for i in range(64)]
batch, n = [], 0
for x, y in ex:  # fill one batch up to the token budget, as sft.py does
    if (len(batch) + 1) * max([len(x)] + [len(b[0]) for b in batch]) > tokens:
        break
    batch.append((x, y))
width = max(len(x) for x, _ in batch)
ids = torch.full((len(batch), width), tok.pad_token_id)
lab = torch.full((len(batch), width), -100)
att = torch.zeros((len(batch), width), dtype=torch.long)
for j, (x, y) in enumerate(batch):
    ids[j, : len(x)] = torch.tensor(x)
    lab[j, : len(y)] = torch.tensor(y)
    att[j, : len(x)] = 1
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t = time.time()
if mode == "full":
    loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
else:
    loss = -target_logprobs(model, ids, att, lab).mean()
loss.backward()
print(json.dumps({"mode": mode, "batch_seqs": len(batch), "batch_tokens": int(att.sum()),
                  "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
                  "rss_before_step_gb": round(base / 1e6, 2), "step_sec": round(time.time() - t, 1)}))
