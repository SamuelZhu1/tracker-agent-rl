"""Small-model policy: Qwen2.5-0.5B-Instruct with a LoRA adapter, run in bfloat16 on CPU.

Rollouts are batched across episodes: every live episode gets one action per
round, so the CPU always works on a full batch instead of one prompt at a time.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .env import Episode
from .harness import messages

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_ACTION_TOKENS = 28


@dataclass
class Step:
    """One agent turn, kept for the policy-gradient update."""
    prompt_ids: list[int]
    action_ids: list[int]


def load(adapter: str | None = None, trainable: bool = False, lora_r: int = 16):
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    from peft import LoraConfig, PeftModel, get_peft_model

    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif trainable:
        cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0,
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
    return tok, model


def prompt_ids(tok, ep: Episode, harness: str) -> list[int]:
    return tok.apply_chat_template(messages(ep, harness), add_generation_prompt=True, tokenize=True,
                                   return_dict=False)


@torch.no_grad()
def act(tok, model, prompts: list[list[int]], sample: bool, temperature: float = 1.0,
        batch_size: int = 16) -> list[list[int]]:
    """Generate one action (token ids, cut at the first newline / end token) per prompt."""
    model.eval()
    out: list[list[int]] = []
    nl = set(tok.encode("\n")) | {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        width = max(len(p) for p in chunk)
        ids = torch.full((len(chunk), width), tok.pad_token_id)
        mask = torch.zeros_like(ids)
        for j, p in enumerate(chunk):
            ids[j, width - len(p):] = torch.tensor(p)
            mask[j, width - len(p):] = 1
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_ACTION_TOKENS,
                             do_sample=sample, temperature=temperature if sample else None,
                             top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        for row in gen[:, width:].tolist():
            cut = []
            for t in row:
                cut.append(t)
                if t in nl:
                    break
            out.append(cut)
    return out


def rollout(tok, model, episodes: list[Episode], harness: str, sample: bool,
            temperature: float = 1.0) -> list[list[Step]]:
    """Play all episodes to the end. Returns each episode's steps."""
    steps: list[list[Step]] = [[] for _ in episodes]
    live = list(range(len(episodes)))
    while live:
        ps = [prompt_ids(tok, episodes[i], harness) for i in live]
        acts = act(tok, model, ps, sample, temperature)
        for i, p, a in zip(live, ps, acts):
            text = tok.decode(a, skip_special_tokens=True)
            episodes[i].step(text)
            steps[i].append(Step(p, a))
        live = [i for i in live if not episodes[i].done]
    return steps


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _body_and_head(model):
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return m.model, m.lm_head


def target_logprobs(model, ids: torch.Tensor, att: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Log-probs of the label tokens only (labels == -100 are skipped).

    Runs lm_head on the target positions alone: with a 152k-token vocabulary, full
    logits for a 4k-token batch would need several GB on their own.
    """
    body, head = _body_and_head(model)
    hidden = body(input_ids=ids, attention_mask=att).last_hidden_state  # (B, T, H)
    pred_h = hidden[:, :-1]
    tgt = labels[:, 1:]
    sel = tgt != -100
    logits = head(pred_h[sel]).float()  # (N, V)
    return torch.log_softmax(logits, -1).gather(1, tgt[sel].unsqueeze(1)).squeeze(1)
