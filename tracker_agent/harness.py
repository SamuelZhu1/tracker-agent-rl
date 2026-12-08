"""How an episode is turned into model input.

Two harnesses:
  full:    every past action and observation, as a multi-turn chat.
  compact: one message with a memory card (inbox listing, the email being worked on,
           edits made so far) plus only the last few steps. Its length stays flat
           as the episode gets longer.
"""
from __future__ import annotations

import os

from .env import ACTION_HELP, Episode

SYSTEM = (
    "You keep Samuel's internship application tracker sheet up to date. "
    "Sheet columns: company | role | status | deadline. "
    "Reply with exactly one action per turn. Actions: " + ACTION_HELP
)
INSTRUCTION = "Update my tracker for the new emails in my inbox."
RECENT = 3
# "left": the memory card also lists the emails not opened yet, so the model does not have to
# work out from the inbox and the opened list what is still to do. Set by TRACKER_CARD.
CARD = os.environ.get("TRACKER_CARD", "v1")


def full_messages(ep: Episode) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": INSTRUCTION}]
    for action, obs in ep.turns:
        msgs.append({"role": "assistant", "content": action})
        msgs.append({"role": "user", "content": obs})
    return msgs


def memory_card(ep: Episode) -> str:
    inbox = next((obs for a, obs in ep.turns if a == "inbox"), None)
    current = None
    for a, obs in reversed(ep.turns):
        if a.startswith("open ") and not obs.startswith("error"):
            current = obs
            break
    edits = [obs[4:] for a, obs in ep.turns if obs.startswith("ok:")]
    lines = [INSTRUCTION]
    lines.append("Inbox: " + (inbox.replace("\n", " ; ") if inbox else "(not listed yet)"))
    lines.append("Opened emails: " + (", ".join(map(str, ep.opened)) or "none"))
    if CARD == "left" and inbox:
        left = [str(e.eid) for e in ep.task.emails if e.eid not in ep.opened]
        lines.append("Not opened yet: " + (", ".join(left) or "none"))
    lines.append("Current email: " + (current or "none"))
    lines.append("Edits so far: " + ("; ".join(edits) if edits else "none"))
    recent = ep.turns[-RECENT:]
    if recent:
        lines.append("Last steps:")
        for a, obs in recent:
            lines.append(f"> {a}\n{obs}")
    return "\n".join(lines)


def compact_messages(ep: Episode) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": memory_card(ep)}]


def messages(ep: Episode, harness: str) -> list[dict]:
    if harness == "full":
        return full_messages(ep)
    if harness == "compact":
        return compact_messages(ep)
    raise ValueError(harness)
