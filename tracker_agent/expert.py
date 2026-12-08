"""Scripted expert that knows the answer. Used only to write SFT demonstrations."""
from __future__ import annotations

from . import env
from .env import Task


def expert_actions(task: Task) -> list[str]:
    acts = ["inbox"]
    rows = list(task.sheet)
    next_id = len(rows) + 1
    for case in sorted(task.cases, key=lambda c: c.email.eid):
        acts.append(f"open {case.email.eid}")
        if case.kind == "noise":
            continue
        if case.kind != "new_app" and env.TOOLS == "role":
            acts.append(f"find {case.company} | {case.role}")
        else:
            acts.append(f"find {case.company}")
        if case.kind == "new_app":
            acts.append(f"add {case.company} | {case.role} | applied")
            next_id += 1
            continue
        row = next(r for r in rows if r["company"] == case.company and r["role"] == case.role)
        acts.append(f"set {row['id']} status {case.status}")
        if case.deadline:
            acts.append(f"set {row['id']} deadline {case.deadline}")
    acts.append("done")
    return acts
