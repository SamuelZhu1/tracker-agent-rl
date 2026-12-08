"""Text environment: an inbox of new emails and a job application tracker sheet.

The agent gets one instruction ("update my tracker for the new emails") and acts
one tool call per turn. The episode ends on `done` or when the turn budget runs out.
The target sheet is computed by the generator, so every episode is checkable.
"""
from __future__ import annotations

import copy
import os
import random
import re
from dataclasses import dataclass, field

COMPANIES = [
    ("Shopify", "shopify.com"), ("Qualcomm", "qualcomm.com"), ("AMD", "amd.com"),
    ("Tenstorrent", "tenstorrent.com"), ("Micron", "micron.com"), ("Nvidia", "nvidia.com"),
    ("Arista", "arista.com"), ("Intel", "intel.com"), ("Ciena", "ciena.com"),
    ("Wealthsimple", "wealthsimple.com"), ("Ecobee", "ecobee.com"), ("Clio", "clio.com"),
    ("Skydio", "skydio.com"), ("Rivian", "rivian.com"), ("Trimble", "trimble.com"),
    ("Sierra Wireless", "sierrawireless.com"), ("Kinaxis", "kinaxis.com"), ("Ford", "ford.com"),
    ("Cisco", "cisco.com"), ("Lockheed Martin", "lmco.com"), ("SAP", "sap.com"),
    ("Broadcom", "broadcom.com"), ("Marvell", "marvell.com"), ("Synopsys", "synopsys.com"),
    ("Cadence", "cadence.com"), ("Samsung", "samsung.com"), ("Roblox", "roblox.com"),
    ("Atlassian", "atlassian.com"), ("Bosch", "bosch.com"), ("Garmin", "garmin.com"),
]
ROLES = [
    "Firmware Intern", "Embedded Software Intern", "Software Engineer Intern",
    "GPU Compiler Intern", "Systems Software Intern", "Validation Intern",
    "Backend Intern", "ML Research Intern", "Driver Development Intern", "Data Engineering Intern",
]
MONTH_DAYS = [f"Dec {d}" for d in range(9, 32)] + [f"Jan {d}" for d in range(2, 20)]
STATUSES = ["applied", "oa", "interview", "rejected", "offer"]
FIELDS = ["company", "role", "status", "deadline"]

NOISE = [
    ("UBC Engineering Co-op", "news@ubc.ca", "December co-op newsletter",
     "Reminder: work term reports are due soon. Have a restful break."),
    ("Amazon", "orders@amazon.ca", "Your order has shipped",
     "Your USB-C cable is on its way and arrives Tuesday."),
    ("LinkedIn", "jobs@linkedin.com", "12 new jobs for you",
     "Companies like Shopify and AMD are hiring interns near you."),
    ("UBC Sailbot", "team@ubcsailbot.org", "Pool test this Saturday",
     "We are testing the wingsail at the aquatic centre at 10 am."),
    ("Steam", "noreply@steampowered.com", "Winter sale starts now", "Up to 80% off thousands of games."),
]


@dataclass
class Email:
    eid: int
    sender: str
    subject: str
    body: str


@dataclass
class EmailCase:
    """One email plus what it should do to the sheet."""
    kind: str  # oa, interview, rejected, offer, new_app, noise
    email: Email
    company: str | None = None
    role: str | None = None
    status: str | None = None
    deadline: str | None = None
    ambiguous: bool = False  # company has two rows; role decides which one


@dataclass
class Task:
    seed: int
    emails: list[Email]
    cases: list[EmailCase]
    sheet: list[dict]  # initial rows, each has id + FIELDS
    target: list[dict]  # expected rows after processing

    @property
    def n_job_emails(self) -> int:
        return sum(c.kind != "noise" for c in self.cases)


def _email_text(kind: str, company: str, role: str, deadline: str | None, rng: random.Random):
    if kind == "oa":
        subj = rng.choice([f"{company} online assessment", "Next step: coding assessment", "Your assessment invitation"])
        body = (f"Hi Samuel, thank you for applying to the {role} role at {company}. "
                f"Please complete the online assessment by {deadline}.")
    elif kind == "interview":
        subj = rng.choice([f"Interview invitation - {company}", "Let's set up a chat", "Interview request"])
        body = (f"Hi Samuel, the team would like to interview you for the {role} position. "
                f"Please book a time slot by {deadline}. - {company} Talent")
    elif kind == "rejected":
        subj = rng.choice([f"Update on your {company} application", "Your application", "Thank you for your interest"])
        body = (f"Hi Samuel, thank you for your interest in the {role} position at {company}. "
                "We have decided to move forward with other candidates.")
    elif kind == "offer":
        subj = rng.choice([f"Offer from {company}", "Congratulations!", "Your internship offer"])
        body = (f"Hi Samuel, we are excited to offer you the {role} position at {company}. "
                f"Please reply by {deadline} to accept.")
    elif kind == "new_app":
        subj = rng.choice(["Application received", f"Thanks for applying to {company}", "We got your application"])
        body = f"Hi Samuel, we received your application for the {role} role at {company}. We will be in touch."
    else:
        raise ValueError(kind)
    return subj, body


def make_task(seed: int, n_emails: int, p_noise: float = 0.35) -> Task:
    """Build a task with n_emails job emails (plus maybe one unrelated email)."""
    rng = random.Random(seed)
    companies = rng.sample(COMPANIES, 6 + n_emails)
    sheet: list[dict] = []
    next_id = 1

    def add_row(company, role, status, deadline="-"):
        nonlocal next_id
        sheet.append({"id": next_id, "company": company, "role": role, "status": status, "deadline": deadline})
        next_id += 1
        return sheet[-1]

    # Background rows the agent must not touch; some already carry deadlines,
    # which is the only hint that the user tracks deadlines.
    for name, _ in companies[n_emails:]:
        st = rng.choice(STATUSES)
        dl = rng.choice(MONTH_DAYS) if st in ("oa", "interview", "offer") else "-"
        add_row(name, rng.choice(ROLES), st, dl)

    cases: list[EmailCase] = []
    for name, domain in companies[:n_emails]:
        kind = rng.choices(["oa", "interview", "rejected", "offer", "new_app"], [3, 3, 3, 1, 2])[0]
        role = rng.choice(ROLES)
        ambiguous = False
        if kind != "new_app":
            prev = {"oa": "applied", "interview": rng.choice(["applied", "oa"]),
                    "rejected": rng.choice(["applied", "oa", "interview"]), "offer": "interview"}[kind]
            if rng.random() < 0.35:  # second application at the same company
                other = rng.choice([r for r in ROLES if r != role])
                add_row(name, other, rng.choice(["applied", "oa"]))
                ambiguous = True
            add_row(name, role, prev)
        deadline = rng.choice(MONTH_DAYS) if kind in ("oa", "interview", "offer") else None
        subj, body = _email_text(kind, name, role, deadline, rng)
        sender = rng.choice(["recruiting", "talent", "careers", "no-reply"]) + "@" + domain
        cases.append(EmailCase(kind, Email(0, sender, subj, body), name, role,
                               "applied" if kind == "new_app" else kind, deadline, ambiguous))
    if rng.random() < p_noise:
        n = rng.choice(NOISE)
        cases.append(EmailCase("noise", Email(0, n[1], n[2], n[3])))
    rng.shuffle(cases)
    rng.shuffle(sheet)
    for i, r in enumerate(sheet, 1):
        r["id"] = i
    for i, c in enumerate(cases, 1):
        c.email.eid = i
    emails = [c.email for c in cases]

    target = copy.deepcopy(sheet)
    for c in cases:
        if c.kind == "noise":
            continue
        if c.kind == "new_app":
            target.append({"id": len(target) + 1, "company": c.company, "role": c.role,
                           "status": "applied", "deadline": "-"})
            continue
        row = next(r for r in target if r["company"] == c.company and r["role"] == c.role)
        row["status"] = c.status
        row["deadline"] = c.deadline or "-"
    return Task(seed, emails, cases, sheet, target)


# ---------------------------------------------------------------- the episode

# Tool set. "v1": find takes a company only. "role": find also takes the role from the
# email ("find <company> | <role>"), so a company with two applications returns one row.
# Chosen by the TRACKER_TOOLS environment variable so every earlier run stays reproducible.
TOOLS = os.environ.get("TRACKER_TOOLS", "v1")
_FIND_HELP = "find <company> | <role>" if TOOLS == "role" else "find <company>"
ACTION_HELP = (
    "inbox | open <email id> | " + _FIND_HELP + " | set <row id> status <applied|oa|interview|rejected|offer> | "
    "set <row id> deadline <Mon D or -> | add <company> | <role> | <status> | done"
)


def render_rows(rows: list[dict]) -> str:
    if not rows:
        return "no rows"
    return "\n".join(f"row {r['id']}: {r['company']} | {r['role']} | {r['status']} | deadline {r['deadline']}" for r in rows)


@dataclass
class Episode:
    task: Task
    max_turns: int
    sheet: list[dict] = field(default_factory=list)
    turns: list[tuple[str, str]] = field(default_factory=list)  # (action, observation)
    opened: list[int] = field(default_factory=list)
    finished: bool = False
    n_invalid: int = 0

    @classmethod
    def start(cls, task: Task, max_turns: int | None = None) -> "Episode":
        mt = max_turns if max_turns is not None else 4 + 4 * len(task.emails)
        return cls(task, mt, copy.deepcopy(task.sheet))

    @property
    def done(self) -> bool:
        return self.finished or len(self.turns) >= self.max_turns

    def step(self, action: str) -> str:
        action = action.strip().split("\n")[0].strip()
        obs = self._apply(action)
        self.turns.append((action, obs))
        return obs

    def _apply(self, a: str) -> str:
        if a == "done":
            self.finished = True
            return "episode finished"
        if a == "inbox":
            return "\n".join(f"email {e.eid}: from {e.sender} | {e.subject}" for e in self.task.emails)
        m = re.fullmatch(r"open (\d+)", a)
        if m:
            eid = int(m.group(1))
            e = next((e for e in self.task.emails if e.eid == eid), None)
            if e is None:
                return self._bad(f"no email {eid}")
            if eid not in self.opened:
                self.opened.append(eid)
            return f"email {eid} from {e.sender}: {e.body}"
        m = re.fullmatch(r"find (.+)", a)
        if m:
            q, _, role_q = (x.strip().lower() for x in m.group(1).partition("|"))
            return render_rows([r for r in self.sheet if q in r["company"].lower()
                                and (not role_q or role_q in r["role"].lower())])
        m = re.fullmatch(r"set (\d+) (status|deadline) (.+)", a)
        if m:
            rid, fld, val = int(m.group(1)), m.group(2), m.group(3).strip()
            row = next((r for r in self.sheet if r["id"] == rid), None)
            if row is None:
                return self._bad(f"no row {rid}")
            if fld == "status" and val not in STATUSES:
                return self._bad(f"unknown status {val}")
            if fld == "deadline" and val != "-" and not re.fullmatch(r"(Dec|Jan) \d{1,2}", val):
                return self._bad(f"bad deadline {val}")
            row[fld] = val
            return f"ok: row {rid} {fld} = {val}"
        m = re.fullmatch(r"add (.+?) \| (.+?) \| (\S+)", a)
        if m:
            company, role, st = (x.strip() for x in m.groups())
            if st not in STATUSES:
                return self._bad(f"unknown status {st}")
            self.sheet.append({"id": len(self.sheet) + 1, "company": company, "role": role,
                               "status": st, "deadline": "-"})
            return f"ok: added row {len(self.sheet)}"
        return self._bad("unknown action. Actions: " + ACTION_HELP)

    def _bad(self, msg: str) -> str:
        self.n_invalid += 1
        return "error: " + msg


# ---------------------------------------------------------------- scoring

def _key(r: dict) -> tuple:
    return (r["company"].lower(), r["role"].lower())


def cell_diff(sheet: list[dict], target: list[dict], initial: list[dict]):
    """Return (required, correct, wrong) cell counts.

    required: cells the target changes or adds relative to the initial sheet.
    correct:  required cells the final sheet has right.
    wrong:    cells the final sheet changed that it should not have (incl. extra rows).
    """
    init = {_key(r): r for r in initial}
    tgt = {_key(r): r for r in target}
    fin = {_key(r): r for r in sheet}
    required = correct = wrong = 0
    for k, tr in tgt.items():
        ir = init.get(k)
        fr = fin.get(k)
        for f in ("status", "deadline"):
            if ir is None or ir[f] != tr[f]:
                required += 1
                if fr is not None and fr[f] == tr[f]:
                    correct += 1
            elif fr is None or fr[f] != tr[f]:
                wrong += 1
    for k in fin:
        if k not in tgt:
            wrong += 2  # an invented row
    return required, correct, wrong


def success(ep: Episode) -> bool:
    req, cor, wr = cell_diff(ep.sheet, ep.task.target, ep.task.sheet)
    return cor == req and wr == 0 and ep.finished


def reward(ep: Episode, kind: str) -> float:
    """sparse: 1 only if the sheet is exactly right and the agent said done.
    dense: share of required cells right, minus 0.25 per wrong cell, 1.0 on success."""
    if success(ep):
        return 1.0
    if kind == "sparse":
        return 0.0
    req, cor, wr = cell_diff(ep.sheet, ep.task.target, ep.task.sheet)
    return max(0.0, min(0.9, cor / max(req, 1) - 0.25 * wr))
