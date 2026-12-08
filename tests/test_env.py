from tracker_agent.env import Episode, make_task, reward, success, cell_diff
from tracker_agent.expert import expert_actions
from tracker_agent.harness import messages


def run(task, actions):
    ep = Episode.start(task)
    for a in actions:
        if ep.done:
            break
        ep.step(a)
    return ep


def test_expert_solves_every_task():
    for seed in range(300):
        task = make_task(seed, n_emails=1 + seed % 4)
        ep = run(task, expert_actions(task))
        assert success(ep), seed
        assert reward(ep, "sparse") == 1.0 and reward(ep, "dense") == 1.0


def test_doing_nothing_scores_zero():
    task = make_task(7, n_emails=3)
    ep = run(task, ["done"])
    assert not success(ep)
    assert reward(ep, "sparse") == 0.0
    assert reward(ep, "dense") == 0.0


def test_partial_credit_is_between_zero_and_one():
    task = make_task(11, n_emails=3)
    acts = expert_actions(task)
    ep = run(task, acts[: len(acts) // 2] + ["done"])
    req, cor, wr = cell_diff(ep.sheet, task.target, task.sheet)
    assert 0 < cor < req
    assert reward(ep, "sparse") == 0.0
    assert 0 < reward(ep, "dense") < 1


def test_wrong_edit_is_penalised():
    task = make_task(3, n_emails=2)
    acts = expert_actions(task)
    untouched = next(r for r in task.sheet if r == next(t for t in task.target if t["id"] == r["id"]))
    ep = run(task, acts[:-1] + [f"set {untouched['id']} status offer", "done"])
    assert not success(ep)
    assert reward(ep, "dense") < 0.9


def test_bad_actions_are_reported_not_crashing():
    task = make_task(5, n_emails=1)
    ep = Episode.start(task)
    for a in ["hello", "open 99", "set 1 status hired", "set 1 deadline tomorrow", "set 99 status oa"]:
        assert ep.step(a).startswith("error")
    assert ep.n_invalid == 5


def test_compact_prompt_stays_short():
    task = make_task(9, n_emails=4)
    ep = Episode.start(task)
    for a in expert_actions(task)[:-1]:
        ep.step(a)
    full = sum(len(m["content"]) for m in messages(ep, "full"))
    compact = sum(len(m["content"]) for m in messages(ep, "compact"))
    assert compact < full


def test_find_with_role_returns_one_row():
    from tracker_agent.env import Episode, make_task
    for seed in range(200):
        task = make_task(seed, 4)
        amb = [c for c in task.cases if getattr(c, "ambiguous", False)]
        if amb:
            break
    c = amb[0]
    ep = Episode.start(task)
    both = ep.step(f"find {c.company}")
    one = ep.step(f"find {c.company} | {c.role}")
    assert both.count("row ") == 2 and one.count("row ") == 1 and c.role in one


def test_expert_solves_tasks_with_role_tools(monkeypatch):
    from tracker_agent import env, expert
    monkeypatch.setattr(env, "TOOLS", "role")
    for seed in range(50):
        task = env.make_task(seed, 1 + seed % 4)
        ep = env.Episode.start(task)
        for a in expert.expert_actions(task):
            ep.step(a)
        assert env.success(ep)
