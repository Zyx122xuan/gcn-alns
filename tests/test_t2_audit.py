"""Synthetic T2 audit checks. They neither read a development panel nor start a solver."""
from copy import deepcopy
import gzip
import json
from types import SimpleNamespace

import pytest

from results.v3_dev import run_t1
from results.v3_dev.ablation import audit as a
from gcnalns.algorithms.base import topo_node_order
from gcnalns.core.dag import compute_structural
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.data.links import get_factory


def example(method="Full", missing=False):
    _, cfg = run_t1.configs("main")
    tasks = {i: Task(i, 100.) for i in range(4)}
    nodes = {k: Node(k, 10., 20., 20., 0., 0., 0., 1.+k, "cloud", f"d{k}") for k in range(4)}
    inst = Instance("micro", Workflow("tiny", tasks, [], {}), Continuum(nodes=nodes, links={}),
                    deadline=1000., recovery_window=1000.)
    compute_structural(inst.workflow, inst.continuum, cfg, get_factory(inst, cfg))
    job = dict(method=method, n="4", iid=inst.iid, offset=973, path="unused")
    elapsed = 4. if method == "no_restart" else 8.
    r = dict(job=job, model="f2", n=4, cpu=elapsed, wall=elapsed, job_cpu=elapsed+.2,
             deployments={}, rounds=[])
    seed = method not in ("passive_only", "no_seed")
    events = []

    def log(t, backups):
        if missing:
            return
        sol = Solution(placement={i: ([0, 2] if i < backups else [0]) for i in tasks},
                       mode={i: i < backups for i in tasks})
        sol.order = topo_node_order(inst, sol, cfg)
        price = a.verify_final(inst, sol, cfg)["cost"]
        events.append((t, None, price, sol))

    if seed:
        log(.2, 4)
        prune = method != "no_r1" and not missing
        if prune:
            log(1., 3)
        counts = dict.fromkeys(a.COUNTERS, 0)
        counts["r1_started"] = int(prune)
        r["rounds"].append(dict(k=1, mode="ba_heft", seed=973, start=0., end=1.,
                                events=len(events), iterations=0, hits=0, misses=2,
                                r1=[int(prune)]*2, switches=a.controls(method), counters=counts))
    log(elapsed, 0)
    c = dict.fromkeys(a.COUNTERS, 0)
    c.update(quick=13, estimated=13 if method == "no_exact" else 0,
             pooled=7, positive=3, penalized=0 if method == "no_feedback" else 3,
             violated=int(method != "no_guide"), few=int(method != "no_few"),
             joint=int(method != "no_joint"), promote=int(method != "no_guide"),
             steps=10, pool_simulations=6, inner_restarts=int(method != "no_restart"))
    r["rounds"].append(dict(k=1+int(seed), mode="search", seed=973, start=float(seed), end=elapsed,
                            events=int(not missing), iterations=10, hits=0, misses=1, r1=[0, 0],
                            switches=a.controls(method), counters=c))
    r["history"] = run_t1.trace(events)
    r["rows"] = [run_t1.pick(events, rate, rate*4, r["deployments"]) for rate in a.RATES]
    return a.parse(json.dumps(r)), inst, cfg


@pytest.mark.parametrize("method", a.METHODS)
@pytest.mark.parametrize("missing", (True, False))
def test_all_methods_verified(method, missing, monkeypatch):
    r, inst, cfg = example(method, missing)
    calls = []
    verify = a.verify_final

    def wrapper(inst, sol, cfg):
        calls.append(a.deployment(sol))
        return verify(inst, sol, cfg)

    monkeypatch.setattr(a, "verify_final", wrapper)
    counts, counters = a.audit_record(r, inst, cfg)
    assert counts["jobs"] == 1 and counts["rows"] == 3 and counters["steps"] == 10
    assert counts["feasible_rows"] == sum(x["feasible"] for x in r["rows"])
    assert counts["deployments"] == len(calls) == len(set(calls)) == len(r["deployments"])
    assert r["rows"][-1]["feasible"] is not missing
    if not missing:
        assert r["rows"][-1]["found_cpu"] == r["cpu"]


@pytest.mark.parametrize("method,field,altered", [
    ("Full", "model", "first_start"), ("no_r1", "r1", True), ("no_seed", "seed", True),
    ("no_restart", "inner_limit", 2), ("no_restart", "restart", True),
    ("no_guide", "guide", True), ("no_feedback", "feedback", 0),
    ("no_exact", "exact", True), ("no_joint", "joint", True),
    ("no_few", "few", True), ("passive_only", "m_max", 2), ("passive_only", "seed", True),
])
def test_switch_mismatch(method, field, altered):
    r, inst, cfg = example(method)
    r["rounds"][-1]["switches"][field] = altered
    with pytest.raises(ValueError, match="switches"):
        a.audit_record(r, inst, cfg)


@pytest.mark.parametrize("method,field,altered", [
    ("Full", "penalized", 1), ("no_r1", "r1_started", 1),
    ("no_restart", "inner_restarts", 1), ("no_feedback", "penalized", 3),
    ("no_guide", "violated", 1), ("no_guide", "promote", 1), ("Full", "steps", 7),
    ("no_exact", "estimated", 10), ("no_joint", "joint", 1), ("no_few", "few", 1),
    ("Full", "joint_rejections", 2), ("Full", "positive", 9), ("Full", "quick", True),
])
def test_actual_counter_mismatch(method, field, altered):
    r, inst, cfg = example(method)
    r["rounds"][-1]["counters"][field] = altered
    with pytest.raises(ValueError):
        a.audit_record(r, inst, cfg)


@pytest.mark.parametrize("where,key,value", [
    (("rows", 0), "cost", 1.), (("rows", 0), "active", 1), (("rows", 0), "found_cpu", .401),
    (("rows", 0), "feasible", False), (("rows", 0), "budget", .399),
    (("history", 1), 0, 8.1), (("history", 1), 0, .1), (("history", 1), 1, 1e8),
    (("rounds", 0), "events", 0), (("rounds", 0), "mode", "search"),
    (("rounds", 1), "seed", 974), (("rounds", 1), "start", .8),
    (("rounds", 1), "end", 8.1), (("rounds", 0), "r1", [1, 0]),
    (("job",), "offset", 970), ((), "job_cpu", 7.), ((), "model", "first_start"),
    ((), "cpu", 7.5), ((), "bonus_row", {}), ((), "rows", []),
])
def test_reject_altered_evidence(where, key, value):
    r, inst, cfg = example()
    target = r
    for step in where:
        target = target[step]
    target[key] = value
    with pytest.raises(ValueError):
        a.audit_record(r, inst, cfg)


def test_passive_only_rejects_real_backup():
    r, inst, cfg = example("passive_only")
    alt, _, _ = example("Full")
    row = r["rows"][-1]
    src = alt["rows"][0]
    digest = src["solution"]
    row.update(cost=src["cost"], solution=digest, active=src["active"])
    r["deployments"] = {digest:alt["deployments"][digest]}
    r["history"][0][1:] = [row["cost"], digest]
    with pytest.raises(ValueError, match="passive_only backup"):
        a.audit_record(r, inst, cfg)


def test_replay_rejects_synchronized_price_tampering_and_changed_order():
    r, inst, cfg = example()
    r["history"][-1][1] = r["rows"][-1]["cost"] = 1.
    with pytest.raises(ValueError, match="replayed price"):
        a.audit_record(r, inst, cfg)
    old = r["rows"][-1]["solution"]
    data = r["deployments"].pop(old)
    data["order"]["0"].reverse()
    new = a.deployment(a.restore(data))
    r["deployments"][new] = data
    r["history"][-1][2] = r["rows"][-1]["solution"] = new
    with pytest.raises(ValueError, match="node order"):
        a.audit_record(r, inst, cfg)


def test_cutoff_unfinished_step_and_early_stop():
    r, inst, cfg = example()
    r["rounds"][-1]["iterations"] -= 1
    a.audit_record(r, inst, cfg)
    r["cpu"] = r["rounds"][-1]["end"] = 7.999
    r["history"][-1][0] = r["rows"][-1]["found_cpu"] = 7.999
    with pytest.raises(ValueError, match="early termination"):
        a.audit_record(r, inst, cfg)


def test_disabled_restart_fails_on_second_search():
    r, inst, cfg = example("no_restart")
    extra = deepcopy(r["rounds"][-1])
    extra.update(k=3, seed=a.round_seed(inst.iid, 973, 2), start=4., events=0)
    r["rounds"].append(extra)
    with pytest.raises(ValueError, match="outer restart disabled"):
        a.audit_record(r, inst, cfg)


def test_compressed_coverage(tmp_path):
    r, _, _ = example()
    path = tmp_path / "panel.gz"
    for n in (0, 1, 2):
        with gzip.open(path, "wt") as f:
            f.write((json.dumps(r)+"\n")*n)
        if n == 1:
            assert list(a.records(path, [r["job"]])) == [r]
        else:
            with pytest.raises(ValueError):
                list(a.records(path, [r["job"]]))
    for invalid in ('{"x":1,"x":2}', '{"x":NaN}'):
        with pytest.raises(ValueError):
            a.parse(invalid)


def test_complete_pilot_and_reaudit(tmp_path, monkeypatch):
    from results.v3_dev.ablation import run
    r, inst, _ = example()
    jobs = [dict(r["job"], iid=str(i), path=str(i)) for i in range(26)]
    panel = tmp_path/"panel.jsonl.gz"
    with gzip.open(panel, "wt") as f:
        for j in reversed(jobs):
            f.write(json.dumps(dict(r, job=j))+"\n")
    origin = dict(head="a"*40, files={"synthetic": "f"*40})
    meta = dict(model="f2", pilot=True, provenance=origin, jobs=26, workers=2,
                methods=a.METHODS, offsets=a.OFFSETS, rates=a.RATES,
                job_cpu_hours=26*r["job_cpu"]/3600, panel_sha256=a.file_hash(panel),
                wall_seconds=9., started_utc="2026-01-01T00:00:00+00:00",
                finished_utc="2026-01-01T00:00:09+00:00")
    (tmp_path/"execution.json").write_text(json.dumps(meta))

    class Sequential:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        imap_unordered = staticmethod(map)

    def load(path, cfg):
        inst.iid = str(int(path.name))
        return inst

    monkeypatch.setattr(a.mp, "get_context", lambda _: SimpleNamespace(Pool=lambda _: Sequential()))
    monkeypatch.setattr(a, "load_instance", load)
    monkeypatch.setattr(a, "expected_jobs", lambda pilot: jobs if pilot else [])
    monkeypatch.setattr(run, "provenance", lambda sha: dict(origin, head=sha))
    monkeypatch.setattr(a.sys, "argv", ["audit.py", str(tmp_path), "--workers", "2"])
    a.main()
    a.main()
    report = a.parse((tmp_path/"audit.json").read_bytes())
    assert report["passed"] and report["pilot"] and report["jobs"] == 26
    assert report["rows"] == report["feasible_rows"] == 78
    assert report["counters"]["Full"]["steps"] == 260
    panel.write_bytes(b"mismatched payload")
    with pytest.raises(ValueError, match="panel checksum"):
        a.main()
