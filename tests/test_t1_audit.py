"""Synthetic T1 journal tests. No panel, solver or persisted instance is used."""
import gzip
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from results.v3_dev import audit_t1 as a
from results.v3_dev import run_t1 as run
from gcnalns.algorithms.base import topo_node_order
from gcnalns.core.dag import compute_structural
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.data.links import get_factory


def example(method, phase="main", *, missing=False):
    _, cfg = run.configs(phase)
    tasks = {i: Task(i, 100.) for i in range(4)}
    nodes = {k: Node(k, 10., 20., 20., 0., 0., 0., 1.+k, "cloud", f"d{k}")
             for k in range(4)}
    wf = Workflow("micro", tasks, [], {})
    inst = Instance("micro", wf, Continuum(nodes=nodes, links={}),
                    deadline=1000., recovery_window=1000.)
    compute_structural(wf, inst.continuum, cfg, get_factory(inst, cfg))
    job = dict(method=method, n="4", iid="micro", offset=970, path="unused")
    archive = {}
    record = dict(job=job, model=a.MODELS[phase], n=4, cpu=8., wall=8., job_cpu=10.,
                  deployments=archive)

    def event(t, deleted):
        sol = Solution(placement={i: [0] if i < deleted else [0, 2] for i in tasks},
                       mode={i: i >= deleted for i in tasks})
        sol.order = topo_node_order(inst, sol, cfg)
        price = (a.verify_f2 if phase == "main" else a.verify_old)(inst, sol, cfg)["cost"]
        return t, None, price, sol

    events = [] if missing else [event(.2, 0), event(7.5, 1)]
    record["history"] = run.trace(events)

    def rows(source):
        return [run.pick(source, c, c*4, archive) for c in a.RATES]

    record["rows"] = rows(events[:1] if method == a.BA else events)
    if method in a.RA:
        record.update(evaluations=20, generation=1, r1_rows=[], r1_history=[], r1_stats=[])
        for i, (c, t) in enumerate(zip([.1, .5, 2., 2.], [.38, 1.91, 7.4, 8.2])):
            free = i == 3
            branch = [] if missing else [events[int(free)], event(t, 1+int(free))]
            record["r1_history"].append(run.trace(branch))
            record["r1_stats"].append(dict(cpu=0. if missing else .25, trials=int(not missing),
                                           complete=not missing))
            result = run.pick(branch, c, c*4, archive, free=free)
            if free:
                record["bonus_row"] = result
            else:
                record["r1_rows"].append(result)
    else:
        record["rounds"] = [dict(k=1, mode="ba_heft", seed=970, start=0., end=8.,
                                events=len(events), iterations=0, hits=0, misses=2,
                                r1=[1, 1] if events else [0, 0])]
        if method == a.BA:
            record["r1_rows"] = rows(events)
    return a.parse(json.dumps(record)), inst, cfg


@pytest.mark.parametrize("method,rows", [("V3", 3), ("V2.2-floor", 3), ("BA-HEFT", 6),
                                         ("RA-MOMA-F50", 7), ("RA-MOMA-F150", 7)])
@pytest.mark.parametrize("missing", [False, True])
def test_replay_uses_distinct_selected_deployments(method, rows, missing, monkeypatch):
    record, inst, cfg = example(method, missing=missing)
    original = a.verify_f2
    calls = []

    def replay(*args):
        calls.append(a.deployment(args[1]))
        return original(*args)

    monkeypatch.setattr(a, "verify_f2", replay)
    counts, old = a.audit_record(record, inst, cfg)
    assert len(calls) == len(set(calls)) == counts["deployments"] == len(record["deployments"])
    assert counts["rows"] == rows and counts["feasible_rows"] == (0 if missing else rows)
    assert old is None
    if method in a.RA and not missing:
        assert counts["r1_pairs_replayed"] == 4
        assert record["bonus_row"]["found_cpu"] > record["bonus_row"]["budget"]


@pytest.mark.parametrize("missing", [True, False])
def test_cross_preserves_failed_and_replays_old_winner(missing):
    r, inst, cfg = example("V3", "cross", missing=missing)
    counts, old = a.audit_record(r, inst, cfg)
    cost = None
    if not missing:
        sol = a.restore(r["deployments"][r["rows"][-1]["solution"]])
        cost = a.verify_f2(inst, sol, a.with_f2(cfg))["cost"]
    assert counts["rows"] == 3
    assert old == dict(iid="micro", method="V3", offset=970, feasible=not missing, cost=cost)


def test_cross_off_sla_does_not_count_price(monkeypatch):
    def off_sla(inst, sol, cfg, *, allow_infeasible):
        assert allow_infeasible and cfg.get("recovery.model") == "f2"
        return dict(cost=10., feasible=False)
    monkeypatch.setattr(a, "verify_f2", off_sla)
    _, old = a.audit_record(*example("V2.2-floor", "cross"))
    assert old["cost"] is None and old["feasible"] is False


def test_inclusive_limit_stable_ties_and_later_round():
    r, inst, cfg = example("V3")
    r["history"].append([7.5, *r["history"][0][1:]])
    r["rounds"][0]["end"] = 7.5
    r["rounds"].append(dict(k=2, mode="search", seed=970, start=7.5, end=8.,
                            events=1, hits=0, misses=1, iterations=0, r1=[0, 0]))
    a.audit_record(r, inst, cfg)
    first = [.2, 100., "a"*64]
    assert a.best([first, [.2, 100., "b"*64], [.201, 99., "c"*64]], .2) is first
    r["rounds"][1]["seed"] = 0
    with pytest.raises(ValueError, match="round metadata"):
        a.audit_record(r, inst, cfg)


@pytest.mark.parametrize("where,key,value", [
    (("rows", 0), "cost", 1.), (("rows", 0), "active", 1),
    (("rows", 0), "feasible", False), (("rows", 0), "budget", .399),
    (("history", 1), 0, 8.1), (("history", 1), 0, .19),
    (("r1_history", 0, 1), 0, .35), (("r1_history", 0, 1), 0, .401),
    (("r1_history", 2, 0), 0, 7.5), (("r1_stats", 3), "cpu", .001),
    (("r1_stats", 0), "trials", 0), ((), "job_cpu", 8.), ((), "model", "first_start"),
])
def test_reject_altered_evidence(where, key, value):
    r, inst, cfg = example("RA-MOMA-F150")
    target = r
    for step in where:
        target = target[step]
    target[key] = value
    with pytest.raises(ValueError):
        a.audit_record(r, inst, cfg)


def test_reject_fake_price_even_if_journal_agrees_and_contradictory_order():
    r, inst, cfg = example("V3")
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


def test_compressed_journal_coverage(tmp_path):
    r, _, _ = example("BA-HEFT")
    path = tmp_path / "journal.gz"
    jobs = [deepcopy(r["job"])]
    for repeats in (0, 1, 2):
        with gzip.open(path, "wt") as f:
            f.write((json.dumps(r)+"\n")*repeats)
        if repeats == 1:
            assert list(a.records(path, "main", jobs)) == [("main", r)]
        else:
            with pytest.raises(ValueError):
                list(a.records(path, "main", jobs))
    for invalid in ('{"x":1,"x":2}', '{"x":NaN}'):
        with pytest.raises(ValueError):
            a.parse(invalid)


def test_pilot_manifest_round_trip_and_checksum(tmp_path, monkeypatch):
    r, inst, _ = example("V3", "cross")
    jobs = [dict(r["job"], offset=i) for i in range(27)]
    panel = tmp_path / "panel.jsonl.gz"
    with gzip.open(panel, "wt") as f:
        for job in reversed(jobs[:26]):
            r["rounds"][0]["seed"] = job["offset"]
            f.write(json.dumps(dict(r, job=job))+"\n")
    origin = dict(head="a"*40, files={"synthetic": "b"*40})
    meta = dict(phase="cross", model="first_start", pilot=True, provenance=origin, jobs=26,
                workers=2, job_cpu_hours=26*r["job_cpu"]/3600, panel_sha256=a.file_hash(panel))
    (tmp_path/"execution.json").write_text(json.dumps(meta))

    class Sequential:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        imap_unordered = staticmethod(map)

    monkeypatch.setattr(a.mp, "get_context", lambda _: SimpleNamespace(Pool=lambda _: Sequential()))
    monkeypatch.setattr(a, "load_instance", lambda *_: inst)
    monkeypatch.setattr(run, "provenance", lambda sha: dict(origin, head=sha))
    monkeypatch.setattr(run, "make_jobs", lambda _: jobs)
    monkeypatch.setattr(a.sys, "argv", ["audit_t1.py", str(tmp_path), "--workers", "2"])
    a.main()
    a.main()  # Compare an existing report in place.
    report = a.parse((tmp_path/"audit.json").read_bytes())
    assert report["passed"] and report["pilot"] and report["rows"] == report["feasible_rows"] == 78
    assert [item["offset"] for item in report["reassessed"]] == list(range(26))
    panel.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="panel checksum"):
        a.main()
