"""Runner invariants. No solver calls, resource lookups or formal simulations."""
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from results.f43_formal import run
from results.f43_formal.offline_audit import checkpoints


def test_dry_spec_matches_preregistration_and_shuffle():
    plan = run.specification("dry")
    jobs = [dict(iid=iid, method=m, seed=1901 if m in run.SEARCH else None)
            for iid in plan["inputs"] for m in (*run.SEARCH, *run.u.FIXED)]
    random.Random(20270101).shuffle(jobs)
    assert len(jobs) == 210 and plan["jobs"] == jobs
    assert len(jobs) + sum(j["method"] in run.u.RA for j in jobs) == 240
    assert plan["budgets_cpu_s"] == dict(search=20898, r1_tail=464.4, deterministic=11610)
    assert set(plan["threads"].values()) == {"1"}
    assert plan["rates"] == [.1, .25, .5, 1, 2] and plan["seeds"] == [1901]


def test_formal_blocked_before_reading_any_case(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "HERE", tmp_path)
    monkeypatch.setattr(run, "ROOT", tmp_path)
    for action in (lambda: run.checked_plan("formal"), lambda: run.execute("formal", 0, "abc")):
        with pytest.raises(SystemExit, match="committed PREREGISTERED"):
            action()
    assert not list(tmp_path.iterdir())


def test_committed_guard_checks_actual_bytes(monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    monkeypatch.setattr(run.u, "git", lambda op, *args: "before" if op == "rev-parse" else "after")
    with pytest.raises(SystemExit, match="committed PREREGISTERED"):
        run.committed("formal")


def test_same_trajectory_global_best_tie_and_exact_cutoff():
    row = dict(n=20, feasible=True, cost=3, layout="f", timed_out=False, log=[
        dict(cpu=2.01, cost=9, layout="a"), dict(cpu=5., cost=5, layout="b"),
        dict(cpu=6., cost=8, layout="c"), dict(cpu=8., cost=5, layout="d"),
        dict(cpu=20., cost=4, layout="e"), dict(cpu=40., cost=3, layout="f")])
    table = checkpoints(row)
    assert list(table) == ["0.1", "0.25", "0.5", "1", "2"]
    assert [e["layout"] for e in table.values()] == [None, "b", "b", "e", "f"]
    assert [e["cost"] for e in table.values()] == [None, 5, 5, 4, 3]
    row.update(feasible=False, cost=None, timed_out=True)
    assert not any(e["feasible"] for e in checkpoints(row).values())


@pytest.mark.parametrize("prior_crash", [False, True])
def test_two_crashes_keep_both_ra_rows_and_never_give_extra_attempts(monkeypatch, tmp_path, prior_crash):
    monkeypatch.setattr(run, "HERE", tmp_path)
    out = tmp_path / "dry"
    (out / "raw").mkdir(parents=True)
    desc = dict(iid="dev", n=20, size="small", family="test", sla="tight")
    plan = dict(panel="dry", inputs={"dev": desc}, jobs=[dict(iid="dev", method="RA-MOMA-F50",
                                                             seed=1901)], code={})
    manifest = out / "manifest.json"
    manifest.write_text(json.dumps(plan))
    digest = run.file_hash(manifest)
    calls = []
    def fake(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1, stderr=b"crash", stdout=b"")
    monkeypatch.setattr(run.subprocess, "run", fake)
    monkeypatch.setattr(run, "versions", lambda panel: {})
    if prior_crash:
        (out / "crashes").mkdir()
        (out / "crashes/0000-1.txt").write_text("prior attempt")
    run.supervise(plan, 0, digest)
    assert len(calls) == 2 - int(prior_crash) and calls[0] == calls[-1]
    assert len(list((out / "crashes").glob("*.txt"))) == 2
    item = run.read_job(0, plan, digest)
    assert item["crashed"] and len(item["rows"]) == 2
    assert [r["method"] for r in item["rows"]] == ["RA-MOMA-F50", "RA-MOMA-F50+R1"]
    for row in item["rows"]:
        assert not row["feasible"] and row["cost"] is None and row["cpu_s"] is None
        assert all(c["cost"] is None for c in checkpoints(row).values())
