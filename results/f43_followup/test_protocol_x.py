"""Lifecycle tests. No planning algorithms, proof search or perturbations on formal inputs."""
from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from results.f43_followup import archive_x, pipeline as pipe, planning as p
from gcnalns.data.instance_builder import instance_to_dict


def test_source_bytes_and_registered_dry_driver():
    for line in (p.HERE / "REFERENCE_SHA256.txt").read_text().splitlines():
        expected, name = line.split()
        assert p.file_hash(p.HERE / name) == expected
    plan, _ = archive_x.completed_plan("dry")
    assert len(plan["jobs"]) == 105
    assert Counter(r["m"] for r in plan["jobs"]) == {20: 75, 0: 30}
    assert p.file_hash(p.HERE / "PREREG_ZH.md") == p.PREREG


def test_margin_changes_only_two_in_memory_fields():
    desc = p.read(p.w.folder("dry") / "lock.json")["cases"][0]
    cfg = p.u.load_f43_config()
    before = instance_to_dict(p.u.load_instance(p.ROOT / desc["path"], cfg))
    for m in (0, 10, 20):
        after = instance_to_dict(p.load(desc, cfg, m))
        assert after == dict(before, deadline=desc["D"] / (1 + m/100),
                            recovery_window=desc["W"] / (1 + m/100))
    assert p.file_hash(p.ROOT / desc["path"]) == desc["sha"]
    with pytest.raises(AssertionError):
        p.load(desc, cfg, 30)


def test_prefix_coverage_and_dry_import():
    inputs, imported, index = archive_x.checked_import("dry")
    evidence = p.read(p.folder("dry") / "prefix.json")
    assert len(inputs) == 15 and len(imported) == index["source_count"] == 75
    assert evidence["iid"] == next(iter(inputs))
    assert {r["method"] for r in evidence["rows"]} == set(p.SCORED) | set(p.u.RA)
    assert all(any(r["counts"].values()) and r["seed"] in (None, 1901) for r in evidence["rows"])


def test_failed_diagnostics_are_not_replayed(monkeypatch):
    def forbidden(*args):
        pytest.fail("failed planning was replayed")
    monkeypatch.setattr(p, "load", forbidden)
    row = dict(iid="dummy", n=50, sla="tight", method=p.SCORED[0], seed=1901,
               feasible=False, cost=None, layout="diagnostic", solution={"placement": {"0": [0]}})
    assert pipe.trial(({"i": 0}, row, {"slow_feasible": True}, 20))["draws"] == []


def test_sample_indices_use_per_method_successes():
    def one(m, method, seed):
        return dict(iid="x", m=m, i=0, method=method, seed=seed, layout="l")
    rows = [one(0, p.SCORED[0], 2101), one(20, p.SCORED[-1], None)]
    records = [(row, dict(s=s, b=b, d=d)) for row in rows for s, b, d in pipe.replay.draws()]
    data = {("x", row["m"], row["method"], row["seed"]): ({"solution": {}}, {}) for row in rows}
    sample, jobs = pipe.sample_tasks(records, data, {"inputs": {"x": {}}})
    assert len(jobs) == len(records) == 72
    assert [r["index"] for r in sample] == pipe.replay.sample_indices(72)
    assert Counter(r["method"] for r in sample) == {p.SCORED[0]: 36, p.SCORED[-1]: 36}


def test_witness_selection_uses_only_verified_minimum():
    rows = [dict(iid="x", method=m, seed=1901, cost=cost, feasible=cost is not None)
            for m, cost in zip(p.SCORED, [4., None, 3., 3., 5.], strict=True)]
    selected = pipe.choose_witnesses(dict(enumerate(rows)), ["x", "missing"])
    assert selected == {"x": rows[2], "missing": None}


def test_registration_guard_without_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "HERE", tmp_path)
    monkeypatch.setattr(p, "ROOT", tmp_path.parent)
    with pytest.raises(SystemExit, match="committed"):
        p.launch("formal", 1)
    assert not list(tmp_path.iterdir())


def test_formal_cardinality_and_no_duplicate_or_m0_search():
    # Immutable inputs and job identities only. No instantiation, scheduling or replay.
    plan = p.specification("formal")
    jobs = plan["jobs"]
    assert len(jobs) == len({(j["iid"], j["m"], j["method"], j["seed"]) for j in jobs}) == 5592
    assert Counter(j["m"] for j in jobs) == {10: 1782, 20: 1782, 0: 2028}
    assert all((j["m"] == 0) == (plan["inputs"][j["iid"]]["kind"] == "small") for j in jobs)
    spec = pipe.processing_spec("formal", plan)
    assert len(spec["robust"]["jobs"]) == 5346
    assert len(spec["proof"]["jobs"]) == 156 and spec["proof_limit_s"] == 3600
    assert len(spec["sample"]["jobs"]) == 500
    assert p.read(p.HERE / "import.json")["source_count"] == 1782
