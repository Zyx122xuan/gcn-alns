"""Synthetic, in-memory T1 cross comparisons and temporary audit fixtures only."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from results.v3_dev import cross_t1 as x


PANEL = {i: dict(iid=i, n="10", cluster=i, sla="tight", group="small") for i in ("A", "B")}


def fixture():
    rows, replay = [], []
    for i, entry in PANEL.items():
        for m in x.METHODS:
            for o in x.stats.OFFSETS:
                # V3 has one missing original and two failures among its five originals.
                ok = (m, i, o) != (x.V3, "A", 972)
                old = (10. if m == x.V3 else 20.) if ok else None
                job = dict(entry, offset=o, method=m)
                record = dict(c=2., budget=20., feasible=ok, cost=old, solution="demo", found_cpu=10.)
                early = [dict(c=c, budget=c*10, feasible=False, cost=None) for c in (0.1, 0.5)]
                rows.append(dict(model=x.OLD, job=job, rows=[*early, record], deployments={"demo": {}}))
                kept = ok and not (m == x.V3 and o == 970)
                price = (12. if m == x.V3 else 15.) if kept else None
                replay.append(dict(iid=i, method=m, offset=o, feasible=kept, cost=price))
    return rows, dict(model=x.OLD, passed=True, jobs=12, rows=36, feasible_rows=11,
                      phase="cross", pilot=False, reassessed=list(reversed(replay)))


def write_fixture(path, rows, audit):
    archive = path / "panel.jsonl.gz"
    with gzip.open(archive, "wt", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row)+"\n")
    audit.setdefault("panel_sha256", hashlib.sha256(archive.read_bytes()).hexdigest())
    (path / "audit.json").write_text(json.dumps(audit), encoding="utf8")


def test_fixed_model_and_fixed_deployment(tmp_path):
    write_fixture(tmp_path, *fixture())
    old, replay, audit = x.read_cross(tmp_path, PANEL)
    assert audit["reassessed"] == 12 and audit["feasible_rows"] == 11
    fresh = {k: (9. if k[0] == x.V3 else 18.) for k in old}
    fresh[x.V3, "B", 972] = None
    prices = {x.OLD: old, x.REPLAY: replay, x.F2: fresh}
    result = x.analyze(prices, PANEL, draws=200)
    assert result["all"] == result["tight"] == result["small"]
    flips = result["all"]["flips"]
    assert flips[x.V3] == dict(runs=6, no_original=1, originals=5, retained=3, lost=2,
                               affected_ids=2, percent_lost=40.)
    assert flips[x.V22]["lost"] == 0
    c = result["all"]["comparisons"]
    assert {k: v["cost"]["point"] for k, v in c.items()} == {
        "methods_old": -50., "methods_f2": -50., "methods_reassessed": -20.,
        "search_v3": -25., "search_floor": 20., "replay_v3": 20., "replay_floor": -25.}
    assert c["search_v3"]["rate"]["point"] == pytest.approx(100/3)
    assert c["search_v3"]["both"] == 2 and c["search_v3"]["gained"] == 3
    assert c["search_v3"]["lost"] == 1 and c["replay_v3"]["lost"] == 2
    report = x.report(dict(cohorts=dict(decision=result, full=result)))
    assert "2/5 (40.00%)" in report


def test_no_original_solutions():
    empty = {(m, i, o): None for i in PANEL for m in x.METHODS for o in x.stats.OFFSETS}
    result = x.analyze({x.OLD: empty, x.REPLAY: empty, x.F2: empty}, PANEL, draws=200)
    assert result["all"]["flips"][x.V3]["percent_lost"] is None
    assert "无可重验解" in x.report(dict(cohorts=dict(decision=result, full=result)))


def test_both_directories_and_output(tmp_path, monkeypatch):
    main, cross, target = (tmp_path / name for name in ("main", "cross", "out"))
    main.mkdir()
    cross.mkdir()
    write_fixture(cross, *fixture())
    records = []
    for i, entry in PANEL.items():
        for m in x.stats.METHODS:
            for o in x.stats.offsets(m):
                rows = [dict(c=c, budget=10*c, feasible=True, cost=8., solution="demo", found_cpu=.5)
                        for c in x.stats.RATES]
                run = dict(model=x.F2, job=dict(entry, method=m, offset=o), rows=rows,
                           deployments={"demo": {}})
                if m in (*x.stats.RA, x.stats.BA):
                    run["r1_rows"] = rows
                if m in x.stats.RA:
                    run["bonus_row"] = rows[-1]
                records.append(run)
    write_fixture(main, records, dict(model=x.F2, passed=True, jobs=26, rows=132, feasible_rows=132,
                                     phase="main", pilot=False))
    monkeypatch.setattr(x.stats, "inputs", lambda: dict(decision=PANEL, full=PANEL))
    monkeypatch.setattr(sys, "argv", ["cross_t1.py", str(main), str(cross), "--out", str(target)])
    x.main()
    data = json.loads((target / "cross_t1.json").read_bytes())
    assert data["cohorts"]["decision"]["all"]["flips"][x.V3]["lost"] == 2
    assert "2/5 (40.00%)" in (target / "CROSS_ZH.md").read_text(encoding="utf8")
    assert "rules" not in data


@pytest.mark.parametrize("change", (
    "wrong_model", "missing", "duplicate", "wrong_panel", "wrong_cutoff", "failed_audit",
    "missing_replay", "duplicate_replay", "no_original", "invalid_cost", "infeasible_cost",
))
def test_cross_rejects_invalid_pairs(tmp_path, change):
    rows, audit = fixture()
    records = audit["reassessed"]
    if change == "wrong_model":
        rows[-1]["model"] = "f2"
    elif change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[-1] = rows[0]
    elif change == "wrong_panel":
        audit["panel_sha256"] = "wrong"
    elif change == "wrong_cutoff":
        rows[-1]["rows"][0]["c"] = 0.5
    elif change == "failed_audit":
        audit["passed"] = False
    elif change == "missing_replay":
        records.pop()
    elif change == "duplicate_replay":
        records[-1] = records[0]
    elif change == "no_original":
        next(r for r in records if (r["method"], r["iid"], r["offset"]) == (x.V3, "A", 972)).update(
            feasible=True, cost=12.)
    elif change == "invalid_cost":
        records[0]["cost"] = float("inf")
    elif change == "infeasible_cost":
        records[-1]["cost"] = 15.
    write_fixture(tmp_path, rows, audit)
    with pytest.raises(ValueError):
        x.read_cross(tmp_path, PANEL)
