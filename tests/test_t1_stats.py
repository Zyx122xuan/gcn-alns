"""T1 statistical checks on tiny synthetic observations only. No scheduler calls."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from results.v3_dev import analyze_t1 as s


def artificial_panel():
    return {i: dict(iid=i, n="10", cluster=k, sla=a, group=g)
            for i, k, a, g in zip(("A", "B", "C"), ("x", "x", "y"), s.SLA, s.SOURCES)}


def tiny_records(panel):
    for i, r in panel.items():
        for method in s.METHODS:
            for offset in s.offsets(method):
                job = dict(r, method=method, offset=offset)
                rows = [dict(c=c, budget=10*c, feasible=True, cost=10.,
                             found_cpu=0.25, solution="demo") for c in s.RATES]
                single = dict(model="f2", job=job, rows=rows, deployments={"demo": {}})
                if method in (*s.RA, s.BA):
                    single["r1_rows"] = deepcopy(rows)
                if method in s.RA:
                    single["bonus_row"] = dict(rows[-1], cost=8., found_cpu=25.)
                yield single


def load(tmp_path, panel, records, **overrides):
    path = tmp_path / "fixture.gz"
    with gzip.open(path, "wt", encoding="utf8") as stream:
        for r in records:
            stream.write(json.dumps(r)+"\n")
    audit = dict(jobs=13*len(panel), feasible_rows=66*len(panel), passed=True,
                 panel_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    audit.update(overrides)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit), encoding="utf8")
    return s.read_records(path, audit_path, panel)


def test_registered_scopes():
    p = s.inputs()
    assert [len(sub) for sub in p.values()] == [190, 240, 148]
    assert sum(r["sla"] == "tight" for r in p["decision"].values()) == 60
    seen = p["full"].keys()-p["decision"].keys()
    assert not {p["full"][i]["cluster"] for i in seen} & {
        x["cluster"] for x in p["disjoint"].values()}


def test_cluster_resampling_and_effective_draws():
    panel = artificial_panel()
    interval = s.bootstrap(panel, draws=2000)
    x = interval({"A": 0, "B": 10, "C": 40})
    # A and B always move together. Two copies of the first cluster have mean 5.
    assert x["low"] == 5 and x["high"] == 40
    assert x["point"] == pytest.approx(50/3) and x["clusters"] == 2
    y = interval({"C": 40})
    assert y["point"] == y["low"] == y["high"] == 40
    assert 0 < y["valid_draws"] < 2000
    assert interval({}) is None
    assert s.bootstrap(panel, draws=2000)({"A": 0, "B": 10, "C": 40}) == x


def test_pairing_by_offset_then_instance_and_single_deterministic_run(tmp_path):
    panel = artificial_panel()
    db, audit = load(tmp_path, panel, tiny_records(panel))
    assert audit["rows"] == audit["feasible_rows"] == 198
    # A contributes a single +50% offset. B contributes three -10% offsets.
    # C never contributes a cost. One baseline record per instance must suffice.
    for i, series in {"A": [15, None, None], "B": [9, 9, 9], "C": [None]*3}.items():
        for o, price in zip(s.OFFSETS, series):
            db[s.CAND, i, o, 2.] = price
    x = s.compare(db, panel, s.BA, 2., s.bootstrap(panel, draws=100))
    assert (x["reference_runs"], x["reference_success"]) == (3, 3)
    assert (x["pairs"], x["both"], x["gained"], x["lost"], x["neither"]) == (9, 4, 0, 5, 0)
    assert x["rate"]["point"] == pytest.approx(-500/9)
    assert x["cost"]["point"] == 20 and x["cost"]["instances"] == 2
    db[s.FLOOR, "A", 970, 2.] = None
    x = s.compare(db, panel, s.FLOOR, 2., s.bootstrap(panel, draws=100))
    assert x["gained"] == 1 and x["both"] == 3 and x["cost"]["point"] == -10


def test_gate_bounds_and_absent_pairs():
    panel = {i: {"cluster": "one"} for i in range(50)}
    exact = s.bootstrap(panel, draws=10)({i: -int(i < 3) for i in panel}, rate=True)
    assert exact["low"] == exact["high"] == exact["point"] == -2.

    def pair():
        return dict(rate=dict(low=-1., point=-2.), cost=dict(point=0., high=-.1))
    refs = (s.FLOOR, *s.RA_R1)
    main = {ref:pair() for ref in refs}
    tight = deepcopy(main)
    assert all(s.decide(main, tight, {"passed": True}).values())
    main[s.FLOOR]["rate"]["low"] = -2.
    main[s.RA_R1[0]]["cost"]["high"] = 0.
    tight[s.RA_R1[1]]["cost"] = None
    assert not any(s.decide(main, tight, {"passed": False}).values())
    main[s.RA_R1[0]]["cost"] = None
    assert not s.decide(main, tight, {"passed": True})["T2"]


def test_keep_free_r1_separate(tmp_path):
    panel = artificial_panel()
    db, audit = load(tmp_path, panel, tiny_records(panel))
    for i in panel:
        for o in s.OFFSETS:
            db[s.CAND, i, o, 2.] = 9.
    cohort = s.analyze(db, panel, draws=100)
    all_final = cohort["comparisons"]["all"]["2.0"]
    tight = cohort["comparisons"]["tight"]["2.0"]
    assert all_final[s.RA_R1[0]]["cost"]["point"] == -10
    assert all_final[s.BONUS[0]]["cost"]["point"] == 12.5
    rules = s.decide(all_final, tight, audit)
    assert all(rules.values())
    out = dict(audit=audit, rules=rules, cohorts={k:cohort for k in s.inputs()})
    assert "V3 全部通过" in s.report(out)


@pytest.mark.parametrize("change", ["missing", "duplicated", "wrong_model", "budget", "cost",
                                    "post_cutoff", "unarchived", "bad_bonus", "audit_hash",
                                    "failed_audit", "pilot", "row_count", "audit_model"])
def test_fail_closed(tmp_path, change):
    panel = artificial_panel()
    rows = list(tiny_records(panel))
    kwargs = {}
    if change == "missing":
        rows.pop()
    elif change == "duplicated":
        rows[-1] = rows[0]
    elif change == "wrong_model":
        rows[0]["model"] = "critical_times"
    elif change == "budget":
        rows[0]["rows"][0]["budget"] = 30
    elif change == "cost":
        rows[0]["rows"][0]["cost"] = float("nan")
    elif change == "post_cutoff":
        rows[0]["rows"][0]["found_cpu"] = 1.001
    elif change == "unarchived":
        rows[0]["deployments"] = {}
    elif change == "bad_bonus":
        next(x for x in rows if "bonus_row" in x)["bonus_row"]["cost"] += 8
    else:
        kwargs = {"audit_hash": dict(panel_sha256="x"), "failed_audit": dict(passed=False),
                  "audit_model": dict(model="critical_times"),
                  "pilot": dict(pilot=True), "row_count": dict(feasible_rows=0)}[change]
    with pytest.raises(ValueError):
        load(tmp_path, panel, rows, **kwargs)
