"""T2 tests on synthetic prices and timings only. No search or archived observations."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from results.v3_dev.ablation import analyze as s


def panel():
    return {i: dict(iid=i, n="10", cluster=k, sla=a, group=g)
            for i, k, a, g in zip(("A", "B", "C"), ("x", "x", "y"), s.SLA, s.SOURCES)}


def records():
    for i, row in panel().items():
        for method in s.METHODS:
            for o in s.OFFSETS:
                t = .75 if method == "no_restart" else 20.
                cost = {"no_seed": 20., "passive_only": 25., "no_few": 8.}.get(method, 10.)
                rows = [dict(c=c, budget=c*10, feasible=True, solution="s", cost=cost,
                             found_cpu=.25) for c in s.RATES]
                yield dict(job=dict(row, method=method, offset=o), n=10, cpu=t, job_cpu=t+.5,
                           rows=rows, model="f2", deployments={"s": {}})


def save(folder, batch, *, audit=None, execution=None):
    path = folder/"panel.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf8") as f:
        for job in batch:
            f.write(json.dumps(job)+"\n")
    meta = dict(pilot=False, model="f2", jobs=90, panel_sha256=s.sha(path))
    status = dict(meta, rows=270, passed=True, feasible_rows=270, head="a"*40)
    info = dict(meta, job_cpu_hours=sum(j["job_cpu"] for j in batch)/3600,
                provenance=dict(head="a"*40))
    for name, data, changes in (("audit", status, audit), ("execution", info, execution)):
        data.update(changes or {})
        (folder/(name+".json")).write_text(json.dumps(data), encoding="utf8")


def test_frozen_design():
    sets = s.inputs()
    assert tuple(map(len, (sets["full"],sets["decision"],sets["disjoint"]))) == (240,190,148)
    assert (len(s.METHODS),s.OFFSETS,s.RATES,s.DRAWS,s.SEED) == (
        10,(973,974,975),(.1,.5,2.),20000,2026)
    assert s.PAIRS[s.EXTRA] == ("passive_only","no_seed")
    assert all(s.PAIRS[m] == (m,"Full") for m in s.ABLATIONS)


def test_cluster_bootstrap_matches_explicit_resampling_and_empty_draws():
    p = panel()
    b = s.bootstrap(p, draws=1000)
    res = b(dict(A=0, B=10, C=40))
    assert res["point"] == pytest.approx(50/3)
    assert res["clusters"] == 2 and res["instances"] == 3
    # A, B always move together. Duplicating cluster x yields an estimate of 5.
    assert res["low995"] == res["low"] == 5
    assert res["high995"] == res["high"] == 40
    z = b({"C": -1}, rate=True)
    assert z["point"] == z["high995"] == pytest.approx(-100/3)
    assert 0 < z["valid_draws"] < 1000
    assert not b({})
    assert s.bootstrap(p, draws=1000)(dict(A=0, B=10, C=40)) == res

    p = {i: {"cluster": i//2} for i in range(17)}
    x = s.bootstrap(p, draws=2000)({i: i*i for i in p})
    sample = np.random.default_rng(2026).integers(0,9,size=(2000,9))
    expected = [np.mean([i*i for j in row for i in p if i//2 == j]) for row in sample]
    assert np.percentile(expected, [.25,2.5,97.5,99.75]) == pytest.approx(
        [x[k] for k in ("low995","low","high","high995")])


def test_paired_offsets_and_instance_weighting(tmp_path):
    save(tmp_path, list(records()))
    prices, cpu, audit = s.read_records(tmp_path, panel())
    assert audit["rows"] == 270 and len(prices) == 270 and len(cpu) == 90
    m = "no_joint"
    # A contributes a single +50%. B contributes three -10% observations.
    for i, series in {"A": [15, None, None], "B": [9, 9, 9], "C": [None]*3}.items():
        for o, price in zip(s.OFFSETS, series):
            prices[m, i, o, 2.] = price
    p = panel()
    x = s.compare(prices,p,m,s.FULL,2.,s.bootstrap(p,draws=100))
    assert (x["both"],x["only_method"],x["only_reference"],x["neither"]) == (4,0,5,0)
    assert x["rate"]["point"] == pytest.approx(-500/9)
    assert x["cost"]["point"] == 20 and x["cost"]["instances"] == 2
    prices[s.FULL,"A",973,2.] = None
    prices[s.FULL,"C",973,2.] = None
    x = s.compare(prices,p,m,s.FULL,2.,s.bootstrap(p,draws=100))
    assert (x["both"],x["only_method"],x["only_reference"],x["neither"]) == (3,1,4,1)
    assert x["cost"]["point"] == -10 and x["cost"]["instances"] == 1


def test_separate_endpoints_and_strict_thresholds():
    pos = dict(low=1., high=2., low995=.25, high995=3.)
    neg = dict(low=-2., high=-1., low995=-3., high995=-.5)
    assert s.direction(pos) == s.direction(neg,rate=True) == "stable_benefit"
    assert s.direction(neg) == s.direction(pos,rate=True) == "stable_reverse"
    assert s.direction(dict(pos, low995=0.)) == "benefit"
    assert s.direction(dict(neg, high995=.1),rate=True) == "benefit"
    assert s.direction(dict(pos, low=0., low995=0.)) == "inconclusive"
    assert s.direction(None) == "unavailable"
    x = {m: dict(cost=dict(pos,low995=-.01), rate=pos) for m in s.PAIRS}
    result = s.decisions(dict(comparisons={"all":{"2.0":x}}))
    assert set(result) == set(s.ABLATIONS) and s.EXTRA not in result
    assert all(r == dict(cost="benefit",rate="stable_reverse") for r in result.values())


def test_audited_cli_and_reproducibility(tmp_path,monkeypatch):
    p = panel()
    save(tmp_path,list(records()))
    monkeypatch.setattr(s,"inputs",lambda:dict(full=p,decision=p,disjoint=p))
    for out in ("summary","copy"):
        monkeypatch.setattr(sys,"argv",["analyze.py",str(tmp_path),"--out",str(tmp_path/out)])
        s.main()
    folder = tmp_path/"summary"
    for filename in ("ANALYSIS_ZH.md","analysis.json","paired.csv"):
        assert (folder/filename).read_bytes() == (tmp_path/"copy"/filename).read_bytes()
    data = json.loads((folder/"analysis.json").read_bytes())
    full = data["cohorts"]["full"]
    stats = full["methods"]["no_restart"]
    assert stats["median_cpu"] == .75 and stats["ended_early"] == 9
    assert stats["median_used_pct"] == 3.75 and stats["successful"]["2.0"] == 9
    assert data["decisions"]["no_few"]["cost"] == "stable_reverse"
    assert data["decisions"]["no_seed"]["cost"] == "stable_benefit"
    assert data["decisions"]["no_seed"]["rate"] == "inconclusive"
    overall = full["comparisons"]["all"]["2.0"]
    assert overall["passive_only"]["cost"]["point"] == 150.
    assert overall[s.EXTRA]["cost"]["point"] == 25.
    with (folder/"paired.csv").open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 270
    assert {r["cost_diff_pct"] for r in rows if r["comparison"] == s.EXTRA} == {"25.0"}
    assert "去掉后更便宜的组为 no_few" in (folder/"ANALYSIS_ZH.md").read_text(encoding="utf8")
    with pytest.raises(ValueError, match="already exist"):
        s.main()


@pytest.mark.parametrize("error", ["missing","duplicate","wrong_model","wrong_n","incorrect_job",
                                   "wrong_offset","deadline","cpu","increase","loss","late","nan",
                                   "unarchived","bad_sha","bad_head","pilot","audit_model","failed",
                                   "rows","successful","jobs","job_hours","execution_pilot"])
def test_invalid_inputs_fail_closed(tmp_path,error):
    batch = list(records())
    audit, execution = {}, {}
    first = batch[0]
    if error == "missing":
        batch.pop()
    elif error == "duplicate":
        batch[-1] = first
    elif error == "wrong_model":
        first["model"] = "first_start"
    elif error == "wrong_n":
        first["n"] = 8
    elif error == "incorrect_job":
        first["job"]["cluster"] = "z"
    elif error == "wrong_offset":
        first["job"]["offset"] = 970
    elif error == "deadline":
        first["rows"][0]["budget"] = 10
    elif error == "cpu":
        first["cpu"] = 0.
    elif error == "increase":
        first["rows"][2]["cost"] += 1
    elif error == "loss":
        first["rows"][2] = dict(c=2.,budget=20.,feasible=False,cost=None)
        audit["feasible_rows"] = 269
    elif error == "late":
        first["rows"][0]["found_cpu"] = 1.001
    elif error == "nan":
        first["rows"][1]["cost"] = float("nan")
    elif error == "unarchived":
        first["deployments"] = {}
    elif error == "job_hours":
        execution["job_cpu_hours"] = 32.
    elif error == "execution_pilot":
        execution["pilot"] = True
    else:
        audit = {"bad_sha":dict(panel_sha256="bad"),"bad_head":dict(head="b"*40),
                 "pilot":dict(pilot=True),"audit_model":dict(model="first_start"),
                 "failed":dict(passed=False),"rows":dict(rows=1),"successful":dict(feasible_rows=0),
                 "jobs":dict(jobs=1)}[error]
    save(tmp_path,batch,audit=audit,execution=execution)
    with pytest.raises(ValueError):
        s.read_records(tmp_path,panel())
