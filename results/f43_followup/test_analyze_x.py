"""In-memory synthetic Task X panels. No input files, solver, or result directory."""
import csv
import io
import json
import math
from xml.etree import ElementTree

import numpy as np
import pytest

from results.f43_followup import analyze as x


def clean_replays():
    return [dict(s=s, b=b, d=d, c_base=1., c_worst=1., r_max=0.,
                 normal=True, guaranteed=True, overrun=0., d_exceeded=False, w_exceeded=False)
            for s, bands in enumerate((3, 1, 1, 1, 2, 1)) for b in range(bands)
            for d in range(10 if 1 <= s <= 3 else 1)]


def robust_rows(dry):
    runs = {}
    graphs_per_family = [2, 1, 1, 1] if dry else [3, 3, 3, 3, 2] + [1]*8
    draws = clean_replays()
    i = 0
    for w, count in enumerate(graphs_per_family):
        for g in range(count):
            for load in range(1 if dry else 3):
                for sla in ("tight", "medium", "loose"):
                    info = dict(i=i, iid=f"fake-{w}/{g}/{load}/{sla}", w=w, g=g, sla=sla,
                                graph=f"graph-{w}-{g}", family=f"family-{w}", n=74 + (w % 2))
                    for m in ([0, 20] if dry else [0, 10, 20]):
                        for method in x.METHODS:
                            for seed in ([None] if method == x.BA else [1901] if dry else [2101, 2102]):
                                price = 100. - m if method == x.V33 else 100.
                                runs[i, m, method, seed] = dict(**info, m=m, method=method, seed=seed,
                                                               feasible=True, cost=price, draws=draws)
                    i += 1
    return runs


def small_rows(dry):
    runs, proofs = [], []
    for n in (6, 8):
        for sla in ("tight", "medium", "loose"):
            for j in range(1 if dry else 26):
                info = dict(iid=f"small-{n}-{sla}-{j}", n=n, sla=sla)
                status, optimum = {0: ("optimal", 10.), 1: ("optimal", 0.), 2: ("infeasible", None),
                                   3: ("timeout", 5.)}.get(j, ("unknown", None))
                proofs.append(dict(**info, status=status, cost=optimum))
                for method in x.METHODS:
                    for seed in ([None] if method == x.BA else [1901] if dry else [2101, 2102, 2103]):
                        failed = j == 2 or (j == 0 and seed == 2103)
                        price = (None if failed else (0. if seed == 2101 else 1.) if j == 1
                                 else 10. if seed != 2102 else 13.)
                        runs.append(dict(**info, method=method, seed=seed, feasible=not failed,
                                         original_cost=price, cost=price))
    return runs, proofs


def fail(r):
    r.update(cost=None, feasible=False, draws=[])


def pick(rows, **terms):
    matches = [r for r in rows if all(r[k] == v for k, v in terms.items())]
    assert len(matches) == 1
    return matches[0]


def test_full_synthetic_panel_multiseed_pairing_infinite_and_proof_statuses():
    runs = robust_rows(False)
    # One V success and a tie between two controls. The first eligible control
    # succeeds on the opposite seed. Do not switch to the second control.
    fail(runs[0, 10, x.V33, 2102])
    fail(runs[0, 10, x.F150, 2101])
    # Distinguish ratio of paired means from a mean of ratios.
    runs[1, 10, x.F150, 2101]["cost"] = 50.
    runs[1, 10, x.F150, 2102]["cost"] = 150.
    # An instance without a planned baseline still enters every rate.
    for key, r in runs.items():
        if key[:2] == (2, 10) and r["method"] in x.BASELINES:
            fail(r)
    main = clean_replays()
    runs[0, 10, x.V33, 2101]["draws"] = main
    for d in main:
        if d["s"] == 2 and d["d"] < 3:
            d_only, w_only, both = d["d"] == 0, d["d"] == 1, d["d"] == 2
            d.update(c_worst=(math.inf if both else 2. if d_only else 1.),
                     r_max=math.inf if both else 1. if w_only else 0.,
                     d_exceeded=d_only or both, w_exceeded=w_only or both,
                     guaranteed=False, overrun=math.inf if both else 1. if d_only else 0.)
    tables, decision = x.build(list(reversed(runs.values())), *small_rows(False), panel="formal")
    assert decision["runs"] == 5346 and decision["planning_failures"] == 9
    assert decision["replays"] == (5346-9)*36 and decision["infinite_overruns"] == 1
    assert decision["primary_pass"] is True
    assert decision["graph_numeric"] == decision["family_numeric"] == dict(R1=True, R2=True, R3=True)
    assert len(tables["hypotheses"]) == 6
    assert {r["cluster"]: r["clusters"] for r in tables["hypotheses"]} == {"graph": 22, "family": 13}
    for r in tables["hypotheses"]:
        assert r["cost_low_pct"] == r["cost_high_pct"] == -20.
        assert r["draws"] == r["cost_valid_draws"] == 20_000
        assert r["guarantee_low_pp"] == r["plan_low_pp"] == 0
    actual = pick(tables["scenarios"], stratum="all", method=x.V33, m=10, scenario="uniform_20")
    assert actual["rate_denominator"] == 3960 and actual["replays"] == 3950
    assert actual["guarantee_pct"] == pytest.approx(100*3947/3960)
    assert actual["normal_pct"] == pytest.approx(100*3950/3960)
    assert [actual[k] for k in x.BINS] == [3947, 1, 1, 1]
    assert actual["both_pct_of_replays"] == pytest.approx(100/3950)
    assert actual["mean_overrun"] == math.inf and actual["infinite_overruns"] == 1
    paired = tables["paired"]
    best = pick(paired, i=0, v33_m=10, control=x.BEST)
    assert best["selected"] == x.F150 and best["pairs"] == 0 and best["cost_pct"] is None
    assert best["plan_gap"] == 0 and best["uniform_20_guarantee_gap"] == -3
    assert pick(paired, i=1, v33_m=10, control=x.F150)["cost_pct"] == -10
    empty = pick(paired, i=2, v33_m=10, control=x.BEST)
    assert empty["selected"] is None and empty["pairs"] == 0 and empty["plan_gap"] == 2
    best_effect = pick(tables["effects"], stratum="all", v33_m=10, control=x.BEST)
    assert best_effect["matched_instances"] == 196 and best_effect["unpaired"] == 4
    assert best_effect["plan_pp"] == pytest.approx(100*2/396)
    assert best_effect["uniform_20_guarantee_pp"] == pytest.approx(100*17/3960)
    ba = pick(paired, i=0, v33_m=10, control=x.BA, control_m=0)
    assert ba["pairs"] == 1 and ba["unpaired"] == 1 and ba["paired_seeds"] == "2101"
    assert ba["uniform_20_guarantee_gap"] == -13 and ba["cost_pct"] == -10
    for m in (10, 20):
        self_change = pick(tables["effects"], stratum="all", v33_m=m, control=x.V33)
        assert self_change["control_m"] == 0 and self_change["cost_pct"] == -m
    loss = pick(tables["lost_plans"], method=x.V33, m=10, kind="loss")
    assert loss["seed"] == 2102 and loss["i"] == 0
    assert pick(tables["transitions"], stratum="all", method=x.V33, m=10)["kept"] == 395
    assert pick(tables["coverage"], m=10, stratum="size", level="<75")["instances"] == 108
    assert pick(tables["coverage"], m=10, stratum="size", level=">=75")["instances"] == 90
    assert decision["small"] == dict(instances=156, attempts=2028, optimal=12, infeasible=6, unproven=138)
    assert len(tables["unproven"]) == 139
    assert all(r["gap"] is None and r["hit"] is None for r in tables["small_runs"]
               if r["status"] != "optimal")
    g = pick(tables["small_gaps"], n=6, sla="tight", method=x.V33)
    assert g["eligible_attempts"] == 6 and g["eligible_planned"] == 5 and g["missed_feasible"] == 1
    assert g["hits"] == 2 and g["hit_pct_all"] == pytest.approx(100/3) and g["hit_pct_planned"] == 40
    assert g["zero_cost_hits"] == 1 and g["gap_count"] == 2
    assert [g[k] for k in ("mean_gap", "median_gap", "p95_gap", "max_gap")] == pytest.approx(
        [.15, .15, .285, .3])
    assert pick(tables["small_gaps"], n=6, sla="tight", method=x.BA)["eligible_attempts"] == 2
    files = x.outputs(tables, decision)
    assert len(list(csv.DictReader(io.StringIO(files["overview.csv"])))) == 15
    assert "inf" in files["scenarios.csv"]
    assert json.loads(files["decision.json"]) == decision
    ElementTree.fromstring(files["overview.svg"])


def test_empty_cost_bootstrap_dry_run_and_missing_gap_categories():
    runs = robust_rows(True)
    for row in runs.values():
        if row["method"] == x.V33:
            fail(row)
    small, proofs = small_rows(True)
    for p in proofs:
        p["status"] = "timeout"
    tables, d = x.build(list(runs.values()), small, proofs, panel="dry")
    assert d["primary_pass"] is None and d["runs"] == 150
    assert d["graph_numeric"] == {"R1": None, "R2": None, "R3": None}
    for r in tables["hypotheses"]:
        assert r["cost_valid_draws"] == 0 and r["cost_undefined_draws"] == 20_000
        assert r["cost_low_pct"] is r["cost_high_pct"] is None
        assert r["plan_low_pp"] == r["guarantee_high_pp"] == -100
    assert pick(tables["coverage"], stratum="all", m=10)["instances"] == 0
    assert not any(r["m"] == 10 for r in tables["overview"])
    assert all(r["kind"] == "coverage" and r["lost"] == 0 for r in tables["lost_plans"])
    assert tables["optimal"] == [dict(kind="coverage", count=0)]
    assert all(r["hit_pct_all"] is r["mean_gap"] is None for r in tables["small_gaps"])
    absent = pick(tables["scenarios"], method=x.V33, stratum="all", m=0, scenario="lognormal")
    assert absent["guarantee_pct"] == 0 and absent["replays"] == 0
    assert absent["mean_overrun"] is absent["nominal_cost"] is absent["both_pct_of_replays"] is None
    files = x.outputs(tables, d)
    assert "仅作流程检查" in files["SUMMARY_ZH.md"] and "开发空跑" in files["overview.svg"]
    ElementTree.fromstring(files["overview.svg"])


def test_bootstrap_repeats_whole_unequal_clusters_and_strict_rules():
    meta = {0: {"family": "2"}, 1: {"family": "10"}, 2: {"family": "10"}}
    keys, weights = x.cluster_draws(meta, "family")
    assert keys == ["10", "2"]
    draws = np.random.default_rng(2026).integers(2, size=(20_000, 2))
    np.testing.assert_array_equal(weights[:, 0], (draws == 0).sum(axis=1))
    rows = [dict(**v, iid=f"case-{i}", seeds=2, cost_pct=None if not i else -1.,
                 plan_gap=-1 if i == 0 else 0, uniform_20_guarantee_gap=2 if i else 0)
            for i, v in meta.items()]
    ci = x.interval(rows, "family", keys, weights)
    assert ci["cost_undefined_draws"] == int(np.sum(weights[:, 0] == 0))
    assert ci["cost_high_pct"] == ci["cost_low_pct"] == -1
    ci = x.interval(rows, "family", keys, np.array([[2, 1]]))
    assert ci["guarantee_low_pp"] == 8 and ci["plan_high_pp"] == -10
    assert x.gate("R1", ci)["numeric_pass"]
    assert x.gate("R2", ci)["numeric_pass"] and not x.gate("R3", ci)["numeric_pass"]
    ci.update(guarantee_low_pp=-2., plan_low_pp=-2.)
    assert all(not x.gate(h, ci)["numeric_pass"] for h in ("R2", "R3"))
    ci.update(cost_high_pct=0., guarantee_low_pp=0., plan_low_pp=0.)
    assert all(not x.gate(h, ci)["numeric_pass"] for h in x.HYPOTHESES)


def test_reject_illegal_replays_incomplete_runs_and_below_optimum():
    runs = list(robust_rows(True).values())
    with pytest.raises(ValueError, match="missing run"):
        x.robust_panel(runs[:-1], "dry")
    with pytest.raises(ValueError, match="scenario coverage"):
        x.replay_counts(dict(runs[0], feasible=False, cost=None))
    with pytest.raises(ValueError, match="scenario coverage"):
        x.replay_counts(dict(runs[0], draws=runs[0]["draws"][:-1]))
    small, proofs = small_rows(True)
    with pytest.raises(ValueError, match="incomplete small"):
        x.small_tables(small[:-1], proofs, "dry")
    first = small[0]
    assert x.gap_record(dict(first, original_cost=9., cost=10.001), proofs[0])["hit"]
    assert not x.gap_record(dict(first, cost=10.002), proofs[0])["hit"]
    with pytest.raises(ValueError, match="canonical price below proved optimum"):
        x.gap_record(dict(first, cost=math.nextafter(10., 0.)), proofs[0])
    with pytest.raises(ValueError, match="proven infeasible"):
        x.gap_record(first, dict(proofs[0], status="infeasible", cost=None))
