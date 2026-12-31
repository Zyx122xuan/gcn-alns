"""Statistical checks on invented in-memory observations. No panel or solver imports."""
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

spec = spec_from_file_location("task_w_stats", Path(__file__).with_name("analyze.py"))
a = module_from_spec(spec)
spec.loader.exec_module(a)


def scores(*prices):
    return {i: dict(feasible=p is not None, cost=p) for i, p in enumerate(prices, 1)}


def test_pair_seeds_then_mean_prices_then_equal_instance_weight():
    first = a.pair(scores(1, 90, 10), scores(10, 90, None))
    second = a.pair(scores(None, 11, None), scores(1, 10, 5))
    empty = a.pair(scores(None, 7, None), scores(1, None, 5))
    assert first["paired_seeds"] == "1 2" and first["cost_pct"] == -9
    assert second["cost_pct"] == 10 and empty["cost_pct"] is None
    avg = a.estimate([first, second, empty])
    assert avg["matched_instances"] == 2 and avg["pairs"] == 3 and avg["cost_pct"] == .5
    assert avg["success_pp"] == pytest.approx(100 * (1 - 2 - 1) / 9)


def test_deterministic_pairing_no_selection_on_joint_success_or_ablation():
    v = scores(10, None, 30)
    one = {None: {"feasible": True, "cost": 20}}
    pair = a.pair(v, one)
    assert pair["success_pp"] == pytest.approx(-100 / 3)
    assert pair["pairs"] == 2 and pair["cost_pct"] == 0
    methods = {m: scores(None, None, None) for m in a.METHODS}
    methods.update({"A1": scores(1, 1, 1), a.F150: scores(26, 2, None), a.BEST: one})
    chosen, price = a.select_baseline(methods)
    assert chosen == a.F150 and price == 14
    assert a.pair(v, methods[chosen])["paired_control_cost"] == 26
    assert a.pair(v, {})["success_pp"] == pytest.approx(200 / 3)


def test_strict_hypotheses_and_reversed_h5_success_bound():
    def gate(name, cost, lo=-1., hi=5.):
        return a.gate(name, dict(cost_high_pct=cost, success_low_pp=lo, success_high_pp=hi))
    assert not gate("H1", -3)["numeric_pass"] and gate("H1", -3.01, -100)["numeric_pass"]
    for h in ("H2", "H3", "H5"):
        assert not gate(h, -1, -2)["numeric_pass"]
        assert not gate(h, 0)["numeric_pass"]
        assert gate(h, -.01)["numeric_pass"]
    assert gate("H5", -1)["control_minus_v33_high_pp"] == 1.
    assert not gate("H5", -1, -5, 1)["numeric_pass"]
    assert gate("H4", -1, -100)["numeric_pass"]
    assert gate("H4", None)["numeric_pass"] is None


def test_cluster_resampling_repeats_every_member_and_tracks_empty_cost_draws():
    # Two unequally sized clusters. All draws have a 2:1 instance mix here.
    rows = [dict(family=f, cost_pct=x, success_gap_units=y, seeds=1)
            for f, x, y in [("x", 12, 1), ("x", 6, 1), ("y", 0, -1)]]
    ci = a.bootstrap(rows, ["x", "y"], np.array([[1, 1]]), "family", .95)
    assert ci["cost_low_pct"] == 6 and ci["success_low_pp"] == pytest.approx(100 / 3)
    rows[-1]["cost_pct"] = None
    ci = a.bootstrap(rows, ["x", "y"], np.array([[2, 0], [1, 1], [0, 2]]), "family", .9875)
    assert ci["cost_undefined_draws"] == 1 and ci["cost_high_pct"] == 9
    assert ci["success_low_pp"] == pytest.approx(np.quantile([-100, 100/3, 100], .00625))
    all_empty = a.bootstrap(rows[-1:], ["y"], np.array([[1], [1]]), "family", .95)
    assert all_empty["cost_low_pct"] is None and all_empty["cost_excludes_zero"] is None


def invented():
    data = dict(panel="dry", seeds=[1901], instances=[], rows=[])
    for g, n in enumerate((51, 101, 104, 83, 48)):
        for tier in a.TIERS:
            iid = f"fiction-{g}-{tier}"
            impossible = g == 0 and tier == "tight"
            data["instances"].append(dict(iid=iid, family=f"fake-{g % 4}", graph=g, n=n,
                                          load="medium", sla=tier, D=100, W=10,
                                          infeasible_bound=impossible))
            for m in a.METHODS:
                cost = None if impossible else (12 if m == a.V33 and g == 1 else 9 if m == a.V33 else 10)
                cut = {t: dict(feasible=t != "0.1" and not impossible,
                               cost=None if t == "0.1" else cost) for t in a.RATES}
                data["rows"].append(dict(iid=iid, method=m, seed=None if m in a.FIXED else 1901,
                                         feasible=not impossible, cost=cost, cpu_s=2, iterations=1,
                                         backups=2, c_base=30, c_worst=60, r_max=5,
                                         worst_fault="link", delay_fault="task", checkpoints=cut))
    return data


def test_complete_dry_pipeline_never_fabricates_missing_strata_or_formal_findings():
    data = invented()
    tables, verdict = a.analyze(data, "dry")
    assert all(tables.values()) and verdict["primary_pass"] is None
    assert verdict["exception_counts"] == dict(unsolved=1, infeasible_bound=1,
                                               bound_conflict=0, v33_more_expensive=3)
    assert len(tables["instances"]) == 15 and len(tables["hypotheses"]) == 10
    assert len(tables["paired"]) == 15 * len(a.CONTROLS)
    assert len(tables["budgets"]) == 5 * len(a.METHODS)
    assert all(x["instances"] == 0 for x in tables["coverage"] if x["stratum"].startswith("new_"))
    assert not any(x["stratum"].startswith("new_") for x in tables["methods"])
    assert all(x["cost"] is None for x in tables["budgets"] if x["cpu_per_task"] == "0.1")
    assert all(x["confidence"] == .9875 for x in tables["intervals"] if x["control"] in a.ABLATIONS[1:])
    assert a.render(tables, verdict)["decision.json"]
    assert a.DRAWS == 20000 and a.RNG_SEED == 2026
    data["rows"].reverse()
    assert a.analyze(data, "dry") == (tables, verdict)


def test_reject_incomplete_or_inconsistent_inputs():
    wrong = invented()
    with pytest.raises(ValueError, match="wrong panel"):
        a.validate(wrong, "formal")
    wrong["rows"].append(wrong["rows"][0])
    with pytest.raises(ValueError, match="duplicate"):
        a.validate(wrong, "dry")
    wrong["rows"].pop()
    row = wrong["rows"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        a.validate(wrong, "dry")
    row["checkpoints"]["2"]["cost"] = 13
    wrong["rows"].append(row)
    with pytest.raises(ValueError, match="trajectory"):
        a.validate(wrong, "dry")


def test_plan_binding_both_ra_outputs_and_replay_gate():
    data = invented()
    jobs = []
    for r in data["rows"]:
        if r["method"] not in ("RA-MOMA-F150+R1", "RA-MOMA-F50+R1"):
            jobs.append({k: r[k] for k in ("iid", "seed", "method")})
        r.update(job=len(jobs)-1, slow_feasible=r["feasible"], nominal_cost=r["cost"],
                 timed_out=False, crashed=False)
    plan = json.dumps(dict(jobs=jobs, panel="dry", seeds=[1901],
                           inputs={v["iid"]: v for v in data["instances"]})).encode()
    data.update(plan_sha256=hashlib.sha256(plan).hexdigest(), fast=False, feasibility_only=False,
                row_count=240, jobs=210, raw_sha256={str(i): "synthetic" for i in range(len(jobs))})
    a.check_audit(data, plan, "dry")
    with pytest.raises(ValueError, match="audit plan mismatch"):
        a.check_audit(data, plan + b" ", "dry")
    data["rows"][-1]["timed_out"] = True
    with pytest.raises(ValueError, match="slow score"):
        a.check_audit(data, plan, "dry")


def test_no_successes_or_measurements_still_count_failures_without_zero_prices():
    data = invented()
    for r in data["rows"]:
        r.update(feasible=False, cost=None, cpu_s=None, iterations=None, backups=None,
                 c_base=None, c_worst=None, r_max=None, worst_fault=None, delay_fault=None,
                 checkpoints={t: dict(feasible=False, cost=None) for t in a.RATES})
    tables, decision = a.analyze(data, "dry")
    assert decision["exception_counts"]["unsolved"] == 15
    assert all(r["cpu_total_s"] is None and r["cpu_s_instances"] == 0 for r in tables["methods"])
    assert all(r["success_pct"] == 0 and r["cost"] is None for r in tables["budgets"])
    assert all(r["numeric_pass"] is None for r in tables["hypotheses"])
    assert all(r["cost_undefined_draws"] == a.DRAWS for r in tables["intervals"])
    assert "不可估计" in a.render(tables, decision)["SUMMARY_ZH.md"]


def test_explicit_panel_and_registration_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(a, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze.py"])
    with pytest.raises(SystemExit):
        a.main()
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--panel", "formal"])
    with pytest.raises(ValueError, match="not been registered"):
        a.main()
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--panel", "dry"])
    with pytest.raises(ValueError, match="audit missing"):
        a.main()


def test_entire_formal_design_in_memory_with_invented_graphs_and_measurements():
    # Entirely invented task counts. Preserve only aggregate coverage and the
    # six labels whose subgroup accounting is under test. No input files read.
    families = [*a.NEW, a.NEW[0]]
    for j, count in enumerate([3, 3, 3, 3, 1, 1, 1]):
        families.extend([f"fiction-{j}"] * count)
    sizes = [50, 51, 52, 53, 54, 55, 159] + [158] * 15
    seeds = [2101, 2102, 2103]
    data = dict(panel="formal", seeds=seeds, instances=[], rows=[])
    for g, (family, size) in enumerate(zip(families, sizes, strict=True)):
        for load in a.LOADS:
            for tier in a.TIERS:
                iid = f"fake-{g:02d}-{load}-{tier}"
                data["instances"].append(dict(iid=iid, family=family, graph=g, n=size, load=load,
                                              sla=tier, D=100, W=10, infeasible_bound=False))
                for m in a.METHODS:
                    for s in ([None] if m in a.FIXED else seeds):
                        cost = {a.V33: 90, a.F150: 99, "A4": 1}.get(m, 100)
                        # Concentrate all adverse H1 graphs in the same family.
                        if m == a.BEST and family == "fiction-0":
                            cost = 81
                        if iid == "fake-00-low-tight" and (m, s) in ((a.V33, 2102), (a.F150, 2103)):
                            cost = None
                        result = dict(cost=cost, feasible=cost is not None)
                        data["rows"].append(dict(iid=iid, seed=s, method=m, cpu_s=1, iterations=2,
                                                 backups=3, c_base=30, c_worst=45, r_max=2,
                                                 worst_fault="external", delay_fault="node",
                                                 checkpoints=dict.fromkeys(a.RATES, result), **result))
    tables, summary = a.analyze(data, "formal")
    assert summary["rows"] == 198 * 38 and summary["new_family_instances"] == 63
    assert {r["cluster"]: r["clusters"] for r in tables["intervals"]} == {"graph": 22, "family": 13}
    new, = (r for r in tables["coverage"] if r["stratum"] == "new_families")
    assert (new["graphs"], new["families"], new["rows"]) == (7, 6, 63 * 38)
    pairs = {r["control"]: r for r in tables["paired"] if r["iid"] == "fake-00-low-tight"}
    assert pairs[a.F150]["paired_seeds"] == "2101" and pairs[a.F150]["success_pp"] == 0
    assert pairs[a.BEST]["paired_seeds"] == "2101 2103"
    assert pairs[a.ORACLE]["actual_method"] == a.F150
    assert summary["primary_pass"] and "H1" in summary["exclude_from_abstract"]
    assert summary["graph_numeric"]["H1"] and not summary["family_numeric"]["H1"]
    assert "H1" in a.render(tables, summary)["SUMMARY_ZH.md"]
