"""Small deterministic scheduling fixtures, without stored experiment inputs."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from gcnalns.algorithms import ra_repair as ra
from gcnalns.algorithms.registry import get_scheduler
from gcnalns.config import FROZEN_CONFIG_PATH, load_config
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.schedule_eval import check_fault_domain, check_resource_feasibility
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import Clock, Cutoff


@pytest.fixture
def case():
    cfg = deepcopy(load_config(FROZEN_CONFIG_PATH))
    nodes = {k: Node(k, 10., 10., 10., 0., 0., 0., 1., "cloud", str(k)) for k in range(5)}
    nodes[1].fault_domain = nodes[0].fault_domain
    nodes[2].cpu_cap = .5
    nodes[3].mem_cap = .5
    wf = Workflow("unit", {0: Task(0, 100.)}, [], {})
    inst = Instance("unit", wf, Continuum(nodes, {}), 30., 3.)
    sol = Solution({0: [0]}, {0: False})
    return inst, sol, cfg


def test_strict_improvement_and_isolation(case):
    inst, sol, cfg = case
    result = ra.ra_repair(*case)
    assert result.feasible and result.accepted == 1 and result.verify_calls == 2
    assert all(new < old and c <= inst.deadline for _, old, new, c in result.changes)
    assert result.solution.placement == {0: [0, 4]}
    assert check_fault_domain(inst, result.solution)
    assert check_resource_feasibility(inst, result.solution)
    assert sol.placement == {0: [0]} and sol.mode == {0: False}
    other = ra.ra_repair(inst, sol, cfg)
    assert (other.solution, other.changes, other.cost) == (result.solution, result.changes, result.cost)


def test_no_eligible_node(case):
    inst, sol, _ = case
    inst.continuum.nodes[4].mem_cap = 0.
    out = ra.ra_repair(*case)
    assert out.reason == "no_candidate" and out.solution == sol and out.verify_calls == 1


def test_no_change_to_feasible_or_late(case):
    inst, sol, _ = case
    inst.recovery_window = 20.
    done = ra.ra_repair(*case)
    assert done.feasible and done.solution == sol and done.reason == "already_feasible"
    inst.deadline = 9.
    late = ra.ra_repair(*case)
    assert late.solution == sol and late.reason == "deadline" and not late.feasible
    assert done.verify_calls == late.verify_calls == 1


@pytest.mark.parametrize("r_max,c_base", [(5., 10.), (4., 31.)])
def test_reject_tie_and_deadline_crossing(case, monkeypatch, r_max, c_base):
    inst, sol, cfg = case
    def result(r, c):
        return (SimpleNamespace(cmax=c, finish={(0, 0): 10.}, eff_node={0: 0}),
                SimpleNamespace(r_max=r, feasible=False,
                                per_fault={"task(t0@n0)": r, "node(n0)": 0.}), 1.)
    values = iter([result(5., 10.), result(r_max, c_base)])
    monkeypatch.setattr(ra, "_evaluate", lambda *a: next(values))
    out = ra.ra_repair(inst, sol, cfg)
    assert out.solution == sol and not out.accepted and out.verify_calls == 2


def test_eft_at_insertion_not_global_node_load(case):
    inst, sol, cfg = case
    nodes = inst.continuum.nodes
    nodes[1].fault_domain = "independent"
    nodes[1].compute = 30.
    inst.workflow.tasks[1] = Task(1, 600., ranku=1.)
    sol.placement[1] = [1]
    sol.mode[1] = False
    factory = get_factory(inst, cfg)
    base, _, _ = ra._evaluate(inst, sol, factory, cfg)
    trial = ra._promote(inst, sol, 0, base, factory, cfg)
    assert trial.placement[0] == [0, 4]  # node 1 finishes at 23.33, node 4 at 10


def test_budget_discards_late_verification(case, monkeypatch):
    inst, sol, cfg = case
    assert ra.ra_repair(*case, budget=0.).reason == "budget"
    original = ra._evaluate
    now = [0.]
    def delayed(*args):
        values = original(*args)
        now[0] += .6
        return values
    monkeypatch.setattr(ra, "_evaluate", delayed)
    monkeypatch.setattr(ra.time, "process_time", lambda: now[0])
    out = ra.ra_repair(inst, sol, cfg, budget=1.)
    assert out.reason == "budget" and out.accepted == 0 and out.solution == sol


def test_scenario_ties_and_criticality(case):
    inst, sol, cfg = case
    inst.workflow.tasks[1] = Task(1, 5., criticality=.9)
    sol.placement[1] = [0]
    sol.mode[1] = False
    base, result, _ = ra._evaluate(inst, sol, get_factory(inst, cfg), cfg)
    result.per_fault = dict.fromkeys(result.per_fault, 5.)
    assert ra._candidates(inst, sol, base, result) == [1, 0]
    inst.workflow.tasks[0].criticality = .9
    assert ra._candidates(inst, sol, base, result) == [0, 1]


def test_registered_wrappers(case):
    inst, _, cfg = case
    for method in ra.CONSTRUCTIVE + ra.EVOLUTIONARY:
        for suffix in ("+RA", "+RA+R1"):
            assert get_scheduler(method + suffix).name == method + suffix
    with pytest.raises(KeyError):
        get_scheduler("RC-ALNS+RA")
    plain = get_scheduler("HEFT+RA")(cfg)
    extra = get_scheduler("HEFT+RA+R1")(cfg)
    plain.schedule(inst)
    extra.schedule(inst)
    assert plain.repair.solution == extra.repair.solution


@pytest.mark.parametrize("method", ra.EVOLUTIONARY)
def test_generation_observation_does_not_change_output(case, method):
    inst, _, cfg = case
    for section in ("ra_moma", "ga_placement"):
        cfg["reproductions"][section]["generations"] = 2
    cls = get_scheduler(method)
    original = cls(cfg, seed=1).schedule(deepcopy(inst))
    seen = []
    watched = cls(cfg, seed=1).schedule(inst, on_generation=lambda g, *_: seen.append(g))
    assert original == watched and seen == [0, 1, 2]


def test_cpu_clock(monkeypatch):
    ticks = iter([0., .5, 1., 5., 20.])
    monkeypatch.setattr(ra.time, "process_time", lambda: next(ticks))
    clock = Clock(10)
    clock.read()
    clock.read()
    clock.read()
    with pytest.raises(Cutoff):
        clock.read()
    assert list(clock.times) == [1., 5., 20.]


def test_instance_equal_bootstrap_with_missing_pairs():
    from gcnalns.experiments.budget_report import paired, weights

    base = [dict(feasible=True, cost=100.)] * 9
    rc = [dict(feasible=i in (0, 3, 4, 5), cost=90. if i == 0 else 120.) for i in range(9)]
    result = paired(rc, base, weights(3))
    assert result["both"] == 4 and result["used"] == 2
    assert (result["pct"], result["pct_lo"], result["pct_hi"]) == (5., -10., 20.)


def test_standard_ga_config_compatibility(case):
    _, _, cfg = case
    new = load_config().get("reproductions.standard_ga")
    assert new == cfg.get("reproductions.ga_placement")
    cls = get_scheduler("Standard-GA")
    assert cls(cfg).pop_size == cls(load_config()).pop_size == new["pop_size"]


def test_exact_risk_and_cache_lifetime(case):
    inst, _, cfg = case
    cfg["reproductions"]["ra_moma"].update(generations=1, pop_size=12)
    solver = get_scheduler("RA-MOMA-exact")(cfg)
    observed = []
    def check(gen, genes, best_gen):
        sol = solver._decode(*genes)
        _, exact, _ = ra._evaluate(inst, sol, solver.factory, cfg)
        hits = solver.verifier.verification_hits
        obj, feasible, _, price = solver._objectives(sol)
        assert solver.verifier.verification_hits == hits + 1
        assert obj[2] == exact.r_max and feasible == exact.feasible
        assert price == obj[1]
        observed.append(gen)
    solver.schedule(inst, on_generation=check)
    assert observed == [0, 1] and solver.verifier._verification_cache is None
    assert solver.verifier.verification_misses > 0


def test_exact_budget_interrupt_clears_cache(case):
    inst, _, cfg = case
    solver = get_scheduler("RA-MOMA-exact")(cfg)
    def interrupt(*args):
        raise Cutoff
    with pytest.raises(Cutoff):
        solver.schedule(inst, on_generation=interrupt)
    assert solver.verifier._verification_cache is None


def test_serial_and_parallel_reports_share_only_the_panel(tmp_path, monkeypatch):
    import json
    from gcnalns.experiments import budget_report as report

    cases = [dict(iid=i, sha=i, group="small", workflow="unit", sla="tight", n=10)
             for i in ("first", "second", "third")]
    refs = {i: {"offset": i} for i in range(3)}
    monkeypatch.setattr(report, "panel", lambda: [dict(c, reference=refs) for c in cases])
    monkeypatch.setattr(report, "METHODS", ["RC-ALNS", "RA-MOMA-exact"])

    def sample(case, method, **extra):
        rows = [dict(method=method, offset=i, rep=i, c=c, budget=c*10)
                for i in range(3) for c in report.RATES]
        return json.dumps(dict(case, rows=rows, **extra)) + "\n"

    for stage in ("search", "constructive"):
        (tmp_path / (stage + ".jsonl")).write_text(
            "".join(json.dumps(dict(c, rows=[])) + "\n" for c in cases))
    (tmp_path / "rc.jsonl").write_text("".join(
        sample(c, "RC-ALNS", curves=[dict(rep=i) for i in range(3)]) for c in cases))
    (tmp_path / "exact.jsonl").write_text(sample(cases[0], "RA-MOMA-exact"))
    parallel = tmp_path / "exact_parallel.jsonl"
    parallel.write_text("".join(sample(c, "RA-MOMA-exact", workers=2)
                                for c in reversed(cases[1:])))
    rows, index, curves, _ = report.records(tmp_path)
    assert (len(rows), len(curves)) == (54, 9)
    assert [index[c["iid"], "RA-MOMA-exact", 0, .1]["workers"] for c in cases] == [1, 2, 2]
    with parallel.open("a") as f:
        f.write(sample(cases[0], "RA-MOMA-exact", workers=2))
    with pytest.raises(RuntimeError, match="first"):
        report.records(tmp_path)
