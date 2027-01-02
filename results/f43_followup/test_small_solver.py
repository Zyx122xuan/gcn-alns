"""Synthetic F4.3 regression cases. Run from the repository root with python -B -m pytest."""

import itertools
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path.cwd() / "src")]
import small_opt_reference as solver
from small_opt_reference import solve
from gcnalns.algorithms.base import topo_node_order
from gcnalns.config import load_f43_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.dag import schedule_order
from gcnalns.core.fault_set import build_fault_set
from gcnalns.core.model import Solution
from gcnalns.core.recovery_f4 import verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_from_dict
from gcnalns.data.links import get_factory


def case(work, edges, *, layers=("cloud", "cloud"), speeds=None, prices=None, domains=None,
         outputs=None, external=None, limits=(8., 4.)):
    """Use fresh input metadata. limits=None selects the original medium HEFT profile."""
    cfg = load_f43_config()
    if limits is not None:
        cfg["sla"]["mode"] = "explicit"
        cfg["f4"]["inputs"]["price_mode"] = "provided"
    nodes = {}
    for k, layer in enumerate(layers):
        nodes[str(k)] = dict(
            compute=speeds[k] if speeds else 1., cost_coef=prices[k] if prices else 1.,
            cpu_cap=16., mem_cap=16., load=0., load_var=0., cpu_util=0., mem_util=0.,
            failure_rate=1e-6, layer=layer, fault_domain=domains[k] if domains else f"d{k}")
    if outputs is None:
        outputs = [max((v for (i, _), v in edges.items() if i == t), default=0.)
                   for t in range(len(work))]
    d, w = limits or (1., 1.)
    doc = dict(
        iid="synthetic", workflow_name="toy",
        tasks={str(i): dict(workload=v, resource=1., mem=1.) for i, v in enumerate(work)},
        edges=list(edges), data={f"{i},{j}": v for (i, j), v in edges.items()}, nodes=nodes,
        deadline=d, recovery_window=w,
        meta=dict(sla_scenario="medium", f4=dict(
            output_mb={str(i): v for i, v in enumerate(outputs)},
            external={str(i): (external or {}).get(i, []) for i in range(len(work))})))
    return instance_from_dict(doc, cfg), cfg


def plan(inst, cfg, placement):
    sol = Solution(placement={i: list(ks) for i, ks in placement.items()},
                   mode={i: len(ks) == 2 for i, ks in placement.items()})
    sol.order = topo_node_order(inst, sol, cfg)
    return sol


def slow(inst, cfg, sol):
    fac = get_factory(inst, cfg)
    report = verify_f4(inst, sol, fac, cfg, fast=False, feasibility_only=False)
    base = compute_schedule(inst, sol, fac, cfg)
    return report, compute_cost(inst, sol, base, fac, cfg).total, base


def enumerate_all(inst, cfg):
    """No solver profiles, partial feasibility checks, bounds or symmetry reductions."""
    nodes = inst.continuum.nodes
    options = [(k,) for k in nodes] + [
        (a, b) for a in nodes for b in nodes if nodes[a].fault_domain != nodes[b].fault_domain]
    order = schedule_order(inst.workflow, cfg)
    rows = {}
    for key in itertools.product(options, repeat=len(order)):
        sol = plan(inst, cfg, dict(zip(order, key)))
        rows[key] = slow(inst, cfg, sol)
    return rows


def minimum(rows):
    return min((cost for report, cost, _ in rows.values() if report.feasible), default=math.inf)


def check_modes(inst, cfg, expected, ub=math.inf):
    """A finite cut excludes equality. Only an unbounded complete miss proves infeasibility."""
    for strong in (False, True):
        price, sol, done, stats = solve(inst, cfg, strong=strong, ub=ub, cpu_limit=30.)
        assert done, (strong, stats)
        if expected >= ub:
            assert sol is None and price == math.inf, (strong, price, stats)
            assert stats["status"] == ("infeasible" if math.isinf(ub) else "no_improvement")
        else:
            assert sol is not None, (strong, price, stats)
            assert stats["status"] == "optimal"
            report, bill, _ = slow(inst, cfg, sol)
            assert report.feasible, (strong, sol.placement)
            assert price == bill == expected, (strong, price, bill, expected, sol.placement)


def test_six_tasks_six_hosts_local_chain():
    inst, cfg = case([2.55] + [.05] * 5, {(i, i+1): .01 for i in range(5)},
                     layers=("cloud", "cloud", "edge", "edge", "device", "device"),
                     outputs=[.01] * 6, limits=None)
    assert inst.meta["t_ref"] == pytest.approx(2.81106)
    # The first task alone exceeds W on every retry target, so two copies are needed.
    # Each other task has one copy, all reads are free and all hosts have the same CPU price.
    assert inst.recovery_window < 2.55
    witness = plan(inst, cfg, {0: (0, 1), **{i: (0,) for i in range(1, 6)}})
    report, best, base = slow(inst, cfg, witness)
    assert report.feasible and best == pytest.approx(.0005403507343001689, rel=1e-13)
    assert all(f.kind != "link" for f in build_fault_set(inst, witness, base))
    check_modes(inst, cfg, best)
    check_modes(inst, cfg, best, ub=best * (1 + 1e-6))


@pytest.mark.parametrize("mb", [0., .01], ids=["control", "local-cache"])
def test_no_fictitious_link_retry(mb):
    inst, cfg = case([.85, .58], {(0, 1): mb}, limits=(4.299, 2.1495))
    rows = enumerate_all(inst, cfg)
    report, best, base = rows[(0, 1), (0,)]
    assert report.feasible and best == minimum(rows)
    witness = plan(inst, cfg, {0: (0, 1), 1: (0,)})
    assert all(f.kind != "link" for f in build_fault_set(inst, witness, base))
    check_modes(inst, cfg, best)
    check_modes(inst, cfg, best, ub=2.3)


@pytest.mark.parametrize("deadline", [6., 4.])
def test_arrival_tie_requires_all_16_ordered_deployments(deadline):
    inst, cfg = case([1., .2], {(0, 1): 1.}, speeds=(1., 1/1.0130000000000001),
                     prices=(1., .5), limits=(deadline, 2.1))
    rows = enumerate_all(inst, cfg)
    assert len(rows) == 16
    forward, c1, s1 = rows[(0, 1), (1,)]
    reverse, c2, s2 = rows[(1, 0), (1,)]
    assert s1.input_sources[0, 1, 1] == 0 and s2.input_sources[0, 1, 1] == 1
    assert s1.start[1, 1] == s2.start[1, 1]
    assert forward.feasible == (deadline == 6.)
    assert reverse.feasible and c2 == minimum(rows) < c1
    assert c2 == pytest.approx(1.6098)
    check_modes(inst, cfg, c2)


def test_strict_upper_bound_and_single_ulp_improvement():
    inst, cfg = case([1.], {}, prices=(1., 1.0000000005), limits=(4.299, 3.))
    rows = enumerate_all(inst, cfg)
    assert all(rows[((k,),)][0].feasible for k in (0, 1))
    best = minimum(rows)
    assert best == 1.
    for bound in (1.0000000005, math.nextafter(best, math.inf), best, .99):
        check_modes(inst, cfg, best, ub=bound)


def test_zero_cost_is_a_valid_witness():
    inst, cfg = case([0.], {})
    assert minimum(enumerate_all(inst, cfg)) == 0.
    check_modes(inst, cfg, 0., ub=math.nextafter(0., math.inf))
    check_modes(inst, cfg, 0., ub=0.)


def test_large_absolute_times_keep_a_tight_deadline():
    # Reassociating setup + reads + duration changes the bound by one ULP (> 1e-7 s).
    inst, cfg = case([1073741824.01], {}, speeds=(1., 2.), prices=(1., 5.),
                     domains=("a", "a"), external={0: [dict(layer="cloud", mb=.01)]},
                     limits=(1610612737.5232198, 1e12))
    rows = enumerate_all(inst, cfg)
    report, bill, _ = rows[((0,),)]
    assert report.feasible and report.c_worst == inst.deadline
    assert not rows[((1,),)][0].feasible
    check_modes(inst, cfg, bill)


@pytest.mark.parametrize("strong", [False, True])
def test_timeout_is_not_a_certificate_or_an_incumbent(strong):
    inst, cfg = case([1.], {})
    cost, sol, done, stats = solve(inst, cfg, ub=2., cpu_limit=0., strong=strong)
    assert done is False and sol is None and cost == math.inf
    assert stats["status"] == "timeout"


@pytest.mark.parametrize("phase", ["RecoveryProfile", "verify_f4", "compute_cost"])
def test_cpu_limit_covers_preparation_and_last_leaf(monkeypatch, phase):
    inst, cfg = case([1.], {})
    real_call = getattr(solver, phase)
    now = [0.]

    def overrun(*args, **kwargs):
        result = real_call(*args, **kwargs)
        now[0] = 1.25
        return result

    monkeypatch.setattr(solver, phase, overrun)
    monkeypatch.setattr(solver, "time", SimpleNamespace(process_time=lambda: now[0]))
    cost, sol, done, stats = solve(inst, cfg, ub=2., cpu_limit=1.)
    assert done is False and sol is None and cost == math.inf
    assert stats["status"] == "timeout" and stats["cpu_s"] == 1.25


def test_timeout_keeps_the_last_finished_incumbent(monkeypatch):
    # Host 0 is cheapest but can only run the producer. A more expensive
    # producer placement can eliminate the remote transfer on the final edge.
    inst, cfg = case([.1, 1.], {(0, 1): 10.}, layers=("cloud",) * 3, prices=(1., 1.1, 1.2))
    inst.workflow.tasks[0].resource = inst.continuum.nodes[0].cpu_cap = 1.
    inst.workflow.tasks[1].resource = 2.
    rows = enumerate_all(inst, cfg)
    best = minimum(rows)
    assert len(rows) == 81 and best < rows[(0,), (1,)][1]
    check_modes(inst, cfg, best)
    now = [0.]
    finished = []
    real_check = solver.verify_f4

    def interrupt_second(*args, **kwargs):
        result = real_check(*args, **kwargs)
        if result.feasible:
            finished.append(args[1].placement)
            if len(finished) == 2:
                now[0] = 2.
        return result

    monkeypatch.setattr(solver, "verify_f4", interrupt_second)
    monkeypatch.setattr(solver, "time", SimpleNamespace(process_time=lambda: now[0]))
    cost, sol, done, stats = solve(inst, cfg, cpu_limit=1.)
    assert done is False and stats["status"] == "timeout"
    assert len(finished) == 2 and sol.placement == finished[0]
    report, bill, _ = slow(inst, cfg, sol)
    assert report.feasible and cost == bill > best


def test_exhausted_infeasible_without_a_bound():
    # A single copy meets the nominal deadline but fails on replay. No isolated pair exists.
    inst, cfg = case([.5], {}, domains=("same", "same"), limits=(1., 3.))
    rows = enumerate_all(inst, cfg)
    assert len(rows) == 2 and minimum(rows) == math.inf
    assert all(base.cmax < inst.deadline < r.c_worst for r, _, base in rows.values())
    check_modes(inst, cfg, math.inf)


def test_only_one_external_file_is_retried():
    inst, cfg = case([.1, .1], {(0, 1): 0.}, domains=("same", "same"),
                     external={0: [dict(layer="cloud", mb=100., files_bytes=[50000000, 50000000])]},
                     limits=(5., 3.8))
    rows = enumerate_all(inst, cfg)
    assert len(rows) == 4 and math.isfinite(minimum(rows))
    check_modes(inst, cfg, minimum(rows))


@pytest.mark.parametrize("work,edges,kwargs,count", [
    ([.34, .45], {(0, 1): .2},
     dict(layers=("cloud", "edge", "device"), speeds=(1., .97, 1.05),
          domains=("a", "b", "b"), prices=(1., .9, .86), limits=(7., .9)), 49),
    ([.2, .55, .4], {(0, 2): .03, (1, 2): .18},
     dict(layers=("cloud", "device"), speeds=(1., 1.2), prices=(.81, 1.01),
          external={1: [dict(layer="device", mb=.25, files_bytes=[170000, 80000])]},
          outputs=[.03, .18, .01], limits=(7., 2.02)), 64),
    ([.2, .14, .65, .28], {(0, 1): .03, (0, 2): .11, (1, 3): 0., (2, 3): .04},
     dict(layers=("edge", "cloud"), speeds=(.8, 1.2), prices=(.75, 1.2),
          external={2: [dict(layer="device", mb=.02), dict(layer="edge", mb=.04)]},
          limits=(7.5, 2.4)), 256),
], ids=["three-hosts", "join-with-device-upload", "diamond-with-rank-reordering"])
def test_independent_ordered_slow_oracle(work, edges, kwargs, count):
    inst, cfg = case(work, edges, **kwargs)
    rows = enumerate_all(inst, cfg)
    best = minimum(rows)
    assert len(rows) == count and math.isfinite(best)
    if len(work) == 4:
        assert schedule_order(inst.workflow, cfg) == [0, 2, 1, 3]
    check_modes(inst, cfg, best)
    check_modes(inst, cfg, best, ub=math.nextafter(best, math.inf))

def test_task_x_proof_checks_incumbent_and_slow_price():
    inst, cfg = case([1., .2], {(0,1): 1.}, speeds=(1., 1/1.0130000000000001),
                     prices=(1., .5), limits=(6., 2.1))
    s = plan(inst, cfg, {1: (1,), 0: (0,1)})
    before = s.clone()
    value, best, done, stats = solver.prove(inst, cfg, s)
    assert done and stats["status"] == "optimal"
    assert stats["incumbent_cost"] == solver.witness_cost(inst, cfg, s)
    assert value == minimum(enumerate_all(inst, cfg)) == solver.witness_cost(inst, cfg, best)
    assert s.placement == before.placement and list(s.placement) == [1,0]


def test_task_x_rejects_failed_witness():
    inst, cfg = case([1.], {}, limits=(.1, .1))
    with pytest.raises(ValueError, match="not feasible"):
        solver.prove(inst, cfg, plan(inst, cfg, {0:(0,)}))


def test_task_x_raises_on_impossible_certificate(monkeypatch):
    inst, cfg = case([1.], {})
    s = plan(inst, cfg, {0:(0,)})
    monkeypatch.setattr(solver, "solve", lambda *a, **kw: (math.inf,None,True,{"cpu_s":0.}))
    with pytest.raises(ArithmeticError, match="contradicted"):
        solver.prove(inst, cfg, s)


@pytest.mark.parametrize("d,w", [(0.,1.),(2.,-1e-12),(math.inf,1.)])
def test_invalid_limits_rejected_before_any_bound(d,w):
    inst, cfg = case([1.], {})
    inst.deadline, inst.recovery_window = d,w
    with pytest.raises(ValueError, match="service limits"):
        solve(inst, cfg)
