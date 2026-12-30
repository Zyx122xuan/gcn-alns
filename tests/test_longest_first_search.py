"""Tiny F4.2 checks using a virtual clock. No benchmark inputs or timed runs."""
import pytest

from gcnalns.algorithms import longest_first_search as search
from gcnalns.algorithms.longest_first import LongestFirst, _Trials
from gcnalns.config import load_f41_config, load_f42_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Continuum, Instance, Node, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import Cutoff


class VirtualClock:
    tick = 1 / 64

    def __init__(self, n):
        self.cpu = 0.
        self.limits = [.1 * n, .5 * n, 2. * n]

    def read(self, *, stop=True):
        self.cpu += self.tick
        if stop and self.cpu >= self.limits[-1]:
            raise Cutoff
        return self.cpu, 2. * self.cpu

    def finish(self):
        return self.read(stop=False)


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch):
    monkeypatch.setattr(search, "Clock", VirtualClock)


def tiny(work, n=3, w=100.):
    tasks = {i: Task(i, p, ranku=p) for i, p in enumerate(work)}
    nodes = {k: Node(k, 1., 8., 10., 0., 0., 0., 1., "edge", str(k),
                     cpu_util=0., mem_util=0.) for k in range(n)}
    meta = dict(revision="4.2", output_mb={str(i): 0. for i in tasks},
                resident_mem={str(i): .1 for i in tasks}, external={str(i): [] for i in tasks})
    inst = Instance("tiny", Workflow("tiny", tasks, [], {}), Continuum(nodes, {}),
                    100., w, {"f4": meta})
    return inst, load_f42_config()


def check_best(run, inst, sol):
    fac = get_factory(inst, run.cfg)
    assert verify(inst, sol, fac, run.cfg).feasible
    assert sol.meta["found_feasible"] and run.feasible
    assert run.events[-1][3].placement == sol.placement
    assert all(t <= run.clock.limits[-1] for t, *_ in run.events)
    costs = [e[2] for e in run.events]
    assert all(a > b for a, b in zip(costs, costs[1:]))
    base = compute_schedule(inst, sol, fac, run.cfg)
    price = compute_cost(inst, sol, base, fac, run.cfg).total
    assert sol.meta["longest_first_search"]["cost"] == costs[-1] == price


def test_primary_move_finds_cheaper_solution_than_both_starts():
    inst, cfg = tiny((8.,))
    inst.deadline = 10.
    nodes = inst.continuum.nodes
    nodes[0].compute, nodes[0].cost_coef = 4., 4.     # fastest
    nodes[1].compute, nodes[1].cost_coef = .5, .05   # cheapest, misses D alone
    nodes[2].compute, nodes[2].cost_coef = 2., 1.
    run = search.LongestFirstSearch(cfg, seed=12)
    sol = run.schedule(inst)
    check_best(run, inst, sol)
    assert sol.placement == {0: [2]}
    record = sol.meta["longest_first_search"]
    assert record["layouts"] == record["best_layout"] == 3
    assert record["stop"] == "all_layouts" and record["best_stage"] == "primary"
    assert record["budget_cpu_s"] == 2.
    assert run.events[0][3].placement == LongestFirst(cfg).schedule(inst).placement
    assert run.clock is not None and run.runtime == 2. * run.cpu


def test_each_layout_has_fixed_order_and_no_inherited_replicas(monkeypatch):
    inst, cfg = tiny((10., 5., 5.), n=4, w=0.)
    inst.continuum.nodes[0].compute = 10.
    inst.continuum.nodes[0].cpu_cap = 1.
    for i in (1, 2):
        inst.workflow.tasks[i].resource = 2.
    original = search._protect
    layouts, orders = set(), set()

    def observed(instance, cfg, sol, *args, **kwargs):
        assert all(len(v) == 1 for v in sol.placement.values())
        primaries = {i: ks[0] for i, ks in sol.placement.items()}
        key = tuple(sorted(primaries.items()))
        assert key not in layouts
        layouts.add(key)
        out = original(instance, cfg, sol, *args, **kwargs)
        assert {i: ks[0] for i, ks in out.placement.items()} == primaries
        # The heavy job runs in 1s on node 0 and 10s on the other nodes.
        # The same duration rule therefore leads to two different orders.
        expected = [1, 2, 0] if primaries[0] == 0 else [0, 1, 2]
        added = [i for i, _ in out.meta["longest_first"]["added"]]
        assert added == expected[:len(added)]
        orders.add(tuple(added))
        return out

    monkeypatch.setattr(search, "_protect", observed)
    run = search.LongestFirstSearch(cfg, seed=7)
    run.schedule(inst)
    assert run.layouts == len(layouts) > 2
    assert {(0, 1, 2), (1, 2, 0)} <= orders


@pytest.mark.parametrize("at_limit, expected_stage", [(False, "protected"), (True, "r1")])
def test_cutoff_in_pruning_keeps_only_in_budget_certificates(monkeypatch, at_limit, expected_stage):
    inst, cfg = tiny((4., 2.), n=4, w=6.)
    inst.meta["f4"]["external"]["1"] = [{"layer": "edge", "mb": 150.}]
    original = _Trials.check

    def delayed(trials, *args):
        checked = original(trials, *args)
        # The first R1 deletion is feasible and cheaper. Complete verification
        # exactly at the cutoff or one tick later.
        if trials.pruning:
            assert checked[1].feasible
            clock = trials.run.clock
            clock.cpu = clock.limits[-1] - (clock.tick if at_limit else 0.)
        return checked

    monkeypatch.setattr(_Trials, "check", delayed)
    run = search.LongestFirstSearch(cfg)
    sol = run.schedule(inst)
    check_best(run, inst, sol)
    record = sol.meta["longest_first_search"]
    assert record["stop"] == "budget" and record["best_stage"] == expected_stage
    assert record["layouts"] == record["feasible_layouts"] == 1
    assert record["checks"] == 3 + int(at_limit)
    assert record["r1_checks"] == int(at_limit)
    assert sol.mode == {0: not at_limit, 1: True}
    assert len(run.events) == 1 + int(at_limit)


def test_initial_verification_cannot_win_after_cutoff(monkeypatch):
    inst, cfg = tiny((2.,))
    original = _Trials.check

    def delayed(trials, *args):
        checked = original(trials, *args)
        assert checked[1].feasible
        trials.run.clock.cpu = trials.run.clock.limits[-1]
        return checked

    monkeypatch.setattr(_Trials, "check", delayed)
    run = search.LongestFirstSearch(cfg)
    sol = run.schedule(inst)
    assert not run.events and not run.feasible and not sol.meta["found_feasible"]
    assert not sol.placement and sol.meta["longest_first_search"]["cost"] is None


def test_no_backup_capacity_and_failed_primary_are_explicit_failures():
    inst, cfg = tiny((2.,), n=1)
    run = search.LongestFirstSearch(cfg)
    sol = run.schedule(inst)
    assert not run.feasible and not sol.meta["found_feasible"]
    assert sol.meta["longest_first_search"]["cost"] is None
    assert run.checks == 1 and not run.events
    inst.continuum.nodes[0].mem_cap = .1
    failed = run.schedule(inst)
    assert failed.meta["longest_first_search"]["stop"] == "construction_failed"
    assert not run.feasible and not failed.placement and run.checks == 0


def test_profile_guard():
    inst, cfg = tiny((2.,))
    with pytest.raises(ValueError, match="F4.2"):
        search.LongestFirstSearch(load_f41_config()).schedule(inst)
    cfg["alns"]["m_max"] = 1
    with pytest.raises(ValueError, match="m_max"):
        search.LongestFirstSearch(cfg).schedule(inst)
