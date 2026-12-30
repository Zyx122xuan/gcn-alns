"""V3.1 regression tests using bounded rounds, a virtual clock and tiny graphs."""
import json
import time
from copy import deepcopy
from itertools import islice

import numpy as np
import pytest

from gcnalns.algorithms import rc_alns_v22, rc_alns_v3, rc_alns_v31
from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.ba_rules_f42 import BAHeftBestOfThree
from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms.rc_alns_v31 import RCALNSV31, V31Options, V31Round
from gcnalns.algorithms.registry import get_scheduler
from gcnalns.algorithms.replica_groups import reduce_group
from gcnalns.config import load_f41_config, load_f42_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery_f4 import verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.algorithms import ba_rules_f42
from gcnalns.experiments.budget_panel import Cutoff
from gcnalns.experiments.verify_f4 import example


class StaticClock:
    def __init__(self, n):
        self.limits = [.1*n, .5*n, 2.*n]
        self.t = 0.
        self.start = time.process_time()

    def read(self, *, stop=True):
        if stop and self.t >= self.limits[-1]:
            raise Cutoff
        return self.t, self.t

    def finish(self):
        return self.read(stop=False)


@pytest.fixture(autouse=True)
def virtual_time(monkeypatch):
    monkeypatch.setattr(rc_alns_v22, "Clock", StaticClock)
    monkeypatch.setattr(ba_rules_f42, "Clock", StaticClock)


class Probe(RCALNSV31):
    """At most three short search rounds. Keep the original CPU limits."""
    rounds_to_take = 4

    def _plan(self, inst):
        yield from islice(super()._plan(inst), self.rounds_to_take)


def tiny(n=1):
    cfg = load_f42_config()
    cfg["alns"]["max_iter"] = 0
    nodes = {k: Node(k, speed, 64., 64., 0., 0., 0., price, "edge", str(k),
                     cpu_util=0., mem_util=0.)
             for k, (speed, price) in enumerate([(2., 5.), (1., 1.), (.2, .01)])}
    tasks = {i: Task(i, 4., ranku=4.) for i in range(n)}
    fields = dict(revision="4.2", output_mb={str(i): 0. for i in tasks},
                  resident_mem={str(i): .1 for i in tasks}, external={str(i): [] for i in tasks})
    inst = Instance("tiny", Workflow("tiny", tasks, [], {}), Continuum(nodes, {}),
                    100., 100., {"f4": fields})
    return inst, cfg


def assignment(inst, cfg, hosts):
    trial = Solution({i: list(hosts) for i in inst.workflow.tasks},
                     {i: len(hosts) == 2 for i in inst.workflow.tasks})
    trial.order = topo_node_order(inst, trial, cfg)
    return trial


def check_verified_events(run, inst, result):
    fac = get_factory(inst, run.cfg)
    assert run.feasible == result.meta["found_feasible"]
    scores = []
    for row in run.rounds:
        for cpu, _, price, sol, _ in row.events:
            assert cpu <= run.clock.limits[-1]
            assert sol.meta["found_feasible"]
            assert sol.order == topo_node_order(inst, sol, run.cfg)
            assert verify_f4(inst, sol, fac, run.cfg, fast=False).feasible
            base = compute_schedule(inst, sol, fac, run.cfg)
            assert compute_cost(inst, sol, base, fac, run.cfg).total == price
            scores.append(price)
    assert result.meta["v31"]["cost"] == min(scores, default=None)
    json.dumps(result.meta, allow_nan=False)


def test_group_can_keep_second_copy_and_never_mutates_parent():
    inst, cfg = tiny(3)
    sol = assignment(inst, cfg, [0, 1])
    sol.meta["found_feasible"] = True
    old = deepcopy(sol)
    cheap = reduce_group(inst, sol, cfg, [0, 2])
    assert cheap.placement == {0: [1], 1: [0, 1], 2: [1]}
    assert cheap.mode == {0: False, 1: True, 2: False} and not cheap.meta
    assert cheap.order == topo_node_order(inst, cheap, cfg)
    fast = reduce_group(inst, sol, cfg, policy="fast")
    assert fast.placement == {0: [0], 1: [0], 2: [0]}
    random = reduce_group(inst, sol, cfg, policy="random", rng=np.random.default_rng(6))
    assert set(k for ks in random.placement.values() for k in ks) == {0, 1}
    assert sol == old
    inst.continuum.nodes[0].cost_coef = 2.  # equal total compute fee
    assert reduce_group(inst, sol, cfg).placement == fast.placement
    with pytest.raises(ValueError):
        reduce_group(inst, sol, cfg, [1, 1])
    with pytest.raises(ValueError):
        reduce_group(inst, sol, cfg, policy="random")


def test_initial_projection_uses_original_even_when_r1_removes_its_cheaper_copy():
    inst, cfg = tiny()
    original = deepcopy(cfg.data)
    run = Probe(cfg, seed=3)
    run.rounds_to_take = 1
    result = run.schedule(inst)
    check_verified_events(run, inst, result)
    assert result.placement == {0: [1]}
    assert result.meta["v31_source"] == "cheap_before_r1"
    assert run.rounds[0].r1_removed == 1  # The original BA plan still enters R1.
    assert result.meta["v31"]["cost"] == BAHeftBestOfThree(cfg).schedule(inst).meta["ba_rules"]["cost"]
    assert cfg.data == original


def test_infeasible_ba_does_not_block_direct_projection():
    inst, cfg = tiny()
    inst.recovery_window = 5.
    inst.continuum.nodes[1].fault_domain = "0"
    inst.continuum.nodes[1].compute = 2.
    run = Probe(cfg)
    run.rounds_to_take = 1
    sol = run.schedule(inst)
    assert sol.meta["v31_source"] == "cheap_before_r1"
    assert run.rounds[0].r1_calls == 0 and len(run.rounds[0].events) == 1
    check_verified_events(run, inst, sol)


def test_post_r1_checks_projection_but_cannot_return_infeasible_bargain(monkeypatch):
    inst, cfg = tiny()
    inst.recovery_window = 2.1
    calls = []
    original = rc_alns_v31.reduce_group

    def observe(inst, sol, cfg):
        calls.append(sol.placement[0][:])
        return original(inst, sol, cfg)

    monkeypatch.setattr(rc_alns_v31, "reduce_group", observe)
    run = Probe(cfg)
    run.rounds_to_take = 1
    result = run.schedule(inst)
    assert calls == [[0, 1], [0, 1]]
    assert result.placement == {0: [0, 1]}
    assert result.meta["v31_source"] == "ba_heft"
    check_verified_events(run, inst, result)


def test_alternates_and_clones_cheapest_verified_from_any_prior_round(monkeypatch):
    inst, cfg = tiny()
    # Even round independently finds a cheaper single copy on worker 2.
    monkeypatch.setattr(rc_alns_v3.V3Round, "_initial_solution",
                        lambda *_: assignment(inst, cfg, [2]))
    run = Probe(cfg)
    result = run.schedule(inst)
    rows = result.meta["v31"]["rounds"]
    assert [row["start"] for row in rows] == ["ba_heft", "warm", "independent", "warm"]
    assert [row["warm_from"] for row in rows] == [None, 0, None, 2]
    assert [row["improved"] for row in rows] == [False, False, True, False]
    assert result.meta["v31"]["winning_round"] == 2
    assert result.meta["v31"]["search_improvements"] == 1
    assert [r.events[0][3].placement[0] for r in run.rounds[1:]] == [[1], [2], [2]]
    assert run.rounds[1].events[0][3].meta["v31_source"] == "warm"
    assert run.rounds[0].events[-1][3].meta["v31_source"] == "cheap_before_r1"
    check_verified_events(run, inst, result)


def test_no_feasible_seed_uses_independent_starts_and_resets_between_runs():
    inst, cfg = tiny()
    inst.deadline = .01
    run = Probe(cfg)
    failed = run.schedule(inst)
    assert not run.feasible and failed.meta["v31"]["first_feasible_round"] is None
    assert all(row["start"] == "independent" for row in failed.meta["v31"]["rounds"][1:])
    check_verified_events(run, inst, failed)
    inst.deadline = 100.
    feasible = run.schedule(inst)
    assert feasible.meta["v31"]["first_feasible_round"] == 0
    assert len(feasible.meta["v31"]["rounds"]) == 4
    check_verified_events(run, inst, feasible)


@pytest.mark.parametrize("late", [False, True])
def test_seed_projection_at_cutoff_and_after_cutoff(monkeypatch, late):
    inst, cfg = tiny()
    evaluate = ALNS._full_eval

    def delay(self, *args):
        result = evaluate(self, *args)
        if self.stage == "cheap_before_r1":
            self.clock.t = self.clock.limits[-1] + (.01 if late else 0.)
        return result

    monkeypatch.setattr(ALNS, "_full_eval", delay)
    run = Probe(cfg)
    result = run.schedule(inst)
    assert len(run.rounds) == 1 and run.rounds[0].final is None
    assert result.placement[0] == ([0, 1] if late else [1])
    assert result.meta["v31_source"] == ("ba_heft" if late else "cheap_before_r1")
    check_verified_events(run, inst, result)


def test_no_capacity_does_not_certify_empty_layout():
    inst, cfg = tiny()
    for node in inst.continuum.nodes.values():
        node.cpu_cap = .01
    run = Probe(cfg)
    sol = run.schedule(inst)
    assert not run.feasible and not sol.placement
    assert len(run.rounds) == 2
    assert all(row["construction_failed"] for row in sol.meta["v31"]["rounds"])


def test_group_sizes_include_all_and_do_not_reward_unrelated_operators(monkeypatch):
    inst, cfg = tiny(4)
    parent = assignment(inst, cfg, [0, 1])
    run = Probe(cfg, seed=10)
    r = V31Round(cfg, run.seed, v3=run.v3, options=run.finder.options,
                 policy=V31Options(group_probability=1.))
    r.clock, r.event_step, r.pending, r.iterations = StaticClock(4), 0, False, []
    monkeypatch.setattr(r, "_roulette", lambda *_: pytest.fail("Unexpected ordinary move"))
    sizes, policies = set(), set()
    for _ in range(48):
        trial, picks = r._proposal(inst, None, parent, None, None, None)
        assert not picks and trial.order == topo_node_order(inst, trial, cfg)
        sizes.add(4 - sum(trial.mode.values()))
        policies.add(r.stage)
    assert sizes == {1, 2, 3, 4} and r.info.group_moves == 48
    assert policies == {"group_cheap", "group_fast", "group_random"}
    assert sum(parent.mode.values()) == 4


def test_only_joint_can_expand_an_ordinary_move_and_reuses_original_repair(monkeypatch):
    inst, cfg = tiny(10)
    original = deepcopy(cfg.data)
    opts = V31Options(wide_joint_probability=1.)
    solver = Probe(cfg)
    r = V31Round(cfg, 33, v3=solver.v3, options=solver.finder.options, policy=opts)
    r.clock, r.event_step, r.pending, r.iterations = StaticClock(10), 0, False, []
    parent = assignment(inst, cfg, [0])
    calls = []
    original_joint = rc_alns_v3.joint_repair

    def observe(inst, sol, removed, *args, **kwargs):
        calls.append(list(removed))
        assert not set(removed).intersection(sol.placement)
        return original_joint(inst, sol, removed, *args, **kwargs)

    monkeypatch.setattr(rc_alns_v3, "joint_repair", observe)
    sched = compute_schedule(inst, parent, get_factory(inst, cfg), cfg)
    state = [0., 0., sched, 0., True, 0., None]
    for repair in ("insert", "joint"):
        names = [["random"], [repair]]
        for _ in range(4):
            trial, picks = r._proposal(inst, get_factory(inst, cfg), parent, state, names,
                                       [{"random": 1.}, {repair: 1.}])
            assert picks == ["random", repair]
            assert trial is not None and trial.order == topo_node_order(inst, trial, cfg)
            if repair == "insert":
                assert not calls and not r.info.wide_joint_moves
    assert len(calls) == r.info.wide_joint_moves == 4
    assert all(3 <= len(x) == len(set(x)) <= 5 for x in calls)
    assert r.info.largest_joint <= 5 and original == cfg.data


def test_real_loop_on_fixed_chain_is_repeatable():
    inst, _, cfg = example(f42=True, explicit_sla=True)
    cfg["alns"].update(max_iter=8, segment_length=3)
    results = []
    for _ in range(2):
        run = Probe(cfg, seed=17)
        sol = run.schedule(inst)
        check_verified_events(run, inst, sol)
        assert sol.meta["v31"]["search_iterations"] == len(run.iterations) == 24
        results.append((sol.placement, sol.meta["v31"]["rounds"]))
    assert results[0] == results[1]


def test_registry_profile_and_unchanged_catalogues():
    from gcnalns.experiments.runner import DEFAULT_ALGORITHMS, STOCHASTIC, make_scheduler

    cfg = load_f42_config()
    stochastic = {"RC-ALNS-v3", "RC-ALNS-v3.1", "Longest-First-Search+R1"}
    rules = {"BA-HEFT+R1", "BA-HEFT-Cheap", "BA-HEFT+R1-Cheap", "BA-HEFT-Best-of-Three"}
    for name in stochastic | rules | {"Longest-First+R1"}:
        assert name not in DEFAULT_ALGORITHMS
        assert (name in STOCHASTIC) == (name in stochastic)
        alg = make_scheduler(name, cfg, seed=31)
        assert alg.name == name and alg.seed == 31 and type(alg) is get_scheduler(name)
    assert get_scheduler("RC-ALNS-v3") is rc_alns_v3.RCALNSV3
    assert get_scheduler("RC-ALNS-v3.1") is RCALNSV31
    with pytest.raises(ValueError, match="F4.2"):
        RCALNSV31(load_f41_config())
    with pytest.raises(ValueError):
        V31Options(wide_joint_probability=1.1)


def test_old_apis_and_registered_failures(monkeypatch):
    from gcnalns.experiments.runner import _schedule_one, make_scheduler
    from gcnalns.eval.metrics import evaluate

    inst, cfg = tiny()
    for n in inst.continuum.nodes.values():
        n.cpu_cap = .01
    for name in ("RC-ALNS-v3", "Longest-First+R1"):
        sched = make_scheduler(name, cfg)
        with pytest.raises(RuntimeError, match="no capacity"):
            sched.schedule(inst)
        failed = _schedule_one(sched, inst)
        assert not failed.placement and failed.meta["failure"] == "no_capacity"
        rec = evaluate(inst, failed, cfg, name, scheduler=sched)
        assert not rec["feasible"] and not rec["found_feasible"] and rec["cost_total"] is None
    old = rc_alns_v3.RCALNSV3(cfg, cfg, seed=7)
    monkeypatch.setattr(old, "schedule", lambda inst: None)
    assert _schedule_one(old, inst).meta["failure"] == "no_verified_result"

    def unexpected(inst):
        raise RuntimeError("other error")

    monkeypatch.setattr(old, "schedule", unexpected)
    with pytest.raises(RuntimeError, match="other error"):
        _schedule_one(old, inst)


def test_budget_limits_iteration_counts(monkeypatch):
    inst, cfg = tiny()
    run = Probe(cfg)
    run.rounds_to_take = 2
    search = V31Round._search

    def interrupted(self, instance):
        search(self, instance)
        self.iterations.extend([1., 2., 2.01])
        self.clock.t = 2.01
        raise Cutoff

    monkeypatch.setattr(V31Round, "_search", interrupted)
    sol = run.schedule(inst)
    report = sol.meta["v31"]
    assert report["budget_cpu_s"] == 2.
    assert report["search_iterations"] == report["rounds"][1]["iterations"] == 2
    assert not report["rounds"][1]["completed"] and report["winning_round"] == 0
    check_verified_events(run, inst, sol)
