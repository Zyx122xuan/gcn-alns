"""Synthetic-only Task T regressions. Never loads a workflow from disk."""
from __future__ import annotations

import math
from copy import deepcopy
from itertools import islice

import numpy as np
import pytest

from gcnalns.algorithms import rc_alns_v3 as v3
from gcnalns.algorithms.alns import solver as alns
from gcnalns.algorithms.alns.insertion import Repairer
from gcnalns.algorithms.alns.operators import _strip
from gcnalns.algorithms.base import topo_node_order
from gcnalns.config import REPO_ROOT, load_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.dag import compute_structural
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import (
    check_fault_domain, check_resource_feasibility, compute_schedule,
)
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import Clock
from gcnalns.reproductions.ra_moma_f2 import RAMOMAF2, capacity_violation
from gcnalns.reproductions.ra_moma_faithful import RAMOMAFaithful


def configs(model="f2"):
    lite = deepcopy(load_config(REPO_ROOT / "config/dev/rc_alns_v2.yaml"))
    base = deepcopy(load_config(REPO_ROOT / "config/frozen/rc_alns_v12_r3.yaml"))
    lite.data["v2"].update(pool=True, guide=True, lite=True, k=5, objective_feedback=True)
    for cfg in (base, lite):
        if model is not None:
            cfg.data["recovery"]["model"] = model
    return lite, base


def fixture(cfg, n=4, capacity=20., tree=False, window=1000.):
    # IDs 0 and 1 share a domain and are equally fast, but 0 is cheaper.
    tasks = {i: Task(i, 10. * (1 + (i % 4 if tree else 0))) for i in range(n)}
    edges = [(i//2, i) for i in range(1, n)] if tree else []
    wf = Workflow("micro", tasks, edges, {e: 3.0 for e in edges})
    nodes = {k: Node(k, 10. + (k if tree else 0), capacity, capacity, 0., 0., 0.,
                     1. + k, "cloud", f"d{max(k, 1)}") for k in range(n)}
    inst = Instance("micro", wf, Continuum(nodes=nodes, links={}),
                    deadline=1000., recovery_window=window)
    compute_structural(wf, inst.continuum, cfg, get_factory(inst, cfg))
    return inst


def ra_ready(cfg, inst, size):
    """Attach the same machinery as schedule for direct evaluation of chosen genes."""
    a = RAMOMAF2(cfg, seed=7, pop_size=size, intensify_size=size//5)
    a.clock, a.evaluations, a.events = Clock(1000), 0, []
    a.verifier = alns.ALNS(a.cfg)
    a.verifier._verification_cache = {}
    a.verifier._order_sensitive_resources = False
    a.instance, a.factory = inst, get_factory(inst, a.cfg)
    a.nodes, a.tasks = inst.continuum.nodes, list(inst.workflow.tasks)
    a.node_ids = list(a.nodes)
    return a


def replay_event(cfg, inst, event):
    t, _, price, sol, _ = event
    assert t >= 0 and sol.order == topo_node_order(inst, sol, cfg)
    assert check_fault_domain(inst, sol) and check_resource_feasibility(inst, sol)
    fac = get_factory(inst, cfg)
    sched = compute_schedule(inst, sol, fac, cfg)
    res = verify(inst, sol, fac, cfg, sched)
    assert res.feasible
    exact = compute_cost(inst, sol, sched, fac, cfg, recovery_cost=res.recovery_cost).total
    assert abs(exact - price) <= 1e-9


@pytest.mark.parametrize("field", ["cpu_cap", "mem_cap"])
@pytest.mark.parametrize("size", [50, 150])
def test_capacity_orders_tournament_archive_and_survival(field, size):
    _, cfg = configs()
    inst = fixture(cfg)
    setattr(inst.continuum.nodes[0], field, 1)
    a = ra_ready(cfg, inst, size)
    pop = [(np.array([0]*k+[1]*(4-k)), np.full(4, 2)) for k in (0, 2, 4)]
    ev = [a._eval(x) for x in pop]
    assert [bool(v[1]) for v in ev] == [True, False, False]
    assert [v[2] for v in ev] == [0., 1., 3.]
    assert a._rank_key(ev[0]) < a._rank_key(ev[1]) < a._rank_key(ev[2])
    assert a._fast_nondominated_sort(ev) == [[0], [1], [2]]
    archive = a._nondominated(pop, ev)
    assert len(archive) == 1 and np.array_equal(archive[0][0], pop[0][0])
    _, survivors = a._environmental_select(pop[:1]+pop[1:]*size, ev[:1]+ev[1:]*size)
    assert sum(v[1] for v in survivors) == 1
    assert all(v[2] < 3 for v in survivors)
    assert len(a.events) == 1
    replay_event(cfg, inst, a.events[0])
    assert RAMOMAFaithful._dominates(ev[2], ev[0])  # old implementation unchanged


def test_backup_resources_and_time_violation():
    _, cfg = configs()
    inst = fixture(cfg)
    a = ra_ready(cfg, inst, 50)
    sol = a._decode(np.arange(4), np.array([0, 0, 3, 2]))
    assert sol.placement == {0: [0], 1: [1], 2: [2, 3], 3: [3, 2]}
    inst.continuum.nodes[2].mem_cap = 1.
    assert capacity_violation(inst, sol) == 1.
    inst.continuum.nodes[2].mem_cap = 20.
    inst.recovery_window = .1
    v = a._objectives(sol)
    assert v[2] > 0 and not v[1] and not a.events
    # Unrecoverable points must not introduce NaN into diversity ranking.
    population = [((n, n+1, math.inf), False, math.inf, n) for n in range(5)]
    assert all(not math.isnan(x) for x in a._crowding(list(range(5)), population).values())


def test_ra_rejects_old_model_and_preserves_cutoff():
    with pytest.raises(ValueError, match="model=f2"):
        RAMOMAF2(configs(None)[1])
    _, cfg = configs()
    a = ra_ready(cfg, fixture(cfg), 50)

    class Crossed:
        limits = [1.]
        def read(self, *, stop=True):
            return (0.999 if stop else 1.001), 0.

    a.clock = Crossed()
    assert a._eval((np.zeros(4, dtype=int), np.full(4, 2)))[1]
    assert not a.events


@pytest.mark.parametrize("size,ls", [(50, 5), (150, 30)])
def test_ra_f2_one_generation(size, ls):
    _, cfg = configs()
    inst = fixture(cfg)
    s = RAMOMAF2(cfg, 7, pop_size=size, intensify_size=ls)
    assert s.cfg.get("recovery.model") == "f2"
    s.generations = 1
    out = s.schedule(inst)
    assert s.generation == 1 and s.evaluations == 2*size + ls
    assert s.feasible and out.order == s.events[-1][3].order
    for e in s.events:
        replay_event(cfg, inst, e)


def test_no_recoverable_chromosome_keeps_empty_event_log():
    _, cfg = configs()
    # Two one-slot hosts in a single domain. No room to recover a failed host.
    inst = fixture(cfg, n=2, capacity=1.)
    s = RAMOMAF2(cfg, seed=7, pop_size=6, intensify_size=1)
    s.generations = 1
    assert s.schedule(inst) is None
    assert not s.feasible and not s.events


@pytest.mark.parametrize("m_max,capacity", [(2, 1.), (1, 1.), (2, 20.)])
def test_joint_reserves_future_primaries(m_max, capacity):
    _, cfg = configs()
    inst = fixture(cfg, 8, capacity, tree=True)
    fac = get_factory(inst, cfg)
    rng = np.random.default_rng(2026)
    source = Solution(placement={i: [i] for i in range(8)}, mode=dict.fromkeys(range(8), False))
    active = 0
    for _ in range(256):
        cand = source.clone()
        removed = v3.few_removal(cand, rng)
        assert 1 <= len(removed) == len(set(removed)) <= 3
        repair = Repairer(inst, fac, cfg, 1000.)
        assert v3.joint_repair(inst, cand, removed, repair, m_max, rng, parent=source) is cand
        assert cand.order == topo_node_order(inst, cand, cfg)
        assert check_resource_feasibility(inst, cand) and check_fault_domain(inst, cand)
        assert all(cand.placement[i] == [i] for i in range(8) if i not in removed)
        assert all(1 <= len(cand.placement[i]) <= m_max for i in removed)
        active += sum(cand.mode.values())
    assert bool(active) == (capacity > 1 and m_max == 2)


def test_joint_heterogeneous_reservation_and_no_space():
    _, cfg = configs()
    inst = fixture(cfg, capacity=1.)
    inst.workflow.tasks[1].mem = 3.
    inst.continuum.nodes[1].mem_cap = 3.
    source = Solution(placement={i: [i] for i in range(4)}, mode=dict.fromkeys(range(4), False))
    rng = np.random.default_rng(2026)
    for available in (True, False):
        s = source.clone()
        _strip(s, [0, 1])
        if not available:
            inst.continuum.nodes[1].mem_cap = 2.
        rep = Repairer(inst, get_factory(inst, cfg), cfg, 1000.)
        repaired = v3.joint_repair(inst, s, [0, 1], rep, 2, rng, parent=source)
        if available:
            assert repaired is s and s.placement[1] == [1] and check_resource_feasibility(inst, s)
        else:
            assert repaired is None and 1 not in s.placement


class Short(v3.RCALNSV3):
    """Bound search by step count only in these micro-tests."""
    def _plan(self, instance):
        self.observed = []
        limit = 2 + int(self.v3.seed and self.v3.m_max > 1)
        for mode, r in islice(super()._plan(instance), limit):
            r.max_iter = 40
            self.observed.append(r)
            yield mode, r


@pytest.mark.parametrize("model", ["f2", None])
def test_v3_two_rounds_share_cache_only_within_run(model):
    lite, base = configs(model)
    inst = fixture(base, 8, tree=True)
    s = Short(lite, base, 7)
    s.schedule(inst)
    assert [r.mode for r in s.rounds] == ["ba_heft", "search", "search"]
    cache = s.observed[0].shared
    assert cache and all(r.shared is cache for r in s.observed)
    assert all(r.cfg.get("recovery.model") == model for r in s.observed)
    assert s.feasible
    for r in s.rounds:
        for e in r.events:
            replay_event(base, inst, e)
    s.schedule(inst)
    assert s.observed[0].shared is not cache


def test_no_restart_disables_inner_and_outer_and_no_r1_disables_seed_pruning():
    lite, base = configs()
    for cfg in (lite, base):
        cfg.data["alns"].update(r1=False, no_improve_stop=1)
    inst = fixture(base, 8, tree=True, window=.1)
    s = Short(lite, base, 7, options=v3.V3Options(restart=False))
    s.schedule(inst)
    assert [r.mode for r in s.rounds] == ["ba_heft", "search"]
    assert s.observed[-1].inner_restarts == s.observed[-1].restarts == 0
    assert all(not r.r1_enabled and r.r1_stats.attempts == 0 for r in s.observed)


def test_passive_and_no_guide_operators(monkeypatch):
    lite, base = configs()
    inst = fixture(base, 8, tree=True)
    seen = set()
    pick = v3.V3Round._roulette

    def observe(self, names, weights):
        seen.update(names)
        return pick(self, names, weights)

    monkeypatch.setattr(v3.V3Round, "_roulette", observe)
    opt = v3.V3Options(m_max=1, joint=False, few=False, guide=False)
    s = Short(lite, base, 7, options=opt)
    s.schedule(inst)
    assert not seen.intersection(("joint", "few", "violated", "promote"))
    assert seen == {"random", "criticality", "congested", "insert", "min_cost"}
    assert s.feasible and all(r.mode == "search" for r in s.rounds)
    assert all(not any(e[3].mode.values()) for r in s.rounds for e in r.events)


def test_feedback_off_keeps_the_pool_but_not_its_penalty(monkeypatch):
    lite, base = configs()
    inst = fixture(base, 8, tree=True, window=.1)
    objective = v3.V3Round._search_objective
    pooled = v3.V3Round.pooled
    penalties, rejected = [], []

    def watch_obj(self, obj, viol, cost, have):
        penalties.append(viol)
        return objective(self, obj, viol, cost, have)

    def watch_pool(self, *args):
        violation, key = pooled(self, *args)
        rejected.append(violation)
        return violation, key

    monkeypatch.setattr(v3.V3Round, "_search_objective", watch_obj)
    monkeypatch.setattr(v3.V3Round, "pooled", watch_pool)
    for feedback in (True, False):
        penalties.clear()
        rejected.clear()
        s = Short(lite, base, 7, options=v3.V3Options(feedback=feedback))
        s.schedule(inst)
        assert max(rejected) > 0
        assert (max(penalties) > 0) == feedback


def test_no_exact_keeps_final_verifier_and_no_seed_omits_ba_heft(monkeypatch):
    lite, base = configs()
    inst = fixture(base, 8, tree=True)
    original, calls = alns.estimate_rmax, []

    def watch(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(alns, "estimate_rmax", watch)
    for exact in (True, False):
        calls.clear()
        s = Short(lite, base, 7, options=v3.V3Options(seed=False, exact=exact))
        s.schedule(inst)
        assert bool(calls) != exact
        assert s.feasible and all(r.mode == "search" for r in s.rounds)
        for r in s.rounds:
            for e in r.events:
                replay_event(base, inst, e)
