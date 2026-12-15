import math
from copy import deepcopy

import pytest
import scripts.v4_upper as upper

from scripts.v4_upper import Probe, passes, winner, promote, sample_steps, REPAIR_OPS
from test_v4_worst_node import setup_case


def test_integer_gate():
    assert not passes(520, 500, 520)
    assert passes(521, 500, 521)
    assert not passes(521, 500, 522)


def test_greedy_stable_promotion():
    assert winner([math.inf, math.inf]) == 0
    assert winner([math.inf, 4, 5]) == 1
    assert winner([1., 1.-1e-10, 3.]) == 0
    assert winner([2., 1., 1.]) == 1
    assert promote([1,2,3,4,5,6,7], 4) == [5,1,2,3,4,6,7]


def test_sample_quarters_and_fill():
    assert sample_steps(list(range(1, 101)), 100) == [1,25,26,50,51,75,76,100]
    assert sample_steps([2,3,4,5], 50) == [2,3,4,5]
    a = sample_steps(list(range(1,20)), 100)
    assert a == sample_steps(list(range(1,20)), 100)
    assert len(set(a)) == 8


@pytest.mark.parametrize("repair", list(REPAIR_OPS))
def test_branch_isolation_and_reuse(repair):
    inst, cfg, sol, fac, base, res = setup_case()
    solver = Probe(cfg, 2, False)
    solver._verification_cache = {}
    solver._order_sensitive_resources = False
    old = deepcopy(sol)
    state = deepcopy(solver.rng.bit_generator.state)
    args = (inst, 1, sol, base, res, 0, repair, [0,1,3], 1)
    j = solver.compare(*args)
    misses = solver.counts["extra_misses"]
    assert misses >= 1
    assert solver.compare(*args) == j
    assert solver.counts["extra_misses"] == misses
    assert solver.counts["queries"] == 6
    assert solver.rng.bit_generator.state == state
    assert solver._verification_cache == {}
    assert solver.verification_hits == solver.verification_misses == 0
    assert sol == old


@pytest.mark.parametrize("q", [1, 2, 3, 4])
def test_trigger_and_removal_count(monkeypatch, q):
    inst, cfg, sol, fac, base, res = setup_case()
    solver = Probe(cfg, 0, False)
    solver.repair = "insert"
    monkeypatch.setattr(upper, "_q", lambda *args: q)
    monkeypatch.setattr(upper, "worst_node", lambda *args: 0)
    order = [e.task for e in upper.rank_candidates(inst, sol, base, res, 0, fac, cfg, {})]
    calls = []
    def compare(*args):
        calls.append(args[-3:])
        return 2
    monkeypatch.setattr(solver, "compare", compare)
    removed = solver._destroy("worst_node", inst, sol, fac, None)
    assert calls == ([("insert", order, q)] if q < len(order) else [])
    assert removed == (promote(order, 2)[:q] if q < len(order) else order)
    assert not set(removed).intersection(sol.placement)


def test_pilot_search_unchanged():
    inst, cfg, *rest = setup_case()
    cfg["alns"].update(max_iter=80, verification_cache=True, worst_node_removal=True)
    plain, pilot = upper.ALNS(cfg, 3), Probe(cfg, 3, True)
    assert plain.schedule(inst) == pilot.schedule(inst)
    assert plain.rng.bit_generator.state == pilot.rng.bit_generator.state
    assert (plain.verification_hits, plain.verification_misses) == (pilot.verification_hits, pilot.verification_misses)
    assert pilot._verification_cache is None
