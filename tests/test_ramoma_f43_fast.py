"""Fast RA-MOMA evaluation contracts on tiny synthetic workflows."""
from inspect import signature
import math

import pytest

from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.algorithms.ba_rules_f42 import BAHeftBestOfThree, BAHeftR1
from gcnalns.algorithms.longest_first import LongestFirst
from gcnalns.algorithms.longest_first_search import LongestFirstSearch
from gcnalns.core import recovery_f4
from gcnalns.core.cost import compute_cost
from gcnalns.core.fault_set import build_fault_set
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import Clock
from gcnalns.experiments.verify_f4 import example
from gcnalns.reproductions import ra_moma_f2 as ra


def fixture(**profile):
    inst, sol, cfg = example(**profile)
    inst.meta["f4"]["external"]["0"] = [
        dict(layer="cloud", mb=30., files_bytes=[20_000_000, 10_000_000])]
    a = ra.RAMOMAF2(cfg)
    a.clock, a.evaluations, a.events = Clock(100), 0, []
    a.instance, a.factory = inst, get_factory(inst, a.cfg)
    a.verifier = ALNS(a.cfg)
    a.verifier._verification_cache = {}
    return a, sol


@pytest.mark.parametrize("profile", ["f42", "f43"])
def test_full_fault_scan_after_nominal_miss_and_exact_boundary(profile, monkeypatch):
    a, sol = fixture(**{profile: True})
    inst = a.instance
    sched = compute_schedule(inst, sol, a.factory, a.cfg)
    faults = build_fault_set(inst, sol, sched)
    seen = []
    original = ra.fault_peaks

    def observe(replay, fault):
        seen.append(fault)
        return original(replay, fault)

    monkeypatch.setattr(ra, "fault_peaks", observe)
    assert a.fast
    inst.deadline, inst.recovery_window = .1, 0.
    ref = recovery_f4.verify_f4(inst, sol, a.factory, a.cfg, fast=False)
    for d, w, ok in [(.1, 0., False), (ref.c_worst, ref.r_max, True),
                     (ref.c_worst - 2e-9, ref.r_max, False), (ref.c_worst, ref.r_max - 2e-9, False)]:
        seen.clear()
        inst.deadline, inst.recovery_window = d, w
        a.fast = True
        fast = a._verify_candidate(sol, sched)
        assert seen == faults
        assert (fast.c_worst, fast.r_max, fast.feasible) == (ref.c_worst, ref.r_max, ok)
        obj = a._objectives(sol)
        assert obj[1] == ok and seen == faults
        a.fast = False
        assert obj == a._objectives(sol)
        assert a._verify_candidate(sol, sched).events == ref.events
    assert a.verifier.verification_hits == a.verifier.verification_misses == 8


def test_capacity_gradient_structure_and_cache_scope(monkeypatch):
    a, sol = fixture(f43=True)
    inst = a.instance
    inst.deadline = inst.recovery_window = 500.
    assert a._objectives(sol)[1]
    assert a._objectives(sol)[1] and a.verifier.verification_hits == 1
    a.cfg["f4"]["external_retry"] = "request"
    assert a._objectives(sol)[1] and a.verifier.verification_misses == 2
    bad = sol.clone()
    bad.mode[0] = True
    assert math.isinf(a._objectives(bad)[2])
    bad = sol.clone()
    bad.order = {0: [2, 1, 0]}
    assert math.isinf(a._objectives(bad)[2])

    inst.continuum.nodes[0].cpu_cap = .5
    monkeypatch.setattr(ra, "fault_peaks", lambda *_: pytest.fail("over-capacity replay"))
    score = a._objectives(sol)
    assert math.isinf(score[0][2]) and not score[1]
    assert score[2] == ra.capacity_violation(inst, sol) > 0
    assert score == a._objectives(sol) and a.verifier.verification_hits == 2
    a.fast = False
    assert score == a._objectives(sol)


def test_other_models_keep_old_evaluation(monkeypatch):
    a, sol = fixture(f41=True)
    monkeypatch.setattr(ra, "FastReplay", lambda *_: pytest.fail("F4.1 took F4.2 path"))
    objective = a._objectives(sol)
    a.fast = False
    assert objective == a._objectives(sol)


def test_fast_reuses_schedule_and_does_not_construct_full_report(monkeypatch):
    a, sol = fixture(f43=True)
    monkeypatch.setattr(a.verifier, "_verify_deployment", lambda *_: pytest.fail("full report"))
    monkeypatch.setattr(recovery_f4, "compute_schedule", lambda *_: pytest.fail("scheduled twice"))
    a.verifier._verification_cache = None
    assert a._objectives(sol) == a._objectives(sol)
    assert a.verifier.verification_misses == 2 and not a.verifier.verification_hits


def test_other_pilot_baselines_and_r1_only_check_feasibility(monkeypatch):
    from results.v3_dev.run_t1 import branch

    inst, _, cfg = example(f43=True)
    inst.deadline, inst.recovery_window = 100., 100.
    real = recovery_f4.verify_f4
    calls = []

    def observe(*args, **kwargs):
        bound = signature(real).bind(*args, **kwargs)
        bound.apply_defaults()
        assert bound.arguments["feasibility_only"] and bound.arguments["fast"]
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(recovery_f4, "verify_f4", observe)
    monkeypatch.setattr(LongestFirstSearch, "_layouts",
                        lambda self, inst, fac: iter([ba_heft(inst, cfg, backup=False)]))
    for method in (LongestFirst, LongestFirstSearch, BAHeftR1, BAHeftBestOfThree):
        calls.clear()
        method(cfg).schedule(inst)
        assert calls
    calls.clear()
    sol, fac = ba_heft(inst, cfg), get_factory(inst, cfg)
    price = compute_cost(inst, sol, compute_schedule(inst, sol, fac, cfg), fac, cfg).total
    events, stats = branch(inst, cfg, [(0., 0., price, sol, 1)], 6., False)
    assert stats["trials"] == len(calls) > 0 and events
