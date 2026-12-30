"""F4.2 quick rejection, result completeness and shared entry points."""
from collections import OrderedDict

from gcnalns.algorithms.alns.solver import ALNS, _ScreenCache
from gcnalns.algorithms.longest_first import LongestFirst
from gcnalns.algorithms.registry import get_scheduler
from gcnalns.core.recovery import verify
from gcnalns.core.recovery_f4 import FastReplay, verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.experiments.verify_f4 import example


def test_requested_complete_report_cannot_hit_a_screen_only_cache_entry():
    inst, sol, cfg = example(f42=True, explicit_sla=True)
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    alg = ALNS(cfg)
    cache = alg._verification_cache = _ScreenCache()
    result, price = alg._full_eval(inst, sol, fac)
    assert result.feasible and price > 0. and result.screened
    assert not result.witnesses
    report = alg._verify_deployment(inst, sol, fac, base)
    assert alg.verification_misses == 2
    assert report.feasible and not report.screened
    assert report.witnesses["result_wait"]["value"] > 0.
    assert report.events > result.events
    assert (report.per_fault, report.per_fault_cmax) == (result.per_fault, result.per_fault_cmax)
    assert alg._verify_deployment(inst, sol, fac, base, pool=cache.pool) is report


def test_previously_failed_node_is_checked_first_then_rejected_immediately(monkeypatch):
    inst, sol, cfg = example(f42=True)
    fac = get_factory(inst, cfg)
    inst.recovery_window = 0.
    calls = []
    expected = FastReplay.at

    def record(self, f, t, right=False, *, trace=None):
        calls.append((f.kind, f.k, t, right))
        return expected(self, f, t, right, trace=trace)

    monkeypatch.setattr(FastReplay, "at", record)
    pool = OrderedDict([(("node", 2), None), (("task", 0, 0), None)])
    reject = verify(inst, sol, fac, cfg, feasibility_only=True, pool=pool)
    assert not reject.feasible and reject.failure_key == ("node", 2)
    assert calls[0] == ("node", 2, 0., False)
    assert all(kind == "node" and k == 2 and not right for kind, k, _, right in calls)
    assert calls[-1][2] == compute_schedule(inst, sol, fac, cfg).finish[2, 2]
    calls.clear()
    report = verify(inst, sol, fac, cfg)
    assert not report.feasible and any(right for *_, right in calls)
    assert len(calls) == report.events
    assert report == verify_f4(inst, sol, fac, cfg, fast=False)


def test_baseline_registered_without_adding_to_historical_lists():
    assert get_scheduler("Longest-First+R1") is LongestFirst
