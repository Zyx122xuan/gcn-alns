"""Budget wrapper invariants on generated fixtures only."""
from dataclasses import asdict
from types import SimpleNamespace
import pytest

from test_frozen_method import tiny

from gcnalns.algorithms import rc_alns_b as b
from gcnalns.algorithms.rc_alns import RCALNS
from gcnalns.algorithms.registry import get_scheduler
from gcnalns.core.model import Solution
from gcnalns.experiments.budget_panel import Clock, exact
from gcnalns.utils.provenance import content_hash


def test_round_seeds():
    assert b.round_seed("abc", 100, 1) == 100
    for k in (2, 3, 4):
        value = int(content_hash(["rc-alns-b-v1", "abc", 100, k]), 16) % (1 << 64)
        assert b.round_seed("abc", 100, k) == value == b.round_seed("abc", 100, k)
        assert b.round_seed("other", 100, k) != value


def test_cache_independence():
    def run(share):
        inst = tiny(1)
        cache = None
        history = []
        hits = 0
        for k in (1, 2, 3):
            solver = b._Start(seed=b.round_seed(inst.iid, 1, k))
            solver.events, solver.clock, solver.shared = [], Clock(1000), cache
            final = solver.schedule(inst)
            assert solver._verification_cache is None
            assert 0 < len(solver.iterations) <= solver.max_iter
            assert len(solver.miss_times) == solver.verification_misses
            assert len(solver.hit_times) == solver.verification_hits
            if share:
                cache = solver.shared
            hits += solver.verification_hits
            result = exact(inst, final, solver.cfg)
            history.append(content_hash([asdict(final), result["feasible"], result["cost"],
                                         [(e[2], asdict(e[3]), e[4]) for e in solver.events]]))
            assert all(0 <= e[4] <= len(solver.iterations) for e in solver.events)
        return history, hits

    shared, h = run(True)
    private, h0 = run(False)
    assert shared == private
    assert h > h0


def test_worse_round_and_cutoff(monkeypatch):
    now = [0.]
    monkeypatch.setattr(b.time, "process_time", lambda: now[0])
    first = Solution({0: [1]})
    def run(self, inst):
        now[0] += 1.
        self.clock.read()
        self.events.append((now[0], 0., 10. + now[0], first if now[0] == 1 else Solution()))
        return self.events[-1][3]
    monkeypatch.setattr(b._Start, "schedule", run)
    scheduler = get_scheduler("RC-ALNS-B")(seed=100)
    inst = SimpleNamespace(iid="unit", workflow=SimpleNamespace(num_tasks=2))
    assert scheduler.schedule(inst) == first
    assert scheduler.best_round == 1 and scheduler.cpu == 4.
    assert len(scheduler.rounds) == 4 and scheduler.rounds[-1].final is None
    assert b.best_at(scheduler.rounds, .5) == (None, None)


def test_late_exact_result_does_not_count(monkeypatch):
    now = [0.]
    monkeypatch.setattr(b.time, "process_time", lambda: now[0])
    def late(*args):
        now[0] = 2.01
        return SimpleNamespace(feasible=True), 1.
    monkeypatch.setattr(RCALNS, "_full_eval", late)
    monkeypatch.setattr(b._Start, "schedule", lambda s, i: s._full_eval(i, Solution(), None))
    scheduler = b.RCALNSBudget()
    inst = SimpleNamespace(iid="unit", workflow=SimpleNamespace(num_tasks=1))
    assert scheduler.schedule(inst) is None
    assert not scheduler.feasible and scheduler.best_round is None


def test_calibration_uses_paired_absolute_deviations():
    from gcnalns.experiments.run_budget_v2b import deviations

    def sample(n):
        return [dict(cpu=10., iterations=n)] * 3
    baseline = {"a": sample(100), "b": sample(100)}
    measured = {"b": sample(125), "a": sample(75)}
    for result in deviations(baseline, measured):
        assert result["iterations"] == .25
        assert result["cpu_per_iter"] > .25


def test_drift_and_crossings_never_block():
    from gcnalns.experiments.run_budget_v2b import compare_events, sample_states
    log = dict(first_cpu_end=23., old_cpu_end=10.)
    compare_events(log, [[2., 12.], [4., 11.]], [[18., 12., 5], [19., 11., 8]])
    sample_states(log, [(4., "cutoff", (True, 11.), (False, None)),
                        (18., "tick", (True, 11.), (True, 12.)),
                        (19., "tick", (True, 11.), (True, 11.))])
    assert log["flag_cpu"] and log["matched_ticks"] == 1
    assert [(r["historical_state"], r["current_state"]) for r in log["crossings"]] == [(2, 0), (2, 1)]
    assert log["crossings"][0]["feasibility_changed"] and log["crossings"][1]["cost_changed"]


def test_reject_cost_changes_and_state_regression():
    from gcnalns.experiments.run_budget_v2b import compare_events, sample_states, sequence
    log = dict(first_cpu_end=5., old_cpu_end=5.)
    with pytest.raises(RuntimeError, match="event count"):
        compare_events(log, [[1., 1.]], [])
    with pytest.raises(RuntimeError, match="event cost"):
        compare_events(log, [[1., 1.]], [[1., 1.0000000000000002, 1]])
    compare_events(log, [[1., 2.], [1.1, 1.]], [[1.09, 2., 1], [1.205, 1., 2]])
    with pytest.raises(RuntimeError, match="unknown state"):
        sample_states(log, [(1., "tick", (True, 1.5), (False, None))])
    with pytest.raises(RuntimeError, match="regression"):
        sample_states(log, [(1., "tick", (True, 2.), (True, 1.)),
                            (2., "cutoff", (True, 1.), (True, 2.))])
    assert sequence([[1., 2., 5]]) == sequence([[20., 2., 5]])
    assert sequence([[1., 2., 5]]) != sequence([[1., 2., 6]])


@pytest.mark.parametrize("complete,allowed", [
    ((False, False), True), ((False, True), True),
    ((True, False), False), ((True, True), False),
])
def test_shorter_run_must_be_truncated(complete, allowed):
    from gcnalns.experiments.run_budget_v2b import prefix_length
    a, b = complete
    if allowed:
        assert prefix_length([1], [1, 2], a, b) == 1
        assert prefix_length([1, 2], [1], b, a) == 1
    else:
        with pytest.raises(RuntimeError, match="event count"):
            prefix_length([1], [1, 2], a, b)


def test_prefix_step_and_state_validation():
    from gcnalns.experiments.run_budget_v2b import compare_events, compare_steps, sample_states
    log = dict(first_cpu_end=5., old_cpu_end=5., old_complete=False, first_complete=False)
    compare_events(log, [[1., 2.], [4., 1.]], [[3., 2., 6]])
    compare_steps(([[1., 2., 6], [4., 1., 8]], False), log)
    with pytest.raises(RuntimeError, match="step sequence"):
        compare_steps(([[1., 2., 5]], False), log)
    with pytest.raises(RuntimeError, match="unknown state"):
        sample_states(log, [(5., "cutoff", (True, 1.), (True, 2.))])
