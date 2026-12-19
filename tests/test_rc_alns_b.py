"""Budget wrapper invariants on generated fixtures only."""
from dataclasses import asdict
from types import SimpleNamespace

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
                                         [(e[2], asdict(e[3])) for e in solver.events]]))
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
