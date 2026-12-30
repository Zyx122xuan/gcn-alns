"""Test timing and stop logic with fake clocks. No V3 or benchmark run."""
from types import SimpleNamespace as NS

import pytest

from gcnalns.config import load_f42_config
from gcnalns.experiments import time_f42 as timing
from gcnalns.experiments.budget_panel import Cutoff


def _clock(monkeypatch):
    ticks = NS(cpu=50., wall=120.)
    monkeypatch.setattr(timing, "time", NS(process_time=lambda: ticks.cpu,
                                           perf_counter=lambda: ticks.wall))
    clock = NS(start=ticks.cpu, wall=ticks.wall, limits=[10., 50., 200.])
    return ticks, clock


def test_timing_partial_r1_is_counted_without_extending_budget(monkeypatch):
    ticks, clock = _clock(monkeypatch)
    ticks.cpu += 198.
    ticks.wall += 230.
    entry = {}

    def interrupted():
        ticks.cpu += 3.
        ticks.wall += 4.
        raise Cutoff

    with pytest.raises(Cutoff):
        timing._observe_r1(interrupted, clock, entry)()
    assert entry == dict(start_cpu_s=198., end_cpu_s=201., cpu_s=3.,
                         in_budget_cpu_s=2., start_wall_s=230., end_wall_s=234.,
                         wall_s=4., returned=False, completed_in_budget=False)
    assert clock.limits == [10., 50., 200.]


@pytest.mark.parametrize("seed_only,first,another,expected", [
    (True, 2., None, "seed_only"),
    (False, 21., None, "r1_over_10_percent"),
    (False, 20., 1., "r1_over_10_percent"),
    (False, 1., None, "seed_not_verified_or_not_pruned"),
])
def test_preflight_and_cumulative_cutoff(monkeypatch, seed_only, first, another, expected):
    ticks, clock = _clock(monkeypatch)
    solver = timing._TimedV3(load_f42_config(), timing.DEFAULT_SEED, seed_only=seed_only)
    solver.clock = clock

    class FakeRound:
        events = [True] if first != 1. else []

        def _postprocess(self, n):
            ticks.cpu += n
            ticks.wall += 2. * n
            return n

    def fake_plan(self, inst):
        yield timing.SEED, FakeRound()
        yield "search", FakeRound()
        pytest.fail("A further search round should never start")

    monkeypatch.setattr(timing.RCALNSV3, "_plan", fake_plan)
    starts = []
    for mode, cur in solver._plan(None):
        starts.append(mode)
        n = first if mode == timing.SEED else another
        if cur.events:
            assert cur._postprocess(n) == n
    assert solver.stop_reason == expected
    assert starts == [timing.SEED] + (["search"] if another is not None else [])
    assert clock.limits[-1] == 200.


def test_search_iterations_exclude_seed_and_after_cutoff():
    def round_(k, mode, start, end, returned=True):
        return NS(k=k, mode=mode, start=start, end=end, seed=970,
                  r1_calls=1, r1_removed=1, final=True if returned else None)

    seed = dict(cpu_s=16., wall_s=19., completed_in_budget=True, in_budget_cpu_s=16.)
    extra = dict(cpu_s=4.1, wall_s=5., completed_in_budget=False, in_budget_cpu_s=4.)
    fake = NS(cpu=200.1, runtime=240., stop_reason=None, feasible=True,
              clock=NS(limits=[10., 50., 200.]), iterations=[25., 98., 160., 200., 200.1],
              rounds=[round_(1, timing.SEED, 0., 17.), round_(2, "search", 17., 98.),
                      round_(3, "search", 98., 200.1, False)],
              r1_intervals=[seed, {}, extra])
    report = timing.summarize(fake, intervals=True)
    assert report["seed_r1_target_met"] and not report["total_r1_target_met"]
    assert report["total_r1_cpu_s"] == 20.1 and report["total_r1_in_budget_cpu_s"] == 20.
    assert report["overrun_cpu_s"] == pytest.approx(.1)
    assert [row["round"] for row in report["r1_intervals"]] == [1, 3]
    assert report["search_rounds_started"] == 2
    assert report["search_rounds_completed"] == 1
    assert report["search_iterations_completed"] == 4
    assert report["iterations_completed_after_cutoff"] == 1


def test_short_input_does_not_change_the_budget():
    inst = NS(meta={"f4": {"revision": "4.2"}}, workflow=NS(num_tasks=10))
    with pytest.raises(ValueError, match="100-task"):
        timing.measure(inst, load_f42_config(), "v3")
