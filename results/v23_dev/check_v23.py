"""Preflight using one training instance. Never writes benchmark records."""
from copy import deepcopy
from itertools import islice
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from results.v23_dev import panel_run_v23 as run
from results.v23_dev import analyze_v23 as stats
from results.v23_dev.verify_v23 import audit_record, verify_final
from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms.rc_alns_v23 import _Review, ReviewState, best_at
from gcnalns.experiments.budget_panel import Cutoff

CASE = "train_CyberShake_small_high_r5_loose_draw1_real"


def rejected(fn, reason):
    try:
        fn()
    except ValueError as e:
        if reason in str(e):
            return
        raise
    raise AssertionError(f"unexpected acceptance: {reason}")


def short_check(method, case):
    class Short(run.METHODS[method]):
        def _plan(self, inst):
            yield from islice(super()._plan(inst), 4)

    cfg, lite = run.load_config(run.pr.V12_CONFIG), run.pr._v2_config("V2-lite")
    for settings in (cfg, lite):
        settings.data["alns"]["max_iter"] = 100
    job = dict(case, method=method, offset=123, rho=None)
    inst = run.load_instance(run.ROOT / job["path"], cfg)
    s = Short(lite, cfg, job["offset"])
    proposals = []
    from gcnalns.algorithms.alns.solver import ALNS
    original = ALNS._quick_eval

    def tracked(solver, instance, sol, factory):
        proposals.append((solver.event_step, run.pr.deployment(sol)))
        return original(solver, instance, sol, factory)

    with patch.object(ALNS, "_quick_eval", tracked):
        record = run.record_job(job, inst, cfg, s, time.process_time())
    record = json.loads(json.dumps(record, allow_nan=False))
    audit_record(record)
    altered = deepcopy(record)
    altered["rows"][-1]["cost"] += 1
    rejected(lambda: audit_record(altered), "winner")
    assert len(s.rounds) == 4 and sum(r.iterations for r in s.rounds) == 300
    ordinary = [(r.seed, r.mode, r.iterations, r.hits, r.misses, r.r1_calls, r.r1_removed,
                 run.pr.deployment(r.final),
                 [(e[2], run.pr.deployment(e[3]), e[4]) for e in r.events]) for r in s.rounds]
    print(method, [r.mode for r in s.rounds], len(proposals), "quick evaluation calls")
    return (proposals, ordinary), inst, cfg, s


def test_boundaries(inst, cfg, scheduler):
    # A real deployment on controlled clock ticks, never stored in any panel.
    sol = scheduler.rounds[0].events[0][3].clone()
    price = verify_final(inst, sol, cfg)["cost"]
    collision = sol.clone()
    assert collision.placement[2] == [24, 11]
    collision.placement[2][-1] = 20
    collision.order = topo_node_order(inst, collision, cfg)
    rejected(lambda: verify_final(inst, collision, cfg), "fault-domain collision")
    broken = sol.clone()
    broken.order[24] = []
    rejected(lambda: verify_final(inst, broken, cfg), "node order mismatch")
    broken = sol.clone()
    broken.mode[2] = False
    rejected(lambda: verify_final(inst, broken, cfg), "inconsistent mode")

    class BoundaryClock:
        limits = [2.0]
        def read(self, *, stop=True):
            return (1.0 if stop else self.end), 0.0

    reviewer = _Review()
    reviewer.cfg, reviewer.clock, reviewer._instance = cfg, BoundaryClock(), inst
    reviewer.event_step, reviewer.round_no = 50, 2
    for end in (2.0, 2.001):
        reviewer.state, reviewer.clock.end = ReviewState(), end
        try:
            reviewer._review("check", sol, 0, 1, price+1)
        except Cutoff:
            pass
        else:
            raise AssertionError("deadline did not interrupt review")
        assert reviewer.state.attempted == 1
        assert reviewer.state.completed == len(reviewer.state.winners) == int(end == 2.0)
        assert best_at([], reviewer.state.winners, 1.99) is None
        assert (best_at([], reviewer.state.winners, 2.0) is not None) == (end == 2.0)


def test_segment():
    class WeightUpdate:
        def _update_weights(self, *args):
            pass

    class Batch(_Review, WeightUpdate):
        def _review(self, key, *args):
            chosen.append(key)

    chosen, b = [], Batch()
    b.events, b.state = [], ReviewState(best=10)
    b._verification_cache = {"cached": None}
    b.vio = {"violation": (2, None)}
    b._batch = {(k, k): (v, 100, None) for k, v in
                [("cached", 1), ("violation", 2), ("later", 6), ("first", 5), ("tie", 5)]}
    for _ in range(2):
        b._update_weights({}, {}, {})
    assert chosen == ["first"] and not b._batch


def test_thresholds():
    full = {str(c): dict(rate=dict(low=-0.99), cost=dict(point=-0.5, high=-0.01))
            for c in stats.RATES}
    groups = {g: dict(cost=dict(point=0.5)) for g in stats.SLA + stats.SOURCES}
    assert all(stats.decide(full, groups, dict(passed=True)).values())
    full["0.1"]["rate"]["low"] = -1.0
    full["2.0"]["cost"]["high"] = 0.0
    full["0.5"]["cost"]["high"] = 1.0
    groups["small"]["cost"] = None
    assert not any(stats.decide(full, groups, dict(passed=False)).values())


def main():
    if not __debug__:
        raise RuntimeError("preflight requires assertions")
    test_segment()
    test_thresholds()
    jobs = run.make_jobs()
    case = next(r for r in run.pr.read_panel() if r["iid"] == CASE)
    ref, _, _, _ = short_check("V2.2-floor", case)
    trajectory, inst, cfg, scheduler = short_check("V2.3", case)
    assert ref == trajectory
    assert scheduler.review.attempted <= 6
    test_boundaries(inst, cfg, scheduler)
    print("PASS: matching proposals, seeds, events, R1 and cache counts, JSON replay,",
          "invalid deployments and cost rejected, deadline boundaries checked")
    print(len(jobs), "jobs, nominal search CPU hours", sum(int(j["n"]) for j in jobs)*2/3600)


if __name__ == "__main__":
    main()
