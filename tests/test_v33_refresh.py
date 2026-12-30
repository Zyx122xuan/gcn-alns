"""F4.2 search feedback versus a two-sided independent verification."""
from types import SimpleNamespace

import pytest

from gcnalns.algorithms.alns.solver import _ScreenCache
from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms.v33_refresh import refresh_pool
from gcnalns.config import load_f42_config
from gcnalns.core.fault_set import build_fault_set
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery_f4 import EPS, FastReplay, verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.core.verify_v11 import indexed, scenario_key
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import Cutoff


@pytest.fixture
def example():
    cfg = load_f42_config()
    nodes = {k: Node(k, 2. + k, 16., 16., 0., 0., 0., 1.,
                     "device" if k == 0 else "edge", str(k), cpu_util=0., mem_util=0.)
             for k in range(3)}
    tasks = {i: Task(i, 6. + i, ranku=10. - i) for i in range(6)}
    wf = Workflow("refresh", tasks, [(0, 1)], {(0, 1): 1.})
    meta = dict(revision="4.2", external={"0": [{"layer": "cloud", "mb": 3.}]},
                output_mb={str(i): float(i == 0) for i in tasks},
                resident_mem={str(i): .1 for i in tasks})
    inst = Instance("refresh", wf, Continuum(nodes, {}), 100., .1, {"f4": meta})
    sol = Solution({i: [i % 3] for i in tasks}, dict.fromkeys(tasks, False))
    sol.order = topo_node_order(inst, sol, cfg)
    sched = compute_schedule(inst, sol, get_factory(inst, cfg), cfg)
    cache = _ScreenCache()
    cache.pool.update(dict.fromkeys([("node", 0)] + [("node", k) for k in range(11, 20)]))
    rnd = SimpleNamespace(cfg=cfg, view=indexed(inst), clock=SimpleNamespace(read=lambda: None),
                          _verification_cache=cache, vio={"old": (0., None)},
                          _vio_pool_version={"old": 10}, last_fault=None, events=[])
    return rnd, inst, sol, sched


@pytest.mark.parametrize("late_io", [False, True])
def test_full_sweep_refreshes_top_five_even_when_io_is_worst(example, late_io):
    rnd, inst, sol, sched = example
    if late_io:
        rnd.cfg["recovery"]["delta_link_rec"] = 250.
    report = verify_f4(inst, sol, get_factory(inst, rnd.cfg), rnd.cfg, fast=False)
    faults = build_fault_set(inst, sol, sched)
    assert {f.kind for f in faults} == {"task", "node", "link", "external", "upload"}
    replay = FastReplay(rnd.view, sol, sched, rnd.cfg)
    expected_events = sum(1 for f in faults for _ in replay.screen_grid(f))
    scores = {}
    for f in faults:
        if f.kind in ("task", "node"):
            excess = max(report.per_fault_cmax[f.label()] - inst.deadline,
                         report.per_fault[f.label()] - inst.recovery_window)
            if excess > EPS:
                scores[scenario_key(sol, f)] = excess
    assert len(scores) > 5
    top = sorted(scores, key=scores.get, reverse=True)[:5]
    pool = rnd._verification_cache.pool
    old = list(pool)
    worst, key, events = refresh_pool(*example)
    assert worst == pytest.approx(-report.margin)
    assert key == (None if late_io else top[0])
    assert events == expected_events
    assert list(pool) == top + [k for k in old if k not in top][:5]
    assert rnd.last_fault == (sol, sched, top[0])
    assert not rnd.vio and not rnd._vio_pool_version and not rnd.events
    assert not rnd._verification_cache


def test_clean_sweep_counts_events_without_certifying_or_inventing_keys(example):
    rnd, inst, sol, _ = example
    report = verify_f4(inst, sol, get_factory(inst, rnd.cfg), rnd.cfg, fast=False)
    inst.recovery_window = report.r_max - EPS / 2
    old = rnd._verification_cache.pool.copy()
    worst, key, events = refresh_pool(*example)
    assert (worst, key) == (0., None) and events > 0
    assert rnd._verification_cache.pool == old and rnd.last_fault is None
    assert not rnd.vio and not rnd._vio_pool_version and not rnd.events


@pytest.mark.parametrize("final_check", [False, True])
def test_interrupted_refresh_never_partially_publishes(example, final_check):
    rnd, inst, sol, sched = example
    old = rnd._verification_cache.pool.copy()
    reads = 0
    limit = len(build_fault_set(inst, sol, sched)) + 2 if final_check else 4

    def read():
        nonlocal reads
        reads += 1
        if reads == limit:
            raise Cutoff

    rnd.clock.read = read
    with pytest.raises(Cutoff):
        refresh_pool(*example)
    assert rnd._verification_cache.pool == old and rnd.last_fault is None
    assert rnd.vio == {"old": (0., None)} and rnd._vio_pool_version == {"old": 10}
    assert not rnd.events
