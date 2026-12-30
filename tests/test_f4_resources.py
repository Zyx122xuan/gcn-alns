"""Constructive and fixed-candidate checks only. No timed search runs."""
from collections import OrderedDict

import numpy as np
import pytest

from gcnalns.algorithms.alns.insertion import Repairer
from gcnalns.algorithms.alns.operators import repair_insert, repair_min_cost
from gcnalns.algorithms.alns.solver import ALNS, _ScreenCache
from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.algorithms.heft import HEFT
from gcnalns.algorithms.placement import PlacementLoad, candidate_f4
from gcnalns.algorithms.rc_alns_v2 import Start, _record_failed_pool_key
from gcnalns.algorithms.rc_alns_v3 import joint_repair
from gcnalns.algorithms.replicas import add_active_replicas, footprint
from gcnalns.config import load_f4_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.resources_f4 import fits_f4, usage_f4
from gcnalns.core.schedule_eval import check_resource_feasibility, compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.reproductions.ra_moma_f2 import RAMOMAF2, capacity_violation


def tiny(count=3, memory=6.):
    cfg = load_f4_config()
    tasks = {i: Task(i, 10., 2., 2.) for i in range(count)}
    edges = [(i, i + 1) for i in range(count - 1)]
    wf = Workflow("chain", tasks, edges, {e: 10. for e in edges})
    nodes = {k: Node(k, 10. if k == 0 else 5., 2., memory, 0., 0., 0., 1.,
                     layer, str(k), cpu_util=0., mem_util=0.)
             for k, layer in enumerate(("cloud", "device"))}
    meta = {"f4": {"resident_mem": {str(i): 1. for i in tasks},
                   "external": {}, "output_mb": {str(i): 10. for i in tasks}}}
    inst = Instance("tiny", wf, Continuum(nodes, {}), 50., 20., meta)
    return cfg, inst, get_factory(inst, cfg)


def test_usage_releases_serial_working_set_but_not_resident_memory():
    _, inst, _ = tiny(memory=5.)
    assert usage_f4(inst, []) == (0., 0.)
    assert usage_f4(inst, [0, 1, 2]) == (2., 5.)
    assert fits_f4(inst, 0, iter([0, 1, 2]))
    assert not fits_f4(inst, 0, (0, 1, 2, 0))
    load = PlacementLoad(inst)
    inst.workflow.tasks[1].mem = 3.
    load.add(0, 0)
    load.add(1, 0)
    assert not load.fits(2, 0)
    load.remove(1, 0)
    assert load.mem[0] == 3. and load.fits(2, 0)
    inst.workflow.tasks[2].resource = 2.1
    assert not load.fits(2, 0)
    inst.workflow.tasks[2].mem = float("nan")
    with pytest.raises(ValueError):
        load.fits(2, 0)


def test_ba_reserves_future_primaries_in_real_host_slots():
    cfg, inst, _ = tiny(memory=4.)
    sol = ba_heft(inst, cfg)
    assert check_resource_feasibility(inst, sol)
    assert sum(map(len, sol.placement.values())) == 4
    assert capacity_violation(inst, sol) == 0
    assert RAMOMAF2(cfg).name == "RA-MOMA-F4"
    assert footprint(inst, sol) == ({0: 2., 1: 2.}, {0: 4., 1: 4.})
    inst.continuum.nodes[0].mem_cap = 3.
    assert not check_resource_feasibility(inst, sol)
    assert capacity_violation(inst, sol) == pytest.approx(1. / 3.)


def test_heft_and_ba_respect_external_input_and_commit_time():
    cfg, inst, _ = tiny(count=1)
    assert HEFT(cfg).schedule(inst).placement[0] == [0]
    inst.meta["f4"]["external"]["0"] = [{"layer": "device", "mb": 200.}]
    assert HEFT(cfg).schedule(inst).placement[0] == [1]
    assert ba_heft(inst, cfg, backup=False, cheap=True).placement[0] == [1]
    cfg["f4"]["io"]["stores"]["device"]["write_latency_s"] = 50.
    assert HEFT(cfg).schedule(inst).placement[0] == [0]
    assert ba_heft(inst, cfg, backup=False).placement[0] == [0]


@pytest.mark.parametrize("repair", [repair_insert, repair_min_cost, joint_repair])
def test_repairs_preserve_serial_capacity_and_nominal_io(repair):
    cfg, inst, fac = tiny(memory=5.)
    parent = ba_heft(inst, cfg)
    assert all(len(h) == 2 for h in parent.placement.values())
    sol = parent.clone()
    sol.placement.pop(1)
    sol.mode.pop(1)
    r = Repairer(inst, fac, cfg, 0.)
    if repair is joint_repair:
        assert repair(inst, sol, [1], r, 2, np.random.default_rng(4), parent=parent) is sol
    else:
        repair(inst, sol, [1], r, 2)
    assert check_resource_feasibility(inst, sol)
    add_active_replicas(inst, sol, {1}, 2, cfg)
    assert sol.is_active(1)
    repair_insert(inst, sol, [], r, 2)
    b = compute_schedule(inst, sol, fac, cfg)
    for (i, k), end in b.finish.items():
        assert r.commits[i][k] == pytest.approx(end)
    price = sum(candidate_f4(inst, cfg, i, k, r.commits).price for i, k in b.finish)
    assert price == pytest.approx(compute_cost(inst, sol, b, fac, cfg).total)


def test_f4_scope_includes_resident_memory_and_external_data():
    cfg, inst, fac = tiny()
    alg = ALNS(cfg)
    alg._verification_cache = {}
    sol = ba_heft(inst, cfg)

    def check():
        return alg._verify_deployment(inst, sol, fac, compute_schedule(inst, sol, fac, cfg))

    assert check().feasible and check().feasible and alg.verification_hits == 1
    inst.meta["f4"]["resident_mem"]["0"] = 5.
    assert not check().feasible
    inst.meta["f4"]["resident_mem"]["0"] = 1.
    inst.meta["f4"]["external"]["0"] = [{"layer": "device", "mb": 100000.}]
    assert not check().feasible
    assert alg.verification_hits == 1


@pytest.mark.parametrize("deadline,window", [(1.5, 50.), (50., .2)])
def test_pool_detects_deadline_and_resumption_independently(deadline, window):
    cfg, inst, fac = tiny(count=1)
    inst.deadline, inst.recovery_window = deadline, window
    sol = Solution(placement={0: [0]}, mode={0: False})
    base = compute_schedule(inst, sol, fac, cfg)
    r = Start(cfg)
    r.view = inst
    r._verification_cache = _ScreenCache()
    r._verification_cache.pool = OrderedDict([(("node", 0), None)])
    violation, key = r.pooled(inst, sol, base, window, fac)
    assert key == ("node", 0) and violation > 0
    assert not r._quick_eval(inst, sol, fac)[5]


def test_unpooled_read_failure_never_inherits_an_old_node_violation():
    cfg, inst, fac = tiny(count=1)
    inst.recovery_window = 2.5
    inst.meta["f4"]["external"] = {"0": [{"layer": "device", "mb": 1.}]}
    sol = Solution({0: [0]}, {0: False})
    r = Start(cfg)
    r._verification_cache = _ScreenCache()
    pool = r._verification_cache.pool
    pool[("node", 0)] = None
    base = compute_schedule(inst, sol, fac, cfg)
    rejected = r._verify_deployment(inst, sol, fac, base, pool=pool)
    e = [None] * 7
    _record_failed_pool_key(r, sol, e, rejected)
    assert not rejected.feasible and rejected.failure_key is None
    assert e[6] is None and list(pool) == [("node", 0)]
