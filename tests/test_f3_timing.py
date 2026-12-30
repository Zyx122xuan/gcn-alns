"""F3 timing tests with synthetic workflows, no solvers or external inputs."""
import random
from collections import OrderedDict

import pytest

from gcnalns.config import load_config
from gcnalns.core import recovery_ct as ct
from gcnalns.core.fault_set import Fault, build_fault_set
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import simulate_fault, verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory


def config():
    return ct.with_f3(load_config("config/frozen/rc_alns_v12_r3.yaml"))


def case(work, hosts, data=None, *, speeds=(1., 1., 1.), cfg=None, delays=None):
    cfg = cfg or config()
    tasks = {i: Task(i, w, ranku=len(work)-i) for i, w in enumerate(work)}
    workflow = Workflow("tiny", tasks, list(data or {}), data or {})
    nodes = {k: Node(k, speed, 100., 100., 0., 0., 0., 1., "cloud", str(k))
             for k, speed in enumerate(speeds)}
    inst = Instance("tiny", workflow, Continuum(nodes, {}), 1000., 1000.)
    sol = Solution(dict(enumerate(hosts)), {i: len(h) == 2 for i, h in enumerate(hosts)})
    fac = get_factory(inst, cfg)
    if delays is not None:
        fac.comm_delay = lambda a, b, size: delays.get(tuple(sorted((a, b))), 0.)
    return ct.Context(inst, sol, compute_schedule(inst, sol, fac, cfg), fac, cfg)


def expected(c, t, end, **fault):
    assert ct.replay(c, t, **fault) == pytest.approx(end, abs=1e-9)
    assert ct.replay_fast(c, t, **fault) == pytest.approx(end, abs=1e-9)


def test_pause_affects_unrelated_earlier_ranks_only_until_start():
    # First task is on an independent machine. It is delayed at zero even
    # though no lost copy or interrupted transfer feeds its queue.
    cfg = config()
    old = ct.with_f2(cfg)
    c = case([20., 2.], [[0], [1, 2]], cfg=cfg)
    assert cfg.get("recovery.model") == "f3"
    assert old.get("recovery.model") == "f2"
    expected(c, 0., 21., node=1)
    expected(c, 0.01, 20., node=1)
    expected(c, 0., 20.)  # no fault
    expected(c, 2., 20., copy=(1, 1))
    assert simulate_fault(c.inst, c.sol, c.base, Fault("node", k=1), c.fac, cfg) == 21.
    assert simulate_fault(c.inst, c.sol, c.base, Fault("node", k=1), c.fac, old) == 20.


def test_full_node_grid_includes_non_destination_starts_and_propagates_pause():
    # Node 1 has a backup elsewhere, so it has no recovery destinations.
    # At t=3, the next job on 0 is paused and propagates a delay to node 2.
    c = case([3., 6., 5., 4.], [[0], [0], [1, 2], [2]], {(1, 3): 1.},
             delays={(0, 2): 1.})
    f = Fault("node", k=1)
    assert ct.grid(c, 1) == [0., 3., 5.]
    initial, extra = ct._screen_node(c, f)
    assert initial == ct.replay(c, 0., node=1) and extra == [3., 5.]
    expected(c, 3., 15., node=1)
    expected(c, 3.001, 14., node=1)
    assert ct.simulate(c, f) == ct.simulate_all_times(c, 1, ct.replay) == 15.


@pytest.mark.parametrize("impl", ["v1", "v1.1"])
def test_new_destination_cannot_prefetch_and_changes_verdict(impl):
    cfg = config()
    cfg.data["verifier_impl"] = impl
    c = case([1., 10.], [[0], [1]], {(0, 1): 1.}, cfg=cfg, delays={(0, 1): .4, (0, 2): 6.})
    # Original target and producer cannot fit another task. Only node 2
    # remains. Its new transfer starts after detection (1) and planning (.5).
    for k in (0, 1):
        c.nodes[k].cpu_cap = 1.
    c.inst.deadline, c.inst.recovery_window = 25., 12.
    expected(c, 11.4, 11.4+1.5+6.+10., node=1)
    expected(c, 11.4, 11.4+1.5+6.+10., copy=(1, 1))
    old = verify(c.inst, c.sol, c.fac, ct.with_f2(cfg), c.base)
    assert old.feasible and old.c_worst == pytest.approx(22.9)
    new = verify(c.inst, c.sol, c.fac, cfg, c.base)
    assert not new.feasible and new.c_worst == pytest.approx(28.9)
    pool = OrderedDict()
    quick = verify(c.inst, c.sol, c.fac, cfg, c.base, feasibility_only=True, pool=pool)
    assert not quick.feasible
    if impl == "v1.1":
        # Either the failed copy or its whole node witnesses this violation.
        assert len(pool) == 1 and next(iter(pool)) in {("task", 1, 0), ("node", 1)}


def test_local_source_original_target_and_control_edge_are_exempt():
    # Worker 1 receives data for the first attempt and reruns on the same
    # machine after a copy fault. It need not download the input again.
    c = case([1., 10.], [[0], [1]], {(0, 1): 1.}, delays={(0, 1): 6.})
    for k in (0, 2):
        c.nodes[k].cpu_cap = 1. if k == 0 else 0.
    expected(c, 17., 17.+1.5+10., copy=(1, 1))
    # Host 2 has a local copy. Its local read was already possible at t=1.
    c = case([1., 10.], [[0, 2], [1]], {(0, 1): 1.},
             delays={(0, 1): .4, (1, 2): 1., (0, 2): 6., (2, 2): .1})
    c.nodes[0].cpu_cap = 1.
    expected(c, 11.4, 11.4+1.5+10., node=1)
    # Control signals incur the modeled latency but no positive data fetch.
    c = case([1., 10.], [[0], [1]], {(0, 1): 0.}, delays={(0, 1): .4, (0, 2): 6.})
    c.nodes[0].cpu_cap = 1.
    expected(c, 11.4, 11.4+1.5+10., node=1)


def test_link_retransmission_and_global_detection_both_bound_start():
    cfg = config()
    cfg.data["recovery"]["delta_detect"] = 5.
    c = case([1., 1.], [[0], [1]], {(0, 1): 1.}, cfg=cfg, delays={(0, 1): 1.})
    assert c.base.input_sources == {(0, 1, 1): 0}
    expected(c, 2., 2.+5.+1., link=(0, 1, 1))
    cfg.data["recovery"]["delta_link_rec"] = 6.
    expected(c, 2., 2.+6.+1.+1., link=(0, 1, 1))
    with pytest.raises(ValueError, match="F3 link"):
        ct.simulate(c, Fault("link", i=0, j=1, k=2, l=1))


def test_explicit_capacity_policy_checked_even_with_supplied_schedule():
    cfg = config()
    c = case([1.], [[0]], cfg=cfg)
    cfg.data["resources"] = {"utilization": "separate"}
    with pytest.raises(ValueError, match="cpu_util"):
        compute_schedule(c.inst, c.sol, c.fac, cfg)
    with pytest.raises(ValueError, match="cpu_util"):
        verify(c.inst, c.sol, c.fac, cfg, c.base)
    for node in c.nodes.values():
        node.cpu_util = node.mem_util = 0.
    assert verify(c.inst, c.sol, c.fac, cfg, c.base).feasible
    cfg.data["resources"]["utilization"] = "shared"
    with pytest.raises(ValueError, match="Reload.*shared"):
        compute_schedule(c.inst, c.sol, c.fac, cfg)
    with pytest.raises(ValueError, match="Reload.*shared"):
        verify(c.inst, c.sol, c.fac, cfg, c.base)
    del cfg.data["resources"]["utilization"]
    assert verify(c.inst, c.sol, c.fac, cfg, c.base).feasible


def test_fast_equals_reference_at_every_event_in_seeded_small_dags():
    rng = random.Random(941)
    for _ in range(25):
        cfg = config()
        cfg.data["recovery"]["delta_detect"] = rng.choice([0., .5, 2., 8.])
        work = [rng.choice([.1, 1., 1.+1e-10, 3.]) for _ in range(8)]
        hosts = [rng.sample(range(4), rng.randint(1, 2)) for _ in work]
        data = {(i, j): rng.choice([0., 1., 100.]) for j in range(len(work))
                for i in range(j) if rng.random() < .3}
        c = case(work, hosts, data, speeds=(1., 1., 2., .5), cfg=cfg)
        for f in build_fault_set(c.inst, c.sol, c.base):
            if f.kind == "node":
                for t in ct.grid(c, f.k):
                    assert ct.replay_fast(c, t, node=f.k) == ct.replay(c, t, node=f.k)
            assert ct.simulate(c, f) == ct.simulate(c, f, ct.replay)
        slow = ct.with_f3(cfg)
        slow.data["verifier_impl"] = "v1"
        ref = verify(c.inst, c.sol, c.fac, slow)
        assert ref.feasible
        assert verify(c.inst, c.sol, c.fac, cfg) == ref
        assert verify(c.inst, c.sol, c.fac, cfg, feasibility_only=True) == ref
