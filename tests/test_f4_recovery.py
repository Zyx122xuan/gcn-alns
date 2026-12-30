"""F4 hand calculations and event bounds on tiny fixed plans. No search."""
import math
import random
from collections import OrderedDict

import pytest

from gcnalns.config import load_f4_config, load_f3_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.fault_set import Fault, build_fault_set
from gcnalns.core.model import Instance, Node, Continuum, Workflow, Task, Solution
from gcnalns.core.recovery import effective_budget, verify, simulate_fault
from gcnalns.core.recovery_f4 import Replay, simulate_fault_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory


def tiny(durations, hosts, *, speeds=(1., 1., 1.), layers=None, data=None, inputs=None,
         outputs=None, commit=0., read=0., deadline=200., window=50.):
    cfg = load_f4_config()
    for store in cfg["f4"]["io"]["stores"].values():
        store.update(write_latency_s=commit, read_latency_s=read)
    cfg["f4"]["io"]["control_s"] = 0.
    tasks = {i: Task(i, p, ranku=len(durations) - i) for i, p in enumerate(durations)}
    wf = Workflow("fixed", tasks, list(data or {}), data or {})
    nodes = {k: Node(k, speed, 10., 10., 0., 0., 0., 1.,
                     layers[k] if layers else "cloud", str(k), cpu_util=0., mem_util=0.)
             for k, speed in enumerate(speeds)}
    output = {str(i): max([0.] + [mb for (p, _), mb in (data or {}).items() if p == i])
              for i in tasks}
    output.update(outputs or {})
    fields = dict(output_mb=output, external=inputs or {}, resident_mem={str(i): 0. for i in tasks})
    inst = Instance("fixed", wf, Continuum(nodes, {}), deadline, window, {"f4": fields})
    sol = Solution(dict(enumerate(hosts)), {i: len(ks) == 2 for i, ks in enumerate(hosts)})
    fac = get_factory(inst, cfg)
    b = compute_schedule(inst, sol, fac, cfg)
    return Replay(inst, sol, b, cfg), fac


def test_independent_resumption_and_deadline_and_two_sides():
    # Retrying takes 1.5s before execution restarts. Its execution takes
    # another 10s. A long job is not automatically impossible under W=2.
    c, fac = tiny([10.], [[0]], window=2., deadline=22.)
    r = verify(c.inst, c.sol, fac, c.cfg)
    assert r.feasible
    assert (r.c_base, r.c_worst, r.r_max, r.worst_result_wait) == (10., 21.5, 1.5, 11.5)
    assert r.worst_delay == r.avg_recovery == 11.5 and r.recovery_cost == 0
    assert r.margin == .5
    assert r.witnesses["completion"]["time"] == 10.
    assert r.per_fault["task(t0@n0)"] == 1.5
    assert effective_budget(c.inst, 21.99) == 2.
    assert simulate_fault(c.inst, c.sol, c.b, Fault("task", 0, k=0), fac, c.cfg) == 21.5
    c.inst.deadline = 21.
    assert not verify(c.inst, c.sol, fac, c.cfg).feasible
    c.inst.deadline, c.inst.recovery_window = 50., 1.
    pool = OrderedDict()
    assert not verify(c.inst, c.sol, fac, c.cfg, feasibility_only=True, pool=pool).feasible
    assert ("task", 0, 0) in pool
    assert verify(c.inst, c.sol, fac, c.cfg).margin == -.5


def test_copy_finished_or_just_started_and_handover():
    c, fac = tiny([8.], [[0, 1]], speeds=(1., 8. / 9.))
    f = Fault("task", 0, k=0)
    assert c.at(f, 1.).resume == 2.
    assert c.at(f, 1.).result_wait == 8.
    assert c.at(f, 8.).resume == 1.  # committed before acknowledgement
    assert simulate_fault_f4(c.inst, c.sol, c.b, f, fac, c.cfg) == (9., 2.)
    r = verify(c.inst, c.sol, fac, c.cfg)
    assert r.worst_result_wait == 9.
    assert r.witnesses["result_wait"]["side"] == "right"
    assert c.at(Fault("node", k=1), 8.5).resume == 0.
    assert c.at(Fault("node", k=0), 0.).resume == 0.
    assert c.at(Fault("node", k=0), 0., right=True).resume == 2.


def test_detection_respects_other_queues_and_missing_inputs():
    # At t=.25, the independent .5s dispatch is valid. The child was
    # scheduled at .8s but its only producer failed before commit.
    c, _ = tiny([.8, .5, 4., .5, 1.], [[0], [1], [1], [2], [2]],
                data={(0, 3): 0.})
    f, trace = Fault("node", k=0), {}
    assert c.b.start[3, 2] == .8
    c.at(f, .25, trace=trace)
    assert trace["frozen"] == {(1, 1), (2, 1)}
    assert trace["start"][2, 1] == .5
    assert trace["start"][3, 2] >= trace["finish"][0][trace["recovered"][0]]
    assert trace["start"][4, 2] >= trace["finish"][3][2]


def test_shifted_start_is_a_two_sided_breakpoint():
    c, _ = tiny([4., 2., 10.], [[0], [1], [1]], speeds=(1., 1.))
    f = Fault("node", k=0)
    assert {(1., False), (1., True)} <= set(c.grid(f))
    left, right = c.at(f, 1.), c.at(f, 1., True)
    assert left.resume == 1.5
    assert right.resume == 11.
    assert right.end == 16.


def test_acknowledged_output_survives_node_failure_and_inflight_write_does_not():
    c, _ = tiny([2., 1.], [[0], [1]], data={(0, 1): 1000.}, commit=1., read=2.)
    assert c.b.finish[0, 0] == 4.
    assert c.b.start[1, 1] == 7.
    f, trace = Fault("node", k=0), {}
    before = c.at(f, 4., trace=trace)
    assert trace["recovered"] == {0: 1}
    assert before.end == 14.5  # 4+1.5+4+3+2
    assert trace["recovery_reads"] == [("cloud", 1, 1000.)]
    after = c.at(f, 4., True, trace=trace)
    assert after.end == c.b.cmax == 9.
    assert trace["recovered"] == {}
    assert trace["start"][1, 1] == 7.


def test_migration_rereads_after_replanning_and_queue_wait_is_ignored():
    c, _ = tiny([1., 6.], [[0], [1]], data={(0, 1): 1000.})
    c.nodes[0].queue_wait = 1000.
    tr = {}
    c.at(Fault("node", k=1), 6., trace=tr)
    assert tr["start"][1, 0] == 8.5  # t + 1.5 + read
    assert tr["finish"][1][0] == 14.5
    assert tr["recovery_reads"] == [("cloud", 0, 1000.)]


def test_queued_backup_waits_until_it_actually_starts():
    c, _ = tiny([7., 4.], [[1], [0, 1]])
    x = c.at(Fault("node", k=0), 1.)
    assert x.resume == 6. and x.result_wait == 10.


def test_link_and_external_failures_cover_every_receiving_copy():
    c, fac = tiny([1., 2.], [[0], [1, 2]], layers=("cloud", "edge", "edge"),
                  data={(0, 1): 50.}, inputs={"0": [{"layer": "device", "mb": 10.}]}, read=.001)
    faults = build_fault_set(c.inst, c.sol, c.b)
    links = [f for f in faults if f.kind == "link"]
    assert len(links) == 2
    ext = next(f for f in faults if f.kind == "external")
    assert c.b.start[0, 0] == pytest.approx(.001 + .01 + .06 + 1.)
    assert c.at(ext, .1).resume == 3.
    assert c.at(ext, .1).result_wait == pytest.approx(3. + c.b.start[0, 0])
    for f in links:
        a, z = c.read_interval(f)
        trace = {}
        val = c.at(f, z, trace=trace)
        assert val.resume == 3.
        assert val.result_wait == pytest.approx(3. + .001 + .05 + .01 + 1.)
        assert trace["start"][1, f.l] == pytest.approx(z + val.result_wait)
        assert trace["recovery_reads"] == [("cloud", f.l, 50.)]
        assert val.end == c.b.cmax  # the other receiver remains healthy
    r = verify(c.inst, c.sol, fac, c.cfg)
    assert len(r.by_kind["external"]) == 1
    assert r.r_max == pytest.approx(3.)
    cost = compute_cost(c.inst, c.sol, c.b, fac, c.cfg, 999.)
    assert cost.comm == pytest.approx(.2 + 1.)
    assert cost.reserve == cost.recovery == 0.


def test_unreachable_worker_bad_structure_and_cross_profile_are_rejected():
    c, fac = tiny([1.], [[0]], speeds=(1.,))
    assert math.isinf(verify(c.inst, c.sol, fac, c.cfg).c_worst)
    with pytest.raises(ValueError, match="F4"):
        compute_schedule(c.inst, c.sol, fac, load_f3_config())
    c.sol.mode[0] = True
    assert not verify(c.inst, c.sol, fac, c.cfg).feasible


def test_resident_memory_is_reserved_across_migrations_and_reused_on_restart():
    c, _ = tiny([2., 1., 1.], [[0], [0], [1]], speeds=(1., 1.))
    for node in c.nodes.values():
        node.mem_cap = 3.
    c.inst.meta["f4"]["resident_mem"] = {"0": 1., "1": 1., "2": 1.}
    # In-place restart fits exactly. Losing node zero requires two new
    # environments on node one, in addition to its resident task.
    trace = {}
    assert math.isfinite(c.at(Fault("task", 0, k=0), 1., trace=trace).end)
    assert trace["recovered"] == {0: 0}
    assert math.isinf(c.at(Fault("node", k=0), 1.).end)
    assert math.isfinite(c.at(Fault("node", k=0), 2., right=True).end)


def test_large_read_charges_restart_and_delivery_to_different_clocks():
    c, _ = tiny([2.], [[0]], inputs={"0": [{"layer": "device", "mb": 20000.}]})
    hit = Fault("external", i=0, j=0, l=0)
    event = c.at(hit, 7.)
    assert event.resume == 3.
    assert event.result_wait == pytest.approx(3. + 20. + .06 + 2000.)
    assert event.end == pytest.approx(7. + event.result_wait + 2.)


def test_healthy_consumer_waits_for_switch_before_reading_the_alternative():
    c, _ = tiny([1., 2.], [[0, 1], [2]], data={(0, 1): 100.})
    trace = {}
    assert c.b.input_sources[0, 1, 2] == 0
    event = c.at(Fault("node", k=0), .75, trace=trace)
    assert trace["recovered"] == {}
    assert trace["recovery_reads"] == [("cloud", 2, 100.)]
    assert trace["start"][1, 2] == pytest.approx(.75 + 2. + .1)
    assert event.resume == pytest.approx(1.1 - .75)


@pytest.mark.parametrize("seed", range(6))
def test_each_grid_dominates_interior_samples(seed):
    rng = random.Random(seed)
    speeds = [rng.uniform(.7, 2.) for _ in range(3)]
    c, fac = tiny([rng.uniform(.1, 3.) for _ in range(5)],
                  [[0, 2], [1], [0], [1, 2], [0]], speeds=speeds,
                  layers=("device", "edge", "cloud"), commit=.04,
                  data={(0, 2): 1., (1, 2): 6., (1, 3): 0., (2, 4): 1., (3, 4): 3.})
    r = verify(c.inst, c.sol, fac, c.cfg)
    for f in build_fault_set(c.inst, c.sol, c.b):
        cuts = sorted({t for t, _ in c.grid(f)})
        for a, z in zip(cuts, cuts[1:]):
            for u in (.1, .5, .9):
                point = c.at(f, a + u * (z - a))
                assert point.end <= r.per_fault_cmax[f.label()] + 1e-9
                assert point.resume <= r.per_fault[f.label()] + 1e-9
                assert point.result_wait <= r.worst_result_wait + 1e-9
