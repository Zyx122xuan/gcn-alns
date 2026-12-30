"""F4.2 task-delay checks with hand-timed fixed placements. No search."""
import pytest

from gcnalns.config import load_f42_config
from gcnalns.core.fault_set import Fault
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.recovery_f4 import Replay, simulate_fault_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory


NODE = Fault("node", k=0)
PROCESS = Fault("task", i=0, k=0)
UPLOAD = Fault("upload", i=0, k=0)


def plan(work, hosts, speeds=(1., 1.), *, device=False, remote=False, d=500., w=100.):
    """Preparation takes 2s including detection. A 2 MB edge read takes 1s."""
    cfg = load_f42_config()
    cfg["recovery"].update(delta_detect=1., delta_replan=1., delta_link_rec=2.)
    cfg["links"]["table"]["device-edge"].update(lat=0., bw=1.)
    cfg["links"]["table"]["edge-edge"].update(lat=0., bw=4.)
    cfg["f4"]["io"]["stores"]["edge"].update(
        write_latency_s=0., read_latency_s=0., write_mb_s=4., read_mb_s=4.)
    tasks = {i: Task(i, p, ranku=len(work) - i) for i, p in enumerate(work)}
    data = {(0, 1): 2.} if remote else {}
    wf = Workflow("fixed", tasks, list(data), data)
    nodes = {k: Node(k, speed, 10., 10., 0., 0., 0., 1.,
                     "device" if device and k == 0 else "edge", str(k),
                     cpu_util=0., mem_util=0.) for k, speed in enumerate(speeds)}
    ext = {str(i): [] for i in tasks}
    if remote:
        ext["0"] = [{"layer": "edge", "mb": 2.}]
    output = {str(i): 0. for i in tasks}
    if device or remote:
        output["0"] = 2.
    fields = dict(revision="4.2", external=ext, output_mb=output,
                  resident_mem={str(i): .1 for i in tasks})
    inst = Instance("fixed", wf, Continuum(nodes, {}), d, w, {"f4": fields})
    sol = Solution(dict(enumerate(hosts)), {i: len(ks) == 2 for i, ks in enumerate(hosts)})
    fac = get_factory(inst, cfg)
    return Replay(inst, sol, compute_schedule(inst, sol, fac, cfg), cfg), fac


@pytest.mark.parametrize("fault", [NODE, PROCESS])
def test_lost_work_and_recovery_clocks_have_different_origins(fault):
    c, fac = plan([100.], [[0]], d=202., w=102.)
    for t in (10., 50., 90., 99., 100.):
        event = c.at(fault, t)
        assert event.end == t + 102.
        assert (event.resume, event.result_wait, event.task_delay) == (2., 102., t + 2.)
    r = verify(c.inst, c.sol, fac, c.cfg)
    assert r.feasible and r.margin == 0.
    assert (r.worst_resumption, r.worst_result_wait, r.r_max) == (2., 102., 102.)
    assert r.per_fault[fault.label()] == 102.
    assert simulate_fault_f4(c.inst, c.sol, c.b, fault, fac, c.cfg) == (202., 102.)
    c.inst.recovery_window = 101.
    assert not verify(c.inst, c.sol, fac, c.cfg).feasible
    assert not verify(c.inst, c.sol, fac, c.cfg, feasibility_only=True).feasible


def test_early_result_is_clipped_and_late_result_can_be_hidden_by_longer_branch():
    c, fac = plan([100., 300.], [[0], [2]], speeds=(1., 4., 1.))
    # Moving to worker 1 takes 2s of preparation and 25s of computation.
    early, late = c.at(NODE, 1.), c.at(NODE, 90.)
    assert early.end == late.end == c.b.cmax == 300.
    assert early.task_delay == 0.  # 28 - 100 < 0
    assert late.task_delay == 17.  # 117 - 100
    assert simulate_fault_f4(c.inst, c.sol, c.b, NODE, fac, c.cfg) == (300., 27.)


def test_queued_work_is_not_interrupted_until_its_actual_start():
    c, _ = plan([4., 50.], [[0], [0]], speeds=(1., .5))
    assert c.b.eff_finish == {0: 4., 1: 54.}
    # Both jobs move before the first dispatch. Neither has lost any work.
    assert c.at(NODE, 0.).task_delay == 0.
    # Just before 4, the two jobs now finish at 14 and 114. Only the first
    # contributes, despite the much larger slippage of the second one.
    left, right = c.at(NODE, 4.), c.at(NODE, 4., True)
    assert (left.end, left.task_delay) == (114., 10.)
    assert (right.end, right.task_delay) == (106., 52.)


def test_detection_shift_separates_peaks_of_delivery_and_interrupted_task():
    c, fac = plan([4., 2., 10.], [[0], [1], [1]])
    # Detection at t+1 crosses the dispatch of the 10s job at time 2.
    # On the left the retry goes first. On the right it must wait until 12.
    assert {(1., False), (1., True)} <= set(c.grid(NODE))
    for step in range(33):
        t = step / 8
        for right in (False, True):
            if right and t == 4.:
                continue
            event = c.at(NODE, t, right)
            if t > 1. or (right and t == 1.):
                assert (event.end, event.task_delay) == (16., 12.)
            else:
                assert event.end == t + 16.
                assert event.task_delay == (t + 2. if t or right else 0.)
    r = verify(c.inst, c.sol, fac, c.cfg)
    assert r.per_fault_cmax[NODE.label()] == 17.
    assert r.per_fault[NODE.label()] == 12.


def test_upload_retries_until_commit_but_only_slippage_is_constrained():
    # Compute 2, upload 2, confirm .5. A retry at 4- finishes at 9.5.
    c, fac = plan([2.], [[0]], device=True, d=9.5, w=5.)
    assert c.b.eff_finish[0] == 4.5
    assert c.at(UPLOAD, 2., True).task_delay == 3.
    event = c.at(UPLOAD, 4.)
    assert (event.resume, event.result_wait, event.task_delay) == (3., 5.5, 5.)
    assert c.at(PROCESS, 4.25).task_delay == 4.25  # unconfirmed durable write
    r = verify(c.inst, c.sol, fac, c.cfg)
    assert r.feasible and r.r_max == r.per_fault[UPLOAD.label()] == 5.
    assert r.by_kind["upload"] == [5.]
    peak = r.witnesses["task_delay"]
    assert (peak["fault"], peak["task"], peak["time"], peak["side"]) == (UPLOAD.label(), 0, 4., "left")
    c.inst.recovery_window = 4.9
    assert not verify(c.inst, c.sol, fac, c.cfg, feasibility_only=True).feasible


def test_other_commit_inside_upload_ends_interruption_on_both_sides_of_boundary():
    c, _ = plan([2.], [[0, 1]], device=True)
    assert c.b.finish == {(0, 0): 4.5, (0, 1): 2.5}
    assert {(2.5, False), (2.5, True)} <= set(c.grid(UPLOAD))
    event = c.at(UPLOAD, 2.25)
    assert (event.resume, event.result_wait, event.task_delay) == (.25, .25, 0.)
    later = c.at(UPLOAD, 2.5, True)
    assert (later.resume, later.result_wait, later.task_delay) == (0., 0., 0.)


def test_backup_beats_retransmission_and_is_later_than_original_first_commit():
    c, _ = plan([2.], [[0, 1]], speeds=(1., .4), device=True)
    assert c.b.finish == {(0, 0): 4.5, (0, 1): 5.5}
    for fault in (UPLOAD, PROCESS, NODE):
        event = c.at(fault, 3.)
        assert event.result_wait == 2.5 and event.task_delay == 1.


def test_input_reads_only_affect_delivery_even_when_w_is_zero():
    c, fac = plan([1., 1.], [[0, 1], [2, 3]], speeds=(1.,) * 4, remote=True, w=0., d=8.5)
    assert c.b.eff_finish == {0: 2.5, 1: 4.5}
    # Both consumers selected worker 0. A retry of its external input
    # delays those consumers, although producer 1 delivers at 2.5 as usual.
    ext = Fault("external", i=0, j=0, l=0)
    link = Fault("link", i=0, j=1, k=0, l=2)
    for fault, t in ((ext, 1.), (link, 3.5)):
        event = c.at(fault, t)
        assert (event.resume, event.result_wait, event.task_delay) == (0., 0., 0.)
    r = verify(c.inst, c.sol, fac, c.cfg)
    assert r.feasible and r.r_max == 0.
    assert r.per_fault[ext.label()] == r.per_fault[link.label()] == 0.
    # A healthy producer commits at +1.5s, before switch acknowledgement.
    assert r.worst_resumption == r.worst_result_wait == 1.5
    assert r.c_worst == r.per_fault_cmax[ext.label()] == 8.5
    c.inst.deadline = 8.
    assert not verify(c.inst, c.sol, fac, c.cfg).feasible
    assert not verify(c.inst, c.sol, fac, c.cfg, feasibility_only=True).feasible
