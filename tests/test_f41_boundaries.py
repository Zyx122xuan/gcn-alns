"""Hand-calculated F4.1 fault boundaries on one fixed plan, without search."""
import pytest

from gcnalns.config import load_f41_config
from gcnalns.core.fault_set import Fault, build_fault_set
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.recovery_f4 import Replay
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory


# Task 0 uploads a 2 MB output to edge storage. Three different readers
# consume it on the original device, an edge machine and a second device.
# Tasks 4 and 5 share an independent queue, with an external read for 4.
HOSTS = (0, 0, 1, 2, 3, 3)
SLOTS = ((0., 3.25), (3.375, 4.625), (4.25, 5.5), (4.5, 5.75),
         (1., 3.75), (3.75, 4.5))
UPLOAD = Fault("upload", i=0, k=0)
EDGE_READ = Fault("link", i=0, j=2, k=0, l=1)
DEVICE_READ = Fault("link", i=0, j=3, k=0, l=2)
EXTERNAL = Fault("external", i=0, j=4, l=3)


def fixed_plan(detect=1., *, independent_local=False):
    cfg = load_f41_config()
    cfg["recovery"]["delta_detect"] = detect
    cfg["links"]["local_latency"] = .125
    for name, link in cfg["links"]["table"].items():
        link.update(lat=.25, bw=4. if name == "device-edge" else 8.)
    for store in cfg["f4"]["io"]["stores"].values():
        store.update(read_latency_s=.25, write_latency_s=.25, read_mb_s=8., write_mb_s=8.)
    work = (2., 1., 1., 1., 2.5, .5)
    tasks = {i: Task(i, p, ranku=len(work) - i) for i, p in enumerate(work)}
    data = {(0, j): 2. for j in (1, 2, 3)}
    if independent_local:
        del data[0, 1]
    wf = Workflow("fixed", tasks, list(data), data)
    nodes = {k: Node(k, 1., 10., 10., 0., 0., 0., 1., layer, str(k),
                     cpu_util=0., mem_util=0.)
             for k, layer in enumerate(("device", "edge", "device", "cloud"))}
    ext = {str(i): [] for i in tasks}
    ext["4"] = [{"layer": "cloud", "mb": 2.}]
    fields = dict(revision="4.1", external=ext, resident_mem={str(i): .1 for i in tasks},
                  output_mb={str(i): 2. if i == 0 else 0. for i in tasks})
    inst = Instance("fixed", wf, Continuum(nodes, {}), 100., 30., {"f4": fields})
    sol = Solution({i: [k] for i, k in enumerate(HOSTS)}, dict.fromkeys(tasks, False))
    fac = get_factory(inst, cfg)
    return Replay(inst, sol, compute_schedule(inst, sol, fac, cfg), cfg), fac


def test_only_network_transfers_have_link_faults_and_upload_ends_before_ack():
    c, _ = fixed_plan()
    for i, k in enumerate(HOSTS):
        assert (c.b.start[i, k], c.b.finish[i, k]) == SLOTS[i]
    faults = build_fault_set(c.inst, c.sol, c.b)
    assert {f for f in faults if f.kind not in ("task", "node")} == {
        UPLOAD, EDGE_READ, DEVICE_READ, EXTERNAL}
    # 2 seconds compute, 0.75 upload, then 0.5 at the store. No upload
    # fault before the first byte is sent or during the storage-only phase.
    grid = list(c.grid(UPLOAD))
    assert min(grid) == (2., True)
    assert max(grid) == (2.75, False)
    assert max(c.grid(Fault("task", i=0, k=0))) == (3.25, False)


def test_upload_retry_retains_cpu_work_but_blocks_slot_and_uncommitted_readers():
    c, _ = fixed_plan(detect=3.)
    tr = {}
    # Failure at 2.625, detected at 5.625. Every nominal start predates
    # detection. Only the other independent queue may continue as planned.
    result = c.at(UPLOAD, 2.625, trace=tr)
    assert tr["recovered"] == {} and not tr["lost"]
    assert tr["start"][0, 0] == 0.
    assert tr["start"][4, 3] == 1. and tr["start"][5, 3] == 3.75
    assert tr["finish"][0][0] == 8.875  # 2.625 + 3 + 2 + .75 + .5
    assert tr["start"][1, 0] == 9.  # local cache after commit
    assert tr["start"][2, 1] == 9.875  # store read + edge to edge
    assert tr["start"][3, 2] == 10.125  # store read + edge to device
    assert (result.resume, result.result_wait, result.end) == (5., 6.25, 11.375)


def test_device_loss_on_either_side_of_storage_ack():
    c, _ = fixed_plan()
    f = Fault("node", k=0)
    before, after = {}, {}
    c.at(f, 3.25, trace=before)
    c.at(f, 3.25, True, trace=after)
    assert before["interrupted"] == {0} and 0 in before["recovered"]
    assert after["interrupted"] == set() and set(after["recovered"]) == {1}
    assert after["finish"][0][0] == 3.25
    k = after["recovered"][1]
    # The original local cache is gone. The retry must read from the edge
    # store after assignment at 4.75, taking at least one more second.
    assert k != 0 and after["start"][1, k] >= 5.75


def test_upload_holds_serial_slot_even_without_local_dependency():
    c, _ = fixed_plan(detect=3., independent_local=True)
    assert c.b.start[1, 0] == 3.25
    trace = {}
    c.at(UPLOAD, 2.625, trace=trace)
    assert trace["start"][1, 0] == trace["finish"][0][0] == 8.875


def test_delayed_upload_does_not_block_readers_using_another_copy():
    c, fac = fixed_plan(detect=3.)
    c.sol.placement[0].append(3)
    c.sol.mode[0] = True
    b = compute_schedule(c.inst, c.sol, fac, c.cfg)
    # The cloud copy commits at 2.5. Both remote consumers use it.
    assert b.input_sources[0, 2, 1] == b.input_sources[0, 3, 2] == 3
    replay = Replay(c.inst, c.sol, b, c.cfg)
    trace = {}
    replay.at(UPLOAD, 2.625, trace=trace)
    assert trace["start"][2, 1] == trace["start"][3, 2] == 3.5
    assert trace["finish"][0][0] == 8.875


def test_intra_edge_read_failure_and_upload_use_unchanged_resumption_clock():
    c, fac = fixed_plan()
    tr = {}
    x = c.at(EDGE_READ, 4.25, trace=tr)
    assert (x.resume, x.result_wait, x.end) == (3., 4., 9.5)
    assert tr["start"][2, 1] == 8.25
    assert tr["start"][1, 0] == 3.375 and tr["start"][3, 2] == 4.5
    result = verify(c.inst, c.sol, fac, c.cfg)
    assert result.per_fault[UPLOAD.label()] == result.per_fault[EDGE_READ.label()] == 3.
    assert result.per_fault_cmax[UPLOAD.label()] == 9.5
    assert result.per_fault_cmax[EDGE_READ.label()] == 9.5


@pytest.mark.parametrize("detect", [0., 1., 3.])
def test_grid_peaks_match_dense_probes_from_hand_derived_ranges(detect):
    # Each nominal boundary and detection shift is a multiple of 1/8 s.
    # Probe twice as finely on both sides, without using production grid()
    # or the production routine for determining transfer start/end.
    c, fac = fixed_plan(detect)
    spans = {UPLOAD: (2., 2.75), EDGE_READ: (3.25, 4.25),
             DEVICE_READ: (3.25, 4.5), EXTERNAL: (0., 1.)}
    for i, k in enumerate(HOSTS):
        spans[Fault("task", i=i, k=k)] = SLOTS[i]
        spans[Fault("node", k=k)] = (0., SLOTS[i][1])
    r = verify(c.inst, c.sol, fac, c.cfg)
    assert r.n_faults == len(spans) and set(r.per_fault) == {f.label() for f in spans}
    wait = 0.
    for f, (a, b) in spans.items():
        end = resume = 0.
        for step in range(int(a * 16), int(b * 16) + 1):
            t = step / 16.
            for right in (False, True):
                if (not right and t == a and f.kind != "node") or (right and t == b):
                    continue
                event = c.at(f, t, right)
                end = max(end, event.end)
                resume = max(resume, event.resume)
                wait = max(wait, event.result_wait)
        assert r.per_fault_cmax[f.label()] == pytest.approx(end), f
        assert r.per_fault[f.label()] == pytest.approx(resume), f
    assert r.worst_result_wait == pytest.approx(wait)
