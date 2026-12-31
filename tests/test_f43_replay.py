"""Hand-calculated F4.3 file boundaries, recovery charges and unchanged paths."""
import pytest

from gcnalns.config import load_f42_config, load_f43_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.f4_io import recovery_charges
from gcnalns.core.fault_set import Fault, build_fault_set
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery_f4 import FastReplay, Replay, fault_peaks, verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.experiments.check_fast_f42 import check_plan
from gcnalns.experiments.verify_f4 import audit_deployment, example


EXT = Fault("external", i=0, j=0, l=0)


def plan(*, files=(20, 10), request=False, latency=0.):
    """A 1 MB/s effective transfer to an edge worker followed by 1s of work."""
    cfg = load_f42_config() if request else load_f43_config()
    cfg["recovery"].update(delta_detect=1., delta_link_rec=2., delta_replan=1.)
    cfg["f4"]["recovery_load_weight"] = 0.
    cfg["links"]["table"]["edge-edge"].update(lat=0., bw=2.)
    cfg["f4"]["io"]["stores"]["edge"].update(
        write_latency_s=0., read_latency_s=latency, read_mb_s=2.)
    row = dict(layer="edge", mb=float(sum(files)))
    if len(files) > 1:
        row["files_bytes"] = [size * 1_000_000 for size in files]
    fields = dict(revision="4.2", external={"0": [row]}, output_mb={"0": 0.},
                  resident_mem={"0": .1})
    wf = Workflow("one", {0: Task(0, 1.)}, [], {})
    nodes = {k: Node(k, 1., 10., 10., 0., 0., 0., 1., "edge", str(k),
                     cpu_util=0., mem_util=0.) for k in (0, 1)}
    inst = Instance("one", wf, Continuum(nodes, {}), 100., 100., {"f4": fields})
    sol = Solution({0: [0]}, {0: False})
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    return Replay(inst, sol, base, cfg), FastReplay(inst, sol, base, cfg), fac


def test_file_limits_and_original_request_peak():
    ref, fast, fac = plan()
    old, old_fast, old_fac = plan(request=True)
    assert ref.b == old.b and ref.b.start[0, 0] == 30.
    assert compute_cost(ref.inst, ref.sol, ref.b, fac, ref.cfg) == compute_cost(
        old.inst, old.sol, old.b, old_fac, old.cfg)
    assert [f for f in build_fault_set(ref.inst, ref.sol, ref.b) if f.kind == "external"] == [EXT]
    assert {(20., False), (20., True)} <= set(ref.grid(EXT))
    assert (20., False) not in set(old.grid(EXT))
    assert list(fast.screen_grid(EXT)) == [(20., False)]
    assert list(old_fast.screen_grid(EXT)) == [(30., False)]
    for t, right, ready, size in [
        (0., True, 33., 20.), (15., False, 48., 20.), (20., False, 53., 20.),
        (20., True, 33., 10.), (25., False, 38., 10.), (30., False, 43., 10.),
    ]:
        trace = {}
        event = ref.at(EXT, t, right, trace=trace)
        assert event == fast.at(EXT, t, right)
        assert trace["start"][0, 0] == ready and event.end == ready + 1.
        assert event.task_delay == 0.
        assert trace["recovery_reads"] == [("edge", 0, size, None)]
        assert recovery_charges(ref.inst, trace, ref.cfg) == pytest.approx(
            dict(storage=size * .001, network=size * .001, compute=0., total=size * .002))
    trace = {}
    old.at(EXT, 30., trace=trace)
    assert trace["start"][0, 0] == 63.
    assert trace["recovery_reads"] == [("edge", 0, 30., None)]
    assert fault_peaks(fast, EXT) == (54., 0.)
    assert fault_peaks(old_fast, EXT) == (64., 0.)


@pytest.mark.parametrize("files,cut", [((20, 3, 7), 20.), ((3, 20, 7), 23.), ((3, 7, 20), 30.)])
def test_prefix_latency_once_and_file_retry_latency_once(files, cut):
    ref, fast, fac = plan(files=files, latency=.25)
    assert ref.b.start[0, 0] == 30.25
    assert list(fast.screen_grid(EXT)) == [(cut + .25, False)]
    assert fault_peaks(fast, EXT) == (30.25 + 3. + 20.25 + 1., 0.)
    result = verify_f4(ref.inst, ref.sol, fac, ref.cfg, fast=False)
    assert result.external_retry == "file" and result.per_fault_cmax[EXT.label()] == 54.5
    assert result == verify_f4(ref.inst, ref.sol, fac, ref.cfg)
    report = audit_deployment(ref.inst, ref.sol, ref.cfg, check_grid=True)
    assert (report["model"], report["external_retry"]) == ("f4.3", "file")
    assert check_plan(ref.inst, ref.sol, ref.cfg)["exact_match"]


@pytest.mark.parametrize("fault,t,dest", [
    (Fault("node", k=0), 25., 1),  # Still waiting for the second file
    (Fault("task", i=0, k=0), 30.5, 0),  # In-place process restart
])
def test_lost_worker_or_process_rereads_everything(fault, t, dest):
    ref, fast, _ = plan()
    trace = {}
    assert ref.at(fault, t, trace=trace) == fast.at(fault, t)
    assert trace["recovered"] == {0: dest}
    assert trace["recovery_reads"] == [("edge", dest, 30., None)]
    assert trace["start"][0, dest] == t + 2. + 30.


def test_audit_charges_only_failed_file_on_an_external_deadline_witness():
    ref, _, fac = plan()
    ref.cfg["recovery"]["delta_link_rec"] = 80.
    report = audit_deployment(ref.inst, ref.sol, ref.cfg, check_grid=True)
    witness = report["witnesses"]["completion"]
    assert (witness["fault"], witness["time"], witness["side"]) == (EXT.label(), 20., "left")
    assert witness["recovery_operations"]["total"] == pytest.approx(.04)
    screen = verify_f4(ref.inst, ref.sol, fac, ref.cfg, feasibility_only=True)
    assert not screen.feasible and screen.external_retry == "file"


def test_single_file_and_dependency_transfers_keep_request_semantics():
    ref, fast, _ = plan(files=(30,))
    old, old_fast, _ = plan(files=(30,), request=True)
    assert list(ref.grid(EXT)) == list(old.grid(EXT))
    assert fault_peaks(fast, EXT) == fault_peaks(old_fast, EXT) == (64., 0.)
    inst, sol, cfg = example(f43=True)
    fac = get_factory(inst, cfg)
    new = verify_f4(inst, sol, fac, cfg)
    cfg["f4"]["external_retry"] = "request"
    old = verify_f4(inst, sol, fac, cfg)
    assert old.by_kind["link"] and old.external_retry == "request"
    assert new.per_fault_cmax == old.per_fault_cmax and new.per_fault == old.per_fault
