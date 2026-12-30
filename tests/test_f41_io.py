"""F4.1 I/O paths and billing on a fixed two-task graph."""
import pytest

from gcnalns.config import load_f4_config, load_f41_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.f4_io import IO, read_io, recovery_charges, upload_seconds, write_io
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.schedule_eval import ScheduleResult


def fixture():
    cfg = load_f41_config()
    layers = ("device", "edge", "device", "cloud", "edge", "cloud")
    nodes = {k: Node(k, 2., 8., 16., 0., 0., 0., 1., layer, str(k),
                     cpu_util=0., mem_util=0.) for k, layer in enumerate(layers)}
    tasks = {i: Task(i, 4.) for i in range(2)}
    wf = Workflow("chain", tasks, [(0, 1)], {(0, 1): 15.})
    fields = dict(revision="4.1", output_mb={"0": 15., "1": 0.},
                  resident_mem={"0": 1., "1": 1.},
                  external={"0": [], "1": [{"layer": "edge", "mb": 10.}]})
    inst = Instance("chain", wf, Continuum(nodes, {}), 100., 10., {"f4": fields})
    sol = Solution({0: [0], 1: [0, 1]}, {0: False, 1: True})
    sched = ScheduleResult(input_sources={(0, 1, 0): 0, (0, 1, 1): 0})
    return inst, sol, sched, cfg


def check(io, seconds, storage, network):
    assert (io.seconds, io.storage, io.network) == pytest.approx((seconds, storage, network))


def test_device_commit_uses_edge_ack_and_network_exactly_once():
    inst, _, _, cfg = fixture()
    assert set(cfg["f4"]["io"]["stores"]) == {"edge", "cloud"}
    assert upload_seconds(inst, 0, 0, cfg) == pytest.approx(1.04)
    check(write_io(inst, 0, 0, cfg), 1.056, .015, .075)
    cfg["f4"]["io"]["stores"]["edge"]["write_latency_s"] = .2
    check(write_io(inst, 0, 0, cfg), 1.255, .015, .075)
    assert upload_seconds(inst, 1, 0, cfg) == upload_seconds(inst, 0, 1, cfg) == 0.
    assert write_io(inst, 1, 0, cfg) == IO(.2, 0., 0.)
    check(write_io(inst, 0, 1, cfg), .215, .015, 0.)
    check(write_io(inst, 0, 3, cfg), .016, .015, 0.)


@pytest.mark.parametrize("q,k,t,network", [
    (0, 0, .001, 0.),     # Local cache after a device commit
    (1, 1, .001, 0.),     # Local edge cache
    (0, 1, .406, .015),   # Device output is durable at edge
    (0, 2, 1.056, .075),  # Another device reads from edge
    (0, 3, .326, .15),    # Cloud reads device output from edge
    (1, 4, .406, .015),   # Two distinct edge workers
    (3, 5, .168, .015),   # Two distinct cloud workers
])
def test_read_path_depends_on_node_identity_and_persisted_tier(q, k, t, network):
    inst, _, _, cfg = fixture()
    layer = inst.continuum.nodes[q].layer
    check(read_io(inst, layer, k, 15., cfg, source_node=q), t, 0. if q == k else .015, network)
    cfg["f4"]["io"]["control_s"] = .25
    assert read_io(inst, layer, k, 0., cfg, source_node=q) == IO(.25, 0., 0.)


def test_external_device_capture_has_no_store_and_never_hits_local_cache():
    inst, _, _, cfg = fixture()
    check(read_io(inst, "device", 0, 15., cfg), 1.955, 0., .015)
    check(read_io(inst, "device", 1, 15., cfg), 1.04, 0., .075)
    check(read_io(inst, "edge", 1, 15., cfg), .406, .015, .015)


def test_remote_rates_configurable_and_legacy_configuration_unchanged():
    inst, _, _, cfg = fixture()
    cfg["f4"]["io"]["network_per_mb"]["edge-edge"] = .02
    cfg["links"]["table"]["edge-edge"].update(lat=.2, bw=10.)
    check(read_io(inst, "device", 1, 15., cfg, source_node=0), 1.716, .015, .30)
    old = load_f4_config()
    assert "device" in old["f4"]["io"]["stores"]
    assert "edge-edge" not in old["f4"]["io"]["network_per_mb"]
    assert upload_seconds(inst, 0, 0, old) == 0.
    assert read_io(inst, "edge", 4, 15., old, source_node=1) == IO(.016, .015, 0.)
    assert write_io(inst, 0, 0, old) == IO(.016, .015, 0.)


def test_nominal_bill_includes_upload_and_only_chargeable_reads():
    inst, sol, sched, cfg = fixture()
    # Three copies at 2s. Writes: 15 MB to edge. Reads: 15 MB by node 1,
    # 10 MB external per receiver. Cache hit on node 0 has no read charge.
    bill = compute_cost(inst, sol, sched, None, cfg)
    assert bill.as_dict() == pytest.approx(dict(compute=6., backup=4., storage=.05,
                                               comm=.15, reserve=0., recovery=0., total=6.2))
    inst.meta["f4"]["resident_mem"]["0"] = 3.
    assert compute_cost(inst, sol, sched, None, cfg) == bill
    with pytest.raises(ValueError, match="revision"):
        compute_cost(inst, sol, sched, None, load_f4_config())


def test_recovery_cost_distinguishes_recomputation_and_upload_retransmission():
    inst, _, _, cfg = fixture()
    trace = {"recovered": {0: 0}, "recovery_reads": [
        ("device", 1, 15., 0), ("device", 0, 15., 0), ("device", 2, 15., None)]}
    assert recovery_charges(inst, trace, cfg) == pytest.approx(
        dict(compute=2., storage=.03, network=.105, total=2.135))
    retry = {"recovered": {}, "recovery_reads": [], "retry_uploads": [(0, 0)]}
    assert recovery_charges(inst, retry, cfg) == pytest.approx(
        dict(compute=0., storage=.015, network=.075, total=.09))


def test_bad_source_identity_and_bad_rate_are_rejected():
    inst, _, _, cfg = fixture()
    with pytest.raises(ValueError, match="source node"):
        read_io(inst, "edge", 1, 15., cfg, source_node=0)
    cfg["f4"]["io"]["network_per_mb"]["edge-edge"] = -1.
    with pytest.raises(ValueError, match="price"):
        read_io(inst, "edge", 4, 15., cfg, source_node=1)
