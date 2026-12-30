"""Hand-calculated F4 charges on fixed replicas. No search or experiment data."""
from dataclasses import replace

import pytest

from gcnalns.config import Config, load_f4_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.f4_io import IO, io_defaults, read_io, recovery_charges, write_io
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.schedule_eval import ScheduleResult


def example():
    io = io_defaults()
    io["control_s"] = .125
    io["stores"]["cloud"].update(
        read_latency_s=.5, read_mb_s=4., read_per_mb=2.,
        write_latency_s=1., write_mb_s=2., write_per_mb=3.)
    io["stores"]["edge"].update(read_per_mb=4., write_per_mb=5.)
    io["network_per_mb"]["cloud-edge"] = 6.
    cfg = Config({
        "recovery": {"model": "f4"},
        "cost": {"communication_billing": "durable",
                 "reserve_cost_coef": 999., "recovery_cost_weight": 999.},
        "f4": {"io": io},
        "links": {"table": {"cloud-edge": {"lat": .25, "bw": 8.}}},
    })
    nodes = {k: Node(k, 2., 16., 16., 0., 0., 0., 1., layer, str(k))
             for k, layer in enumerate(["cloud", "edge", "edge"])}
    wf = Workflow("tiny", {i: Task(i, 4.) for i in range(3)},
                  [(0, 1), (0, 2)], {(0, 1): 8., (0, 2): 8.})
    # A single file is written by each copy of 0. Multiple consumers read it.
    f4 = {"output_mb": {"0": 8., "2": 1.},
          "external": {"1": [{"layer": "cloud", "mb": 2.}]}}
    inst = Instance("tiny", wf, Continuum(nodes, {}), 100., 20., meta={"f4": f4})
    sol = Solution({0: [0, 1], 1: [0, 2], 2: [1]}, {0: True, 1: True, 2: False})
    sched = ScheduleResult(input_sources={(0, 1, 0): 0, (0, 1, 2): 0, (0, 2, 1): 1})
    return inst, sol, sched, cfg


def test_commit_time_includes_ack_even_for_empty_output():
    inst, _, _, cfg = example()
    assert write_io(inst, 0, 0, cfg) == IO(5., 24., 0.)
    assert write_io(inst, 1, 0, cfg) == IO(1., 0., 0.)


def test_documented_cloud_to_device_example_and_fresh_profile():
    inst, _, _, _ = example()
    inst.continuum.nodes[1].layer = "device"
    inst.meta["f4"]["output_mb"]["0"] = 10.
    cfg = load_f4_config()
    assert cfg.get("cost.communication_billing") == "durable"
    assert write_io(inst, 0, 0, cfg) == IO(.011, .01, 0.)
    read = read_io(inst, "cloud", 1, 10., cfg)
    assert read.seconds == pytest.approx(1.071)
    assert read.storage == .01
    assert read.network == .20
    cfg["f4"]["io"]["stores"]["cloud"]["read_mb_s"] = 1.
    assert read_io(inst, "cloud", 1, 10., load_f4_config()) == read


def test_read_charges_source_tier_before_intertier_transfer():
    inst, _, _, cfg = example()
    assert read_io(inst, "cloud", 0, 8., cfg) == IO(2.5, 16., 0.)
    assert read_io(inst, "cloud", 1, 8., cfg) == IO(3.75, 16., 48.)
    assert read_io(inst, "edge", 0, 8., cfg).storage == 32.
    assert read_io(inst, "edge", 0, 8., cfg).network == 48.
    assert read_io(inst, "cloud", 1, 0., cfg) == IO(.125, 0., 0.)


def test_writes_once_per_replica_reads_per_sender_selected_by_each_receiver():
    inst, sol, sched, cfg = example()
    bill = compute_cost(inst, sol, sched, None, cfg, recovery_cost=12.)
    # 5 copies * 2 seconds. Writes 8*(3+5) + 1*5. External reads 2*2*2.
    # Dependency reads 8*(2+2+4). Inter-tier traffic (8+2)*6.
    assert bill.as_dict() == dict(compute=10., backup=8., comm=60., storage=141.,
                                  reserve=0., recovery=0., total=211.)
    assert bill.deployment == bill.total
    # Another assigned sender at edge reduces traffic but changes read prices.
    sched.input_sources[0, 1, 2] = 1
    other = compute_cost(inst, sol, sched, None, cfg)
    assert other.comm == 12.
    assert other.storage == 157.


def test_recovery_charges_count_only_replay_operations_with_multiplicity():
    inst, _, _, cfg = example()
    trace = {"recovered": {0: 2}, "recovery_reads": [
        ("cloud", 2, 8.), ("cloud", 2, 8.), ("edge", 1, 4.), ("edge", 0, 0.)]}
    # One 2 s recomputation, one 8 MB edge write. Two cross-tier reads
    # and a same-tier read. The 0 MB control signal has no charge.
    assert recovery_charges(inst, trace, cfg) == dict(
        compute=2., storage=88., network=96., total=186.)
    assert recovery_charges(inst, {"recovered": {}, "recovery_reads": []}, cfg)["total"] == 0.


def test_durable_billing_never_falls_back_to_old_model_or_guessed_routes():
    inst, sol, sched, cfg = example()
    for bad in [None, replace(sched, input_sources=None), replace(sched, input_sources={}),
                replace(sched, input_sources={(0, 1, 0): 2})]:
        with pytest.raises(ValueError, match="input source"):
            compute_cost(inst, sol, bad, None, cfg)
    with pytest.raises(ValueError, match="metadata"):
        compute_cost(replace(inst, meta={}), sol, sched, None, cfg)
    cfg["cost"]["communication_billing"] = "selected_source"
    with pytest.raises(ValueError, match="durable"):
        compute_cost(inst, sol, sched, None, cfg)
    cfg["recovery"]["model"] = "f3"
    with pytest.raises(ValueError, match="historical billing"):
        compute_cost(inst, sol, sched, None, cfg)


@pytest.mark.parametrize("volume", [-1., float("nan"), float("inf")])
def test_invalid_data_volumes_fail_closed(volume):
    inst, _, _, cfg = example()
    with pytest.raises(ValueError, match="input volume"):
        read_io(inst, "cloud", 0, volume, cfg)
    inst.meta["f4"]["output_mb"]["0"] = volume
    with pytest.raises(ValueError, match="output volume"):
        write_io(inst, 0, 0, cfg)


def test_invalid_tier_rate_and_charge_rejected():
    inst, _, _, cfg = example()
    with pytest.raises(ValueError, match="tier"):
        read_io(inst, "other", 0, 8., cfg)
    cfg["links"]["table"]["cloud-edge"]["bw"] = 0.
    with pytest.raises(ValueError, match="bandwidth"):
        read_io(inst, "cloud", 1, 8., cfg)
    cfg["f4"]["io"]["stores"]["cloud"]["write_per_mb"] = -1.
    with pytest.raises(ValueError, match="price"):
        write_io(inst, 0, 0, cfg)
