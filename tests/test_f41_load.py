"""One fixed dispatch example, profile isolation and the F4.1 audit command."""
import json
import sys

import pytest

from gcnalns.algorithms.ra_repair import _candidates
from gcnalns.config import load_f4_config, load_f41_config
from gcnalns.core.fault_set import Fault
from gcnalns.core.model import Solution
from gcnalns.core.recovery import verify
from gcnalns.core.recovery_f4 import Replay
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_from_dict, instance_to_dict
from gcnalns.data.links import get_factory
from gcnalns.experiments.verify_f4 import audit_deployment, example, main
from gcnalns.reproductions.ra_moma_f2 import RAMOMAF2


def fixed_queue(cfg, *, same_host=False):
    cfg["sla"]["mode"] = "explicit"
    cfg["f4"]["inputs"].update(price_mode="provided", demand_mode="provided")
    nodes = {str(k): dict(compute=speed, cpu_cap=4., mem_cap=10., cpu_util=0., mem_util=0.,
                          load=0., load_var=0., failure_rate=0., cost_coef=1.,
                          layer="cloud", fault_domain=str(k))
             for k, speed in enumerate((1., 1. if same_host else 2., 1.))}
    inputs = dict(output_mb={"0": 0., "1": 0.}, external={"0": [], "1": []},
                  resident_mem={"0": .1, "1": .1})
    doc = dict(iid="fixed_queue", workflow_name="independent", deadline=200., recovery_window=5.,
               edges=[], data={}, nodes=nodes, meta={"f4": inputs},
               tasks={"0": {"workload": 4.}, "1": {"workload": 4. if same_host else 100.}})
    inst = instance_from_dict(doc, cfg)
    sol = Solution({0: [0], 1: [0 if same_host else 1]}, {0: False, 1: False})
    return Replay(inst, sol, compute_schedule(inst, sol, get_factory(inst, cfg), cfg), cfg)


def test_busy_fast_host_vs_idle_host_same_plan_same_fault_no_transfers():
    old, new = fixed_queue(load_f4_config()), fixed_queue(load_f41_config())
    assert old.b.start == new.b.start and old.b.finish == new.b.finish
    assert new.planned_load == pytest.approx({0: 4.001, 1: 50.001})
    fault = Fault("node", k=0)
    old_trace, new_trace = {}, {}
    a = old.at(fault, 1., trace=old_trace)
    b = new.at(fault, 1., trace=new_trace)
    # Detection + preparation ends at t=2.5. No waiting for input.
    assert old_trace["recovered"] == {0: 1}
    assert old_trace["start"][0, 1] - 2.5 == pytest.approx(47.501)
    assert (a.resume, a.result_wait, a.end) == pytest.approx((49.001, 51.002, 52.002))
    assert new_trace["recovered"] == {0: 2}
    assert new_trace["recovery_queue_wait"] == {0: 0.}
    assert (b.resume, b.result_wait, b.end) == pytest.approx((1.5, 5.501, 50.001))
    # A result wait above 5 s is still compatible with a restart inside W.
    assert b.resume < new.inst.recovery_window < b.result_wait
    for t in (0.1, 2., 4.):
        trace = {}
        new.at(fault, t, trace=trace)
        assert trace["recovered"] == {0: 2}


def test_recovery_assignments_accumulate_in_priority_order_and_reset_per_replay():
    ctx = fixed_queue(load_f41_config(), same_host=True)
    first, second = ctx.order
    assert ctx.b.start[first, 0] == 0.
    assert ctx.b.start[second, 0] == pytest.approx(4.001)
    fault = Fault("node", k=0)
    for t in (1., 5., 1.):
        trace = {}
        ctx.at(fault, t, trace=trace)
        if t < 4.001:
            assert trace["recovered"] == {first: 1, second: 2}
            assert trace["assigned_load"] == pytest.approx({1: 4.001, 2: 4.001})
        else:
            assert trace["recovered"] == {second: 1}
            assert trace["assigned_load"] == pytest.approx({1: 4.001})


def test_upload_deadline_violation_points_to_the_producer():
    inst, sol, cfg = example(f41=True)
    inst.deadline = 11.9
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    result = verify(inst, sol, fac, cfg)
    assert result.c_worst > inst.deadline and result.r_max < inst.recovery_window
    assert not result.feasible
    assert result.witnesses["completion"]["fault"] == "upload(t0@n0->edge)"
    assert _candidates(inst, sol, base, result) == [0]


def test_replay_keeps_local_device_remote_device_and_capture_routes_separate():
    inst, sol, cfg = example(f41=True)
    inst.continuum.nodes[3].layer = "device"
    base = compute_schedule(inst, sol, get_factory(inst, cfg), cfg)
    ctx = Replay(inst, sol, base, cfg)
    for _ in range(2):
        assert ctx.read("device", 0, 15., 0) == pytest.approx(.001)
        assert ctx.read("device", 3, 15., 0) == pytest.approx(1.056)
        assert ctx.read("device", 3, 15.) == pytest.approx(1.955)


@pytest.mark.parametrize("weight", [-1., float("inf"), float("nan")])
def test_invalid_recovery_weight(weight):
    cfg = load_f41_config()
    cfg["f4"]["recovery_load_weight"] = weight
    with pytest.raises(ValueError, match="recovery_load_weight"):
        fixed_queue(cfg)


def test_audit_preserves_w_and_separates_profiles(tmp_path, monkeypatch, capsys):
    old, new = load_f4_config(), load_f41_config()
    assert new["sla"] == old["sla"] and new["recovery"] == old["recovery"]
    assert [s["resume_s"] for s in new["sla"]["scenarios"].values()] == [5., 15., 45.]
    assert RAMOMAF2(new).name == "RA-MOMA-F4.1"
    assert RAMOMAF2(old).name == "RA-MOMA-F4"
    inst, sol, cfg = example(f41=True)
    with pytest.raises(ValueError, match="revision"):
        audit_deployment(inst, sol, old)
    a = audit_deployment(inst, sol, cfg, check_grid=True)
    assert a["feasible"] and a["model"] == "f4.1"
    assert a["static_load_s"] == pytest.approx({0: 3.056, 1: 2.016, 2: 2.001, 3: 0.})
    assert a["events"] == 41 and a["crosscheck_events"] == 49
    assert a["objects"] == {"node": 3, "task": 3, "link": 2, "upload": 1}
    assert a["worst_resumption_by_kind_s"] == pytest.approx(
        {"node": 1.826, "task": 1.826, "link": 3., "upload": 3.})
    assert a["nominal_s"] == pytest.approx(7.885)
    assert a["nominal_cost"]["total"] == pytest.approx(6.165)
    assert a["worst_completion_s"] == pytest.approx(11.925)
    assert a["worst_result_wait_s"] == pytest.approx(4.056)
    w = a["witnesses"]["completion"]
    assert w["fault"] == "upload(t0@n0->edge)" and w["recovery_queue_wait_s"] == {}
    assert w["recovery_operations"]["total"] == pytest.approx(.09)
    data, dep = tmp_path / "instance.json", tmp_path / "solution.json"
    data.write_text(json.dumps(instance_to_dict(inst)), encoding="utf8")
    dep.write_text(json.dumps(vars(sol)), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["verify_f4", "--f41", str(data), str(dep), "--explicit-sla"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["model"] == "f4.1" and report["worst_completion_s"] == a["worst_completion_s"]
