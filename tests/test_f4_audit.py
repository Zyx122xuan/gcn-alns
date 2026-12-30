"""F4 development command and service-level checks without a solver run."""
import json
import sys

import pytest

from gcnalns.config import load_f4_config, load_f3_config
from gcnalns.core.recovery_ct import Context
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.core.recovery import verify
from gcnalns.data.instance_builder import instance_to_dict
from gcnalns.data.links import get_factory
from gcnalns.data.real_inputs import apply_scenario
from gcnalns.data.sla import apply_f4_sla
from gcnalns.experiments.verify_f4 import audit_deployment, example, main


def test_f4_hand_checked_two_stage_deployment():
    inst, sol, cfg = example()
    a = audit_deployment(inst, sol, cfg, check_grid=True)
    assert a["events"] == 30 and a["crosscheck_events"] == 34
    assert a["objects"] == {"node": 2, "task": 2, "external": 1, "link": 1}
    assert a["feasible"] and not a["violations"]
    assert a["nominal_s"] == pytest.approx(6.514)
    assert a["worst_completion_s"] == pytest.approx(11.036)
    assert a["worst_resumption_s"] == 3.
    assert a["worst_result_wait_s"] == pytest.approx(4.522)
    assert a["nominal_cost"]["total"] == pytest.approx(5.79)
    assert a["witnesses"]["completion"]["recovery_operations"]["total"] == pytest.approx(3.02)
    assert a["witnesses"]["resumption"]["recovery_operations"]["total"] == pytest.approx(.55)
    inst.deadline = 10.
    inst.recovery_window = 2.
    assert audit_deployment(inst, sol, cfg)["violations"] == ["deadline", "resumption"]
    inst.continuum.nodes[0].cpu_cap = .5
    a = audit_deployment(inst, sol, cfg)
    assert a["violations"] == ["capacity"]
    assert a["capacity_excess"][0]["cpu"] == .5 and a["nominal_cost"] is None


def test_profile_isolation_and_no_stale_nominal_schedule():
    inst, sol, cfg = example()
    fac = get_factory(inst, cfg)
    old = compute_schedule(inst, sol, fac, cfg)
    old.cmax = 10000.
    r = verify(inst, sol, fac, cfg, old)
    assert r.feasible and r.c_base == pytest.approx(6.514)
    with pytest.raises(ValueError, match="F4"):
        Context(inst, sol, old, fac, cfg)
    with pytest.raises(ValueError, match="F4"):
        apply_scenario(inst, "tight", {})
    with pytest.raises(ValueError, match="F4"):
        verify(inst, sol, fac, load_f3_config(), old)
    cfg["f4"]["io"]["control_s"] = 5.
    assert load_f4_config()["f4"]["io"]["control_s"] == .001
    assert "f4" not in load_f3_config().data


@pytest.mark.parametrize("field,value", [("deadline", 0.), ("recovery_window", -1.),
                                          ("recovery_window", float("nan"))])
def test_invalid_explicit_bound(field, value):
    inst, sol, cfg = example()
    setattr(inst, field, value)
    with pytest.raises(ValueError):
        apply_f4_sla(inst, cfg)
    with pytest.raises(ValueError):
        verify(inst, sol, get_factory(inst, cfg), cfg)


def test_cli_uses_explicit_bound_from_snapshot(tmp_path, monkeypatch, capsys):
    inst, sol, cfg = example()
    data, dep = tmp_path / "instance.json", tmp_path / "solution.json"
    data.write_text(json.dumps(instance_to_dict(inst)), encoding="utf8")
    dep.write_text(json.dumps(vars(sol)), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["verify_f4", str(data), str(dep), "--explicit-sla", "--check-grid"])
    main()
    assert json.loads(capsys.readouterr().out)["worst_completion_s"] == pytest.approx(11.036)
