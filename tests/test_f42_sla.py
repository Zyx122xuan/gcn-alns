"""F4.2 service tiers, revision boundaries and F4.1 data paths on tiny inputs."""
from copy import deepcopy

import pytest

from gcnalns.config import load_f4_config, load_f41_config, load_f42_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.fault_set import build_fault_set
from gcnalns.core.model import Solution
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_from_dict, instance_to_dict
from gcnalns.data.links import get_factory
from gcnalns.data.sla import apply_f4_sla, generate_sla
from gcnalns.reproductions.ra_moma_f2 import RAMOMAF2


def device_input(tier="medium"):
    node = dict(compute=1., cpu_cap=8., mem_cap=10., cpu_util=0., mem_util=0.,
                load=0., load_var=0., failure_rate=0., cost_coef=1.,
                layer="device", fault_domain="0")
    files = dict(output_mb={"0": 15.}, external={"0": []}, resident_mem={"0": .1})
    return dict(iid="device", workflow_name="one", deadline=99., recovery_window=42.,
                edges=[], data={}, nodes={"0": node}, tasks={"0": {"workload": 2.}},
                meta={"f4": files, "sla_scenario": tier})


@pytest.mark.parametrize("tier,alpha,beta", [
    ("tight", 1.75, .35), ("medium", 2., .60), ("loose", 3., 1.50),
])
def test_reference_tiers_apply_beta_to_heft_and_keep_upload_cost(tier, alpha, beta):
    cfg = load_f42_config()
    assert cfg["sla"]["scenarios"][tier] == {"alpha": alpha, "beta": beta}
    # A stale floor from a historical config cannot change F4.2.
    cfg["sla"]["r_floor"] = 999.
    inst = instance_from_dict(device_input(tier), cfg)
    # Compute 2s, upload 1.04s, edge write 0.016s.
    t = 3.056
    assert (inst.deadline, inst.recovery_window) == pytest.approx((alpha * t, beta * t))
    assert generate_sla(inst, cfg, tier) == pytest.approx((t, alpha * t, beta * t))
    assert inst.meta["beta"] == beta and "r_floor" not in inst.meta
    inputs = inst.meta["f4"]
    assert inputs["revision"] == "4.2"
    assert inputs["sla"] == dict(mode="reference", tier=tier, t_ref=pytest.approx(t),
                                 alpha=alpha, beta=beta, deadline_s=inst.deadline,
                                 task_delay_s=inst.recovery_window)
    assert inputs["original_sla"]["recovery_window"] == 42.
    sol = Solution({0: [0]}, {0: False})
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    assert [f.kind for f in build_fault_set(inst, sol, base)] == ["task", "node", "upload"]
    assert compute_cost(inst, sol, base, fac, cfg).comm == pytest.approx(.075)
    snap = instance_to_dict(inst)
    assert instance_to_dict(instance_from_dict(snap, cfg)) == snap


@pytest.mark.parametrize("old_profile", [load_f4_config, load_f41_config])
def test_upgrade_recalculates_w_and_prevents_reverse_mixing(old_profile):
    old_cfg = old_profile()
    old = instance_from_dict(device_input("tight"), old_cfg)
    assert old.meta["f4"]["sla"]["resume_s"] == 5.
    source = instance_to_dict(old)
    saved = deepcopy(source)
    cfg = load_f42_config()
    new = instance_from_dict(source, cfg)
    assert source == saved
    assert new.recovery_window == pytest.approx(.35 * 3.056)
    assert new.meta["f4"]["provenance"] == old.meta["f4"]["provenance"]
    assert new.meta["f4"]["original_sla"] == old.meta["f4"]["original_sla"]
    with pytest.raises(ValueError, match="revision"):
        instance_from_dict(instance_to_dict(new), old_cfg)
    with pytest.raises(ValueError, match="revision"):
        apply_f4_sla(old, cfg)
    cfg["sla"]["mode"] = "explicit"
    with pytest.raises(ValueError, match="historical W"):
        instance_from_dict(source, cfg)
    source["meta"]["f4"]["revision"] = "4.2"
    with pytest.raises(ValueError, match="resume_s"):
        instance_from_dict(source, cfg)


def test_explicit_w_is_already_a_task_delay_and_may_be_zero():
    cfg = load_f42_config()
    assert RAMOMAF2(cfg).name == "RA-MOMA-F4.2"
    cfg["sla"]["mode"] = "explicit"
    raw = device_input()
    raw["recovery_window"] = 0.
    inst = instance_from_dict(raw, cfg)
    assert inst.meta["f4"]["sla"] == dict(mode="explicit", deadline_s=99., task_delay_s=0.)
    assert "beta" not in inst.meta and "t_ref" not in inst.meta
    snap = instance_to_dict(inst)
    assert instance_to_dict(instance_from_dict(snap, cfg)) == snap
    with pytest.raises(ValueError, match="explicit"):
        generate_sla(inst, cfg)
    raw["meta"].update(t_ref=12., beta=.6, r_floor=2.)
    with pytest.raises(ValueError, match="historical W"):
        instance_from_dict(raw, cfg)


@pytest.mark.parametrize("beta", [-1., float("inf"), float("nan")])
def test_invalid_beta_rejected(beta):
    cfg = load_f42_config()
    cfg["sla"]["scenarios"]["medium"]["beta"] = beta
    with pytest.raises(ValueError, match="nonnegative W"):
        instance_from_dict(device_input(), cfg)
