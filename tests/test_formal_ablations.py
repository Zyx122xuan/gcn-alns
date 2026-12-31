"""Synthetic checks only. No formal instances, task graphs or resource hours."""
from copy import deepcopy
from dataclasses import asdict

import pytest

from gcnalns.algorithms.rc_alns_v3 import V3Options
from gcnalns.algorithms.rc_alns_v32 import RCALNSV32
from gcnalns.algorithms.rc_alns_v33 import RCALNSV33, V33Options
from gcnalns.experiments.verify_f4 import example
from results.f43_formal.ablations import METHODS, scheduler
from results.f43_formal.check_ablations import Observer


def small():
    inst, _, cfg = example(f43=True, explicit_sla=True)
    inst.deadline, inst.recovery_window = 12., 4.
    cfg["alns"]["max_iter"] = 48
    return inst, cfg


def test_only_registered_switches_are_changed_on_each_solver():
    _, cfg = small()
    before = deepcopy(cfg.data)
    no_directed = dict(scarcity_probability=0., chain_probability=0.)
    expected = {
        "V3.3": ({}, {}),
        "A1": (dict(joint=False), no_directed),
        "A2": ({}, no_directed),
        "A3": ({}, dict(group_probability=0.)),
        "A4": (dict(feedback=False), {}),
        "A5": ({}, dict(enabled=False)),
    }
    assert tuple(expected) == METHODS
    for method, (v3, v33) in expected.items():
        run = scheduler(method, cfg, 1901)
        assert asdict(run.v3) == asdict(V3Options()) | v3
        assert asdict(run.policy) == asdict(V33Options()) | v33
    assert cfg.data == before
    with pytest.raises(ValueError):
        scheduler("unregistered", cfg, 1901)


def test_a4_changes_both_loops_without_disabling_pool_checks_or_affecting_later_runs():
    inst, cfg = small()
    a4, proposals, _ = Observer().trace(scheduler("A4", cfg, 1901), inst)
    default, control, _ = Observer().trace(scheduler("V3.3", cfg, 1901), inst)
    assert proposals != control
    for mode in ("ordinary", "recovery"):
        assert a4["counts"][mode + "_hits"] > 0
        assert a4["counts"][mode + "_penalties"] == 0
        assert default["counts"][mode + "_penalties"] > 0
    assert a4["counts"]["regression"] == default["counts"]["regression"] == 1


def test_a1_a2_a3_operator_counts():
    inst, cfg = small()
    counts = {m: Observer().trace(scheduler(m, cfg, 1901), inst)[0]["counts"]
              for m in ("A1", "A2", "A3")}
    for method in ("A1", "A2"):
        assert counts[method]["scarcity_attempts"] == counts[method]["chain_attempts"] == 0
    assert counts["A1"]["joint"] == counts["A1"]["wide_joint_moves"] == 0
    assert counts["A2"]["joint"] > 0
    assert counts["A3"]["group_moves"] == 0


@pytest.mark.parametrize("method,reference,version", [
    ("V3.3", RCALNSV33, "v33"),
    ("A5", RCALNSV32, "v32"),
])
def test_frozen_control_and_a5_match_every_proposal_and_event(method, reference, version):
    inst, cfg = small()
    summary, steps, events = Observer().trace(scheduler(method, cfg, 1901), inst)
    assert events and steps and summary["counts"]["regression"] == int(method == "V3.3")
    assert (steps, events) == Observer().trace(reference(cfg, seed=1901), inst, version)[1:]
