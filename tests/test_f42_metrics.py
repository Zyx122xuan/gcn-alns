"""F4.2 metrics, fixed-candidate scoring and validation caches. No search."""
import pytest

from gcnalns.algorithms.alns.insertion import Repairer
from gcnalns.algorithms.alns.solver import _ScreenCache
from gcnalns.algorithms.ra_repair import _candidates
from gcnalns.algorithms.rc_alns_v2 import Start
from gcnalns.config import load_f41_config, load_f42_config
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.eval.metrics import F4_METRIC_FIELDS, F42_METRIC_FIELDS, evaluate


def fixed_plan(cfg):
    # The unprotected job finishes early even if a retry is required.
    # Two simultaneous copies keep the long job's original first commit.
    tasks = {0: Task(0, 4.), 1: Task(1, 100.)}
    nodes = {k: Node(k, 1., 8., 10., 0., 0., 0., 1., "cloud", str(k),
                     cpu_util=0., mem_util=0.) for k in range(4)}
    fields = dict(revision=cfg.get("f4.revision"), output_mb={"0": 0., "1": 0.},
                  resident_mem={"0": .1, "1": .1}, external={"0": [], "1": []})
    inst = Instance("fixed", Workflow("fixed", tasks, [], {}), Continuum(nodes, {}),
                    200., 2.5, {"f4": fields})
    return inst, Solution({0: [0], 1: [1, 2]}, {0: False, 1: True})


def test_task_delay_is_separate_from_workflow_delay_resume_and_wait():
    cfg = load_f42_config()
    inst, sol = fixed_plan(cfg)
    row = evaluate(inst, sol, cfg, "fixed")
    assert set(F42_METRIC_FIELDS) <= row.keys() and "resume_slack" not in row
    assert row["model"] == "f4.2" and not row["feasible"]
    assert row["r_max"] == row["worst_task_delay"] == pytest.approx(5.501)
    assert row["r_max_node"] == row["r_max_task"] == pytest.approx(5.501)
    assert row["worst_resumption"] == pytest.approx(2.)
    assert row["worst_result_wait"] == pytest.approx(100.001)
    assert row["worst_delay"] == row["avg_delay"] == 0.
    assert row["deadline_slack"] == pytest.approx(99.999)
    assert row["task_delay_slack"] == row["safety_margin"] == pytest.approx(-3.001)
    assert row["t_ref"] is row["alpha"] is row["beta"] is None
    assert row["cost_recovery"] == 0.
    inst.recovery_window = 5.501
    row = evaluate(inst, sol, cfg, "fixed")
    assert row["feasible"] and row["task_delay_slack"] == pytest.approx(0.)
    assert row["worst_result_wait"] > row["sla_recovery_window"]


def test_invalid_plan_does_not_report_zero_delay_or_slack():
    cfg = load_f42_config()
    inst, sol = fixed_plan(cfg)
    del sol.placement[0]
    row = evaluate(inst, sol, cfg, "fixed")
    assert not row["feasible"] and row["events"] == 0
    for key in ("worst_task_delay", "task_delay_slack", "worst_resumption",
                "worst_result_wait", "worst_delay", "cost_total"):
        assert row[key] is None


def test_retry_mode_is_reported_without_changing_revision():
    cfg = load_f42_config()
    inst, sol = fixed_plan(cfg)
    for policy, model in [("request", "f4.2"), ("file", "f4.3")]:
        cfg["f4"]["external_retry"] = policy
        row = evaluate(inst, sol, cfg, "fixed")
        assert row["external_retry"] == policy and row["model"] == model
        assert cfg.get("f4.revision") == "4.2"


def test_reference_parameters_are_taken_from_current_sla_only():
    cfg = load_f42_config()
    inst, sol = fixed_plan(cfg)
    inst.meta["f4"]["original_sla"] = {"t_ref": 1., "alpha": 1., "beta": 1.}
    inst.meta["f4"]["sla"] = {"mode": "reference", "t_ref": 100.001, "alpha": 2., "beta": .6}
    inst.deadline, inst.recovery_window = 2. * 100.001, .6 * 100.001
    row = evaluate(inst, sol, cfg, "fixed")
    assert (row["t_ref"], row["alpha"], row["beta"]) == (100.001, 2., .6)
    assert row["r_eff"] == row["sla_recovery_window"] == row["beta"] * row["t_ref"]


def test_same_placement_cache_and_violation_pool_use_correct_w_metric():
    cache = _ScreenCache()
    cache.pool[("node", 0)] = None
    for cfg in (load_f41_config(), load_f42_config()):
        inst, sol = fixed_plan(cfg)
        fac = get_factory(inst, cfg)
        base = compute_schedule(inst, sol, fac, cfg)
        alg = Start(cfg)
        alg.view = inst
        alg._verification_cache = cache
        res = alg._verify_deployment(inst, sol, fac, base)
        assert alg.verification_hits == 0
        violation, key = alg.pooled(inst, sol, base, inst.recovery_window, fac)
        if cfg.get("f4.revision") == "4.1":
            row = evaluate(inst, sol, cfg, "fixed")
            assert set(F4_METRIC_FIELDS) <= row.keys() and "task_delay_slack" not in row
            assert row["resume_slack"] == pytest.approx(.5)
            assert res.feasible and violation == 0. and key is None
        else:
            assert not res.feasible and violation == pytest.approx(3.001)
            assert key == ("node", 0)
            assert _candidates(inst, sol, base, res) == [0]
        assert alg._quick_eval(inst, sol, fac)[5] == res.feasible


def test_insertion_estimates_late_retry_with_device_upload_and_write():
    for cfg in (load_f41_config(), load_f42_config()):
        inst, _ = fixed_plan(cfg)
        inst.continuum.nodes[0].layer = "device"
        inst.meta["f4"]["output_mb"]["0"] = 15.
        inst.meta["f4"]["external"]["0"] = [{"layer": "edge", "mb": 15.}]
        r = Repairer(inst, get_factory(inst, cfg), cfg, inst.recovery_window)
        read = r.candidate(0, 0).read_time
        assert read == pytest.approx(1.056)
        expected = 1.5 + read
        if cfg.get("f4.revision") == "4.2":
            expected += 4. + 1.056
        assert r.rec_risk(0, 0, read) == pytest.approx(expected)
