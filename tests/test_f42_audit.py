"""F4.2 audit output and version-safe summaries on fixed inputs."""
import json
import math
import sys

import pandas as pd
import pytest

from gcnalns.core.fault_set import Fault
from gcnalns.core.model import Solution
from gcnalns.core.recovery import effective_budget, estimate_rmax, verify
from gcnalns.core.recovery_f4 import Replay
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_to_dict
from gcnalns.data.links import get_factory
from gcnalns.eval.aggregate import summarize
from gcnalns.experiments.verify_f4 import audit_deployment, example, main
from gcnalns.utils.provenance import json_safe


def test_cli_separates_first_commit_delay_from_resumption_and_wait(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["verify_f4", "--f42", "--check-grid"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["model"] == "f4.2" and report["sla"]["tier"] == "medium"
    assert report["sla"]["t_ref"] == pytest.approx(6.035)
    assert report["sla"]["beta"] == .60
    assert report["task_delay_limit_s"] == pytest.approx(3.621)
    assert report["deadline_s"] == pytest.approx(12.070)
    assert report["nominal_s"] == pytest.approx(7.885)
    assert report["nominal_cost"]["total"] == pytest.approx(6.165)
    assert report["worst_completion_s"] == pytest.approx(11.925)
    assert report["deadline_slack_s"] == pytest.approx(.145)
    assert report["worst_resumption_s"] == pytest.approx(3.)
    assert report["worst_result_wait_s"] == pytest.approx(4.056)
    assert report["worst_task_delay_s"] == pytest.approx(4.040)
    assert report["task_delay_slack_s"] == pytest.approx(-.419)
    assert report["worst_task_delay_by_kind_s"] == pytest.approx(
        {"task": 3.842, "node": 3.842, "link": 0., "upload": 4.040})
    assert not report["feasible"] and report["violations"] == ["task_delay"]
    assert "resume_limit_s" not in report and "resume_slack_s" not in report
    assert (report["events"], report["crosscheck_events"]) == (41, 49)
    peak = report["witnesses"]["task_delay"]
    assert (peak["task"], peak["time"], peak["side"]) == (0, 3.04, "left")
    assert peak["nominal_first_commit_s"] == pytest.approx(3.056)
    assert peak["actual_first_commit_s"] == pytest.approx(7.096)
    assert peak["task_delay_s"] == pytest.approx(peak["actual_first_commit_s"]
                                                 - peak["nominal_first_commit_s"])
    assert peak["recovery_operations"]["compute"] == 0.


def test_explicit_task_limit_and_rejection_reasons(tmp_path, monkeypatch, capsys):
    inst, sol, cfg = example(f42=True, explicit_sla=True)
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    assert estimate_rmax(inst, sol, base, fac, cfg) == pytest.approx(4.04)
    assert effective_budget(inst, base.cmax) == inst.recovery_window == 5.
    assert audit_deployment(inst, sol, cfg)["feasible"]
    data = tmp_path / "snapshot.json"
    dep = tmp_path / "placement.json"
    data.write_text(json.dumps(instance_to_dict(inst)), encoding="utf8")
    dep.write_text(json.dumps(vars(sol)), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["verify_f4", "--f42", str(data), str(dep), "--explicit-sla"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["feasible"] and report["sla"]["task_delay_s"] == 5.
    inst.deadline = 11.
    assert audit_deployment(inst, sol, cfg)["violations"] == ["deadline"]
    inst.recovery_window = 3.9
    assert audit_deployment(inst, sol, cfg)["violations"] == ["deadline", "task_delay"]
    with pytest.raises(ValueError, match="one F4 revision"):
        example(f41=True, f42=True)


def test_failed_placement_of_queued_work_does_not_invent_task_delay():
    inst, _, cfg = example(f42=True)
    sol = Solution({i: [1] for i in range(3)}, dict.fromkeys(range(3), False))
    # Each job can run on worker 1. On other workers only job 0 fits.
    inst.workflow.tasks[1].resource = 2.
    for k in (0, 2, 3):
        inst.continuum.nodes[k].cpu_cap = 1.
    fac = get_factory(inst, cfg)
    ctx = Replay(inst, sol, compute_schedule(inst, sol, fac, cfg), cfg)
    failure = Fault("node", k=1)
    before_dispatch = ctx.at(failure, 0.)
    assert math.isinf(before_dispatch.end) and before_dispatch.task_delay == 0.
    during_first_job = ctx.at(failure, 1.)
    assert math.isinf(during_first_job.end)
    assert during_first_job.task_delay == pytest.approx(2.5)
    during_second_job = ctx.at(failure, 3.)
    assert math.isinf(during_second_job.task_delay) and during_second_job.delay_task == 1
    assert not verify(inst, sol, fac, cfg, feasibility_only=True).feasible
    report = json_safe(audit_deployment(inst, sol, cfg, check_grid=True))
    assert report["violations"] == ["unrecoverable"]
    assert report["witnesses"]["task_delay"]["actual_first_commit_s"] is None
    json.dumps(report, allow_nan=False)


def test_summaries_never_average_different_w_definitions():
    df = pd.DataFrame([
        dict(algorithm="fixed", model="f4.1", feasible=True, r_max=3.),
        dict(algorithm="fixed", model="f4.2", feasible=True, r_max=4., worst_task_delay=4.,
             task_delay_slack=1., worst_resumption=3., worst_result_wait=7.),
        dict(algorithm="fixed", feasible=True, r_max=20.),
    ])
    summary = summarize(df, ["algorithm"])
    assert len(summary) == 3
    row = summary[summary.model.eq("f4.2")].iloc[0]
    assert row.r_max_mean == row.worst_task_delay_mean == 4.
    assert row.task_delay_slack_feas_mean == 1.
    assert row.worst_resumption_mean == 3.
    assert "model" not in summarize(df.iloc[:1], ["algorithm"])
    failed = dict(algorithm="fixed", model="f4.2", feasible=False, r_max="inf",
                  worst_task_delay="inf", task_delay_slack="-inf")
    mixed = summarize(pd.concat([df, pd.DataFrame([failed])]), ["algorithm"])
    row = mixed[mixed.model.eq("f4.2")].iloc[0]
    assert row.feasible_mean == .5 and row.worst_task_delay_feas_mean == 4.
