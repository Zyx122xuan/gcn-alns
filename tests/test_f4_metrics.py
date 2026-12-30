"""Fixed two-stage examples for F4 reporting. No solver involved."""
import pytest

from gcnalns.config import load_f4_config
from gcnalns.core.f4_io import recovery_charges
from gcnalns.core.fault_set import Fault
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery_f4 import Replay
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.eval.metrics import F4_METRIC_FIELDS, evaluate, mean_queue_wait


def example():
    cfg = load_f4_config()
    wf = Workflow("chain", {0: Task(0, 2.), 1: Task(1, 3.)}, [(0, 1)], {(0, 1): 20.})
    nodes = {k: Node(k, 1., 16., 16., 0., 0., 0., 1., layer, str(k),
                     cpu_util=0., mem_util=0.)
             for k, layer in enumerate(["cloud", "edge", "device"])}
    f4 = {"output_mb": {"0": 20., "1": 0.}, "resident_mem": {"0": 0.5, "1": 0.5},
          "external": {"0": [{"layer": "edge", "mb": 50.}], "1": []}}
    inst = Instance("chain", wf, Continuum(nodes, {}), 100., 50., meta={"f4": f4})
    sol = Solution({0: [0], 1: [1]}, {0: False, 1: False})
    return inst, sol, cfg


def test_queue_wait_excludes_external_and_dependency_reads():
    inst, sol, cfg = example()
    fac = get_factory(inst, cfg)
    sched = compute_schedule(inst, sol, fac, cfg)
    # Input 0 arrives at 1.061. Producer commits at 3.082. Its 20 MB
    # transfer includes 0.021 read + 0.410 network seconds.
    assert sched.start[0, 0] == pytest.approx(1.061)
    assert sched.start[1, 1] == pytest.approx(3.513)
    assert mean_queue_wait(inst, sol, sched, fac) == pytest.approx(0.)
    sched.start[1, 1] += 3.
    assert mean_queue_wait(inst, sol, sched, fac) == pytest.approx(1.5)


def test_f4_summary_separates_delivery_recovery_and_cost():
    inst, sol, cfg = example()
    row = evaluate(inst, sol, cfg, "fixed")
    assert set(F4_METRIC_FIELDS) <= row.keys()
    assert row["model"] == "f4" and row["feasible"]
    assert row["cost_storage"] == pytest.approx(.09)  # read 50 + write 20 + read 20
    assert row["cost_comm"] == pytest.approx(.70)
    assert row["cost_total"] == pytest.approx(5.79)
    assert row["cost_reserve"] == row["cost_recovery"] == 0.
    assert row["avg_queue_wait"] == pytest.approx(0.)
    assert row["c_base"] == pytest.approx(6.514)
    assert row["worst_delay"] == pytest.approx(row["c_worst"] - row["c_base"])
    assert row["avg_delay"] == row["avg_recovery"]
    assert row["resume_slack"] == pytest.approx(50. - row["r_max"])
    assert row["deadline_slack"] == pytest.approx(100. - row["c_worst"])
    assert row["safety_margin"] == min(row["resume_slack"], row["deadline_slack"])
    assert row["n_faults_by_kind"]["external"] == 1
    assert row["n_faults_by_kind"]["link"] == 1
    assert row["events"] and row["witnesses"]


def test_retry_of_external_read_billed_once_and_separate_from_nominal():
    inst, sol, cfg = example()
    base = compute_schedule(inst, sol, get_factory(inst, cfg), cfg)
    replay = Replay(inst, sol, base, cfg)
    trace = {}
    replay.at(Fault("external", i=0, j=0, l=0), .5, trace=trace)
    assert trace["recovery_reads"] == [("edge", 0, 50.)]
    assert recovery_charges(inst, trace, cfg) == pytest.approx(
        dict(compute=0., storage=.05, network=.5, total=.55))


@pytest.mark.parametrize("incomplete", [True, False])
def test_f4_invalid_deployment_has_no_bill_or_timing(incomplete):
    inst, sol, cfg = example()
    if incomplete:
        del sol.placement[0]
    else:
        inst.workflow.tasks[0].resource = 1000.
    row = evaluate(inst, sol, cfg, "fixed")
    assert not row["feasible"] and row["events"] == 0
    assert row["r_eff"] == inst.recovery_window
    for field in ("c_base", "c_worst", "r_max", "avg_delay", "worst_delay",
                  "avg_queue_wait", "cost_total", "cost_storage", "cost_compute"):
        assert row[field] is None
