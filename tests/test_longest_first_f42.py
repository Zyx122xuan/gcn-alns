"""Deterministic F4.2 baseline checks on hand-sized plans only."""
import pytest

from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.algorithms.longest_first import LongestFirst, longest_first
from gcnalns.config import load_f41_config, load_f42_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Continuum, Instance, Node, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory


def tiny(work=(1., 8.), n=3, w=3.):
    cfg = load_f42_config()
    tasks = {i: Task(i, p, ranku=p) for i, p in enumerate(work)}
    nodes = {k: Node(k, 1., 8., 10., 0., 0., 0., 1., "edge", str(k),
                     cpu_util=0., mem_util=0.) for k in range(n)}
    fields = dict(revision="4.2", output_mb={str(i): 0. for i in tasks},
                  resident_mem={str(i): .1 for i in tasks}, external={str(i): [] for i in tasks})
    inst = Instance("fixed", Workflow("fixed", tasks, [], {}), Continuum(nodes, {}),
                    100., w, {"f4": fields})
    return inst, cfg


def confirm(inst, sol, cfg):
    fac = get_factory(inst, cfg)
    result = verify(inst, sol, fac, cfg)
    assert result.feasible == sol.meta["found_feasible"]
    if result.feasible:
        sched = compute_schedule(inst, sol, fac, cfg)
        assert sol.meta["longest_first"]["cost"] == compute_cost(inst, sol, sched, fac, cfg).total
    else:
        assert sol.meta["longest_first"]["cost"] is None
    return result.feasible


def test_start_without_protection_and_stop_after_first_feasible_prefix():
    inst, cfg = tiny()
    primary = ba_heft(inst, cfg, backup=False)
    run = LongestFirst(cfg, seed=10)
    sol = run.schedule(inst)
    assert confirm(inst, sol, cfg)
    assert all(hosts[0] == primary.placement[i][0] for i, hosts in sol.placement.items())
    assert sol.meta["longest_first"]["added"] == [(1, 1)]
    assert sol.mode == {0: False, 1: True}
    assert run.r1_stats.attempts == 1 and run.r1_stats.deleted == 0
    assert sol.meta["longest_first"]["checks"] == 3
    assert longest_first(inst, cfg).placement == sol.placement
    inst.recovery_window = 100.
    sol = run.schedule(inst)
    assert sol.placement == primary.placement and confirm(inst, sol, cfg)
    assert sol.meta["longest_first"]["status"] == "primary_feasible"
    assert sol.meta["longest_first"]["checks"] == 1 and run.r1_stats.attempts == 0


def test_duration_uses_primary_speed_then_task_id_and_skips_capacity_failures():
    inst, cfg = tiny(work=(10., 5., 5.), n=4, w=0.)
    # Worker 0 runs the heaviest job in 1s. The other 5s jobs get priority.
    inst.continuum.nodes[0].compute = 10.
    inst.continuum.nodes[0].cpu_cap = 1.
    for i in (1, 2):
        inst.workflow.tasks[i].resource = 2.
    sol = longest_first(inst, cfg)
    assert sol.placement[0][0] == 0
    assert [i for i, _ in sol.meta["longest_first"]["added"]] == [1, 2, 0]
    assert not confirm(inst, sol, cfg)
    assert sol.meta["longest_first"]["status"] == "exhausted"
    assert sol.meta["longest_first"]["r1_attempts"] == 0

    inst, cfg = tiny(work=(4.,), n=3, w=1.)
    inst.continuum.nodes[1].fault_domain = inst.continuum.nodes[0].fault_domain
    inst.continuum.nodes[2].mem_cap = 1.
    sol = longest_first(inst, cfg)
    assert not confirm(inst, sol, cfg)
    assert sol.meta["longest_first"]["skipped"] == [0]
    assert sol.meta["longest_first"]["checks"] == 1
    assert sol.placement == {0: [0]}


def test_r1_can_remove_earlier_long_job_after_protecting_short_io_heavy_job():
    inst, cfg = tiny(work=(4., 2.), n=4, w=6.)
    # At 150 MB a process retry needs 3.916s to re-read the data. A 2s
    # computation can therefore break W, while a 4s CPU-only retry fits.
    inst.meta["f4"]["external"]["1"] = [{"layer": "edge", "mb": 150.}]
    sol = longest_first(inst, cfg)
    assert confirm(inst, sol, cfg)
    record = sol.meta["longest_first"]
    assert [i for i, _ in record["added"]] == [0, 1]
    assert record["r1_deleted"] == 1
    assert sol.mode == {0: False, 1: True}


def test_unplaceable_long_job_does_not_prevent_a_later_useful_backup():
    inst, cfg = tiny(work=(4., 2.), n=3, w=6.)
    inst.meta["f4"]["external"]["1"] = [{"layer": "edge", "mb": 150.}]
    inst.workflow.tasks[0].resource = 2.
    # Nodes 0 and 1 share a domain, node 2 only fits the short job.
    inst.continuum.nodes[1].fault_domain = inst.continuum.nodes[0].fault_domain
    inst.continuum.nodes[2].cpu_cap = 1.
    sol = longest_first(inst, cfg)
    assert sol.meta["longest_first"]["skipped"] == [0]
    assert sol.meta["longest_first"]["added"] == [(1, 2)]
    assert confirm(inst, sol, cfg)


def test_baseline_refuses_mixed_rules():
    inst, cfg = tiny()
    with pytest.raises(ValueError, match="F4.2"):
        longest_first(inst, load_f41_config())
    cfg["alns"]["m_max"] = 3
    with pytest.raises(ValueError, match="m_max"):
        longest_first(inst, cfg)
