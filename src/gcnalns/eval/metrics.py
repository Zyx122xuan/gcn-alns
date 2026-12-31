"""Per-run evaluation metrics (Spec sec.18).

Every algorithm's solution is scored through the *same* recovery verifier so the
comparison is apples-to-apples. ``evaluate`` returns a flat dict (one experiment
record) covering all reported metrics:

* feasibility / SLA: feasible flag, sla_violation, safety margin
* recovery: r_max is the W metric. F4/F4.1 limit time to resume, F4.2
  limits the delay of an interrupted task's first committed result.
  worst_delay and avg_delay are workflow completion delays.
* makespan: no-fault (c_base) and worst-case post-fault (c_worst)
* cost: compute/backup/comm/reserve/recovery, plus storage under F4
* fault-tolerance: active-backup ratio, fault-set size |Omega|
* efficiency: scheduling runtime, recovery-verification time, GCN inference
  time, convergence iteration, candidate prune ratio
"""
from __future__ import annotations

import time

from ..config import Config
from ..core.cost import compute_cost
from ..core.f4_io import read_io
from ..core.model import Instance, Solution
from ..core.recovery import verify
from ..core.schedule_eval import compute_schedule, require_f4_revision
from ..data.links import get_factory

METRIC_FIELDS = (
    "iid", "algorithm", "workflow_type", "scale", "load", "sla_scenario", "rep",
    "num_tasks", "num_nodes", "deadline", "sla_recovery_window",
    "feasible", "sla_violation", "found_feasible",
    "c_base", "c_worst", "r_max", "r_eff", "avg_recovery", "safety_margin",
    "n_faults", "active_backup_ratio",
    "cost_total", "cost_compute", "cost_backup", "cost_comm",
    "cost_reserve", "cost_recovery",
    "runtime", "verify_time", "gcn_infer_time", "convergence_iter",
    "first_feasible_iter", "prune_ratio",
)

F4_METRIC_FIELDS = METRIC_FIELDS + (
    "model", "cost_storage", "deadline_slack", "resume_slack", "worst_result_wait",
    "worst_delay", "avg_delay", "events", "witnesses", "avg_queue_wait",
)

F42_METRIC_FIELDS = tuple(k for k in F4_METRIC_FIELDS if k != "resume_slack") + (
    "worst_task_delay", "task_delay_slack", "worst_resumption", "t_ref", "alpha", "beta",
    "external_retry",
)


def active_backup_ratio(instance: Instance, solution: Solution) -> float:
    tasks = instance.workflow.tasks
    if not tasks:
        return 0.0
    n_active = sum(1 for i in tasks if solution.is_active(i))
    return n_active / len(tasks)


def fault_metrics(res):
    fields = {"n_faults_by_kind": {k:len(v) for k,v in res.by_kind.items()}}
    for kind, values in res.by_kind.items():
        fields[f"r_max_{kind}"] = max(values) if values else None
        fields[f"avg_r_{kind}"] = sum(values)/len(values) if values else None
    return fields


def _f4_ready(instance, sched, cfg, i, k):
    """External reads start at zero, internal reads at the selected commit."""
    ready = 0.
    for item in instance.meta["f4"]["external"].get(str(i), ()):
        ready = max(ready, read_io(instance, item["layer"], k, item["mb"], cfg).seconds)
    for p in instance.workflow.predecessors(i):
        q = sched.input_sources[p, i, k]
        mb = instance.workflow.data.get((p, i), 0.)
        read = read_io(instance, instance.continuum.nodes[q].layer, k, mb, cfg, source_node=q)
        ready = max(ready, sched.finish[p, q] + read.seconds)
    return ready


def mean_queue_wait(instance, solution, sched, factory, cfg=None):
    """Time spent ready for processing but waiting on a serialized node."""
    waits = []
    wf = instance.workflow
    if "f4" in instance.meta:
        cfg = cfg if cfg is not None else factory.cfg
        require_f4_revision(instance, cfg)
    for (i,k),start in sched.start.items():
        if "f4" in instance.meta:
            ready = _f4_ready(instance, sched, cfg, i, k)
        else:
            ready = max((min(sched.finish[p,q]+factory.comm_delay(q,k,wf.data.get((p,i),0.0))
                             for q in solution.replicas(p)) for p in wf.predecessors(i)), default=0.0)
        waits.append(max(0.0,start-ready))
    return sum(waits)/len(waits) if waits else None


def evaluate(instance: Instance, solution: Solution, cfg: Config,
             algorithm: str, factory=None, scheduler=None, rep: int = 0,
             ) -> dict:
    """Compute the full metric record for one (instance, solution) run."""
    factory = factory or get_factory(instance, cfg)
    f4 = cfg.get("recovery.model") == "f4"
    # F4 checks structure and resources before scheduling. An incomplete
    # candidate must not be assigned a cheap partial bill or a zero duration.
    sched = None if f4 else compute_schedule(instance, solution, factory, cfg)

    # Use the scheduler's ablation (if any) so the final verification matches
    # the dynamic-reschedule policy the search assumed.
    ablation = getattr(scheduler, "ablation", None) if scheduler else None
    t0 = time.perf_counter()
    res = verify(instance, solution, factory, cfg, sched, ablation=ablation)
    verify_time = time.perf_counter() - t0

    available = not f4 or res.events > 0
    bd = queue_wait = None
    if available:
        if f4:
            sched = compute_schedule(instance, solution, factory, cfg)
        bd = compute_cost(instance, solution, sched, factory, cfg,
                          recovery_cost=res.recovery_cost)
        queue_wait = mean_queue_wait(instance, solution, sched, factory, cfg)

    meta = instance.meta
    runtime = getattr(scheduler, "runtime", 0.0) if scheduler else 0.0
    conv = getattr(scheduler, "convergence_iter", 0) if scheduler else 0
    first_feas = getattr(scheduler, "first_feasible_iter", -1) if scheduler else -1
    prune = getattr(scheduler, "prune_ratio", 0.0) if scheduler else 0.0
    gcn_t = getattr(scheduler, "gcn_infer_time", 0.0) if scheduler else 0.0

    additional = {}
    if f4:
        revision = cfg.get("f4.revision")
        additional = {
            "model": f"f{revision}" if revision else "f4",
            "cost_storage": bd.storage if available else None,
            "deadline_slack": instance.deadline - res.c_worst if available else None,
            "worst_result_wait": res.worst_result_wait if available else None,
            "worst_delay": res.worst_delay if available else None,
            # avg_recovery remains the historical mean completion delay.
            "avg_delay": res.avg_recovery if available else None,
            "events": res.events,
            "witnesses": res.witnesses,
        }
        w_slack = instance.recovery_window - res.r_max if available else None
        if revision == "4.2":
            # Explicit limits have no reference parameters. Ignore stale
            # values from older snapshots kept under original_sla.
            sla = meta["f4"].get("sla", {})
            additional.update(
                model="f4.3" if res.external_retry == "file" else "f4.2",
                external_retry=res.external_retry,
                worst_task_delay=res.r_max if available else None,
                task_delay_slack=w_slack,
                worst_resumption=res.worst_resumption if available else None,
                t_ref=sla.get("t_ref"), alpha=sla.get("alpha"), beta=sla.get("beta"),
            )
        else:
            additional["resume_slack"] = w_slack
    return {
        "iid": instance.iid,
        "algorithm": algorithm,
        "workflow_type": meta.get("workflow_type", instance.workflow.name),
        "scale": meta.get("scale", ""),
        "load": meta.get("load", ""),
        "sla_scenario": meta.get("sla_scenario", ""),
        "rep": rep,
        "num_tasks": instance.workflow.num_tasks,
        "num_nodes": instance.continuum.num_nodes,
        "deadline": instance.deadline,
        "sla_recovery_window": instance.recovery_window,
        "feasible": bool(res.feasible),
        "sla_violation": 0.0 if res.feasible else 1.0,
        "found_feasible": bool(solution.meta.get("found_feasible", res.feasible)),
        "c_base": res.c_base if available else None,
        "c_worst": res.c_worst if available else None,
        "r_max": res.r_max if available else None,
        "r_eff": res.r_eff,
        "avg_recovery": res.avg_recovery if available else None,
        "safety_margin": res.margin if available else None,
        "n_faults": res.n_faults,
        "active_backup_ratio": active_backup_ratio(instance, solution),
        "cost_total": bd.total if available else None,
        "cost_compute": bd.compute if available else None,
        "cost_backup": bd.backup if available else None,
        "cost_comm": bd.comm if available else None,
        "cost_reserve": bd.reserve if available else None,
        "cost_recovery": bd.recovery if available else None,
        "runtime": runtime,
        "verify_time": verify_time,
        "gcn_infer_time": gcn_t,
        "convergence_iter": conv,
        "first_feasible_iter": first_feas,
        "prune_ratio": prune,
        "avg_queue_wait": queue_wait,
        **additional,
        **fault_metrics(res),
    }
