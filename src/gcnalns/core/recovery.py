"""Recovery simulator / verifier (Modeling doc sec.8, Spec sec.8-13, 5.2).

F4 dispatches to recovery_f4. Its independent recovery limit applies to
resumption in F4/F4.1 and to interrupted-task result delay in F4.2.
The workflow-delay equations below describe the older profiles only.

THE correctness gate. Every algorithm calls this verifier so SLA feasibility is
judged identically. For a solution chi and each controllable single-point fault
omega in Omega(chi) it computes the post-fault makespan C_max^omega via a
fault-aware forward re-simulation, then:

    R_omega   = max(0, C_max^omega - C_max^0)
    R_max     = max_omega R_omega
    R_eff     = min(R^max, D - C_max^0)              (effective recovery budget)
    feasible  = complete deployment with CPU/memory capacity respected,
                C_max^0 <= D  and  R_max <= R_eff

Default first_start timing (Spec sec.9). For F2 and F3 see recovery_ct.
* task instance fault: t_omega = planned finish of that instance
* node fault:          t_omega = earliest start among that node's instances
* link fault:          t_omega = planned transfer completion time

Recovery semantics:
* active backup + healthy replica -> switch:
      C_rec = min_{healthy} max(f_r, t_omega + det + sw + sync)
* otherwise (passive / all replicas hit) -> dynamic reschedule + recompute:
      F'_i = max(input_ready, node_free[k'], t_omega + det + replan) + queue + p_ik'
  recovery node chosen by RecCost (Spec sec.12); infeasible -> +inf.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field

from ..config import Config
from ..data.links import LinkFactory
from .dag import schedule_order
from .fault_set import Fault, build_fault_set
from .model import Instance, Solution
from .protection import check_protection_policy
from .verify_v11 import Rejected
from .schedule_eval import (
    CRITICAL_TIME_MODELS,
    ScheduleResult,
    check_resource_feasibility,
    compute_schedule,
    exec_time,
    require_utilization,
)

INF = float("inf")


@dataclass
class RecoveryResult:
    c_base: float = 0.0
    c_worst: float = 0.0
    r_max: float = 0.0
    r_eff: float = 0.0
    margin: float = 0.0
    feasible: bool = False
    per_fault: dict[str, float] = field(default_factory=dict)     # label -> R_omega
    per_fault_cmax: dict[str, float] = field(default_factory=dict)
    by_kind: dict[str, list[float]] = field(default_factory=dict)  # kind -> [R_omega...]
    n_faults: int = 0
    avg_recovery: float = 0.0
    recovery_cost: float = 0.0


# ---------------------------------------------------------------------------
# Fault timing
# ---------------------------------------------------------------------------
def _fault_time(fault: Fault, sched: ScheduleResult, instance: Instance,
                factory: LinkFactory) -> float:
    if fault.kind == "task":
        return sched.finish[(fault.i, fault.k)]
    if fault.kind == "node":
        starts = [s for (i, k), s in sched.start.items() if k == fault.k]
        return min(starts) if starts else 0.0
    if fault.kind == "domain":
        nodes = instance.continuum.nodes
        starts = [s for (i, k), s in sched.start.items()
                  if nodes[k].fault_domain == fault.domain]
        return min(starts) if starts else 0.0
    # link: producer finish on k + comm to l
    d = instance.workflow.data.get((fault.i, fault.j), 0.0)
    return sched.finish[(fault.i, fault.k)] + factory.comm_delay(fault.k, fault.l, d)


# ---------------------------------------------------------------------------
# Recovery-node selection (Spec sec.12)
# ---------------------------------------------------------------------------
def _rec_cost(instance: Instance, solution: Solution, i: int, k: int,
              f_omega: dict[int, float], node_omega: dict[int, int],
              factory: LinkFactory, cfg: Config) -> float:
    rc = cfg["rec_cost"]
    node = instance.continuum.nodes[k]
    wf = instance.workflow
    p_ik = exec_time(instance, i, k)
    comm_in = 0.0
    for p in wf.predecessors(i):
        d = wf.data.get((p, i), 0.0)
        kp = node_omega.get(p, k)
        comm_in += factory.comm_delay(kp, k, d)
    risk = wf.tasks[i].criticality * (1.0 - math.exp(-node.failure_rate * p_ik))
    cost = node.cost_coef * p_ik
    return (rc["theta1"] * node.queue_wait + rc["theta2"] * comm_in
            + rc["theta3"] * p_ik + rc["theta4"] * risk + rc["theta5"] * cost)


def _choose_recovery_node(instance: Instance, solution: Solution, i: int,
                          forbidden_nodes: set[int], forbidden_domains: set[str],
                          used_cpu: dict[int, float], used_mem: dict[int, float],
                          f_omega: dict[int, float], node_omega: dict[int, int],
                          factory: LinkFactory, cfg: Config,
                          allowed_domains: set[str] | None = None) -> int | None:
    task = instance.workflow.tasks[i]
    best, best_cost = None, INF
    for k, node in instance.continuum.nodes.items():
        if k in forbidden_nodes:
            continue
        if node.fault_domain in forbidden_domains:
            continue
        # w/o Dynamic Resched: restrict recompute to the task's original
        # fault domains (local recovery only, no global re-optimisation).
        if allowed_domains is not None and node.fault_domain not in allowed_domains:
            continue
        if used_cpu.get(k, 0.0) + task.resource > node.res_cpu + 1e-9:
            continue
        if used_mem.get(k, 0.0) + task.mem > node.res_mem + 1e-9:
            continue
        c = _rec_cost(instance, solution, i, k, f_omega, node_omega, factory, cfg)
        if c < best_cost:
            best_cost, best = c, k
    return best


# ---------------------------------------------------------------------------
# Single-fault simulation
# ---------------------------------------------------------------------------
def simulate_fault(instance: Instance, solution: Solution, base: ScheduleResult,
                   fault: Fault, factory: LinkFactory, cfg: Config,
                   ablation: dict | None = None, *, order=None) -> float:
    """Return post-fault makespan C_max^omega (or +inf if unrecoverable)."""
    model = cfg.get("recovery.model", "first_start")
    if model == "f4":
        from .recovery_f4 import simulate_fault_f4
        if not (ablation or {}).get("dynamic_resched", True):
            raise ValueError("F4 requires dynamic rescheduling")
        return simulate_fault_f4(instance, solution, base, fault, factory, cfg)[0]
    if model in CRITICAL_TIME_MODELS:
        from .recovery_ct import simulate_fault as critical_fault
        return critical_fault(instance, solution, base, fault, factory, cfg, ablation)
    if model != "first_start":
        raise ValueError(f"Unknown recovery model {model!r}")
    ablation = ablation or {}
    dynamic_resched = ablation.get("dynamic_resched", True)
    wf = instance.workflow
    rcv = cfg["recovery"]
    det, replan = rcv["delta_detect"], rcv["delta_replan"]
    sw, sync = rcv["delta_switch"], rcv["delta_sync"]
    link_rec = rcv["delta_link_rec"]

    t_omega = _fault_time(fault, base, instance, factory)
    # Set of physical nodes taken down by this fault. Single-point: node->{k},
    # task/link->{} (no node destroyed here). Domain fault: the whole domain.
    if fault.kind == "node":
        failed_nodes = {fault.k}
    elif fault.kind == "domain":
        failed_nodes = {k for k, nd in instance.continuum.nodes.items()
                        if nd.fault_domain == fault.domain}
    else:
        failed_nodes = set()

    if order is None:
        order = schedule_order(wf, cfg)
    f_omega: dict[int, float] = {}
    node_omega: dict[int, int] = {}
    node_free: dict[int, float] = {k: 0.0 for k in instance.continuum.nodes}
    # resource usage for recovery placement (start from solution footprint)
    used_cpu: dict[int, float] = {k: 0.0 for k in instance.continuum.nodes}
    used_mem: dict[int, float] = {k: 0.0 for k in instance.continuum.nodes}
    for ti, repl in solution.placement.items():
        for k in repl:
            used_cpu[k] += wf.tasks[ti].resource
            used_mem[k] += wf.tasks[ti].mem

    def input_ready(i: int, k: int, retransmit_edge: tuple[int, int] | None) -> float:
        ready = 0.0
        for p in wf.predecessors(i):
            d = wf.data.get((p, i), 0.0)
            kp = node_omega[p]
            arrive = f_omega[p] + factory.comm_delay(kp, k, d)
            if retransmit_edge == (p, i):
                arrive = max(f_omega[p], t_omega) + link_rec + factory.comm_delay(kp, k, d)
            ready = max(ready, arrive)
        return ready

    for i in order:
        replicas = solution.replicas(i)
        active = solution.is_active(i)
        # edge into i that suffered a link fault (consumer == i)
        link_edge = (fault.i, fault.j) if (fault.kind == "link" and fault.j == i) else None
        directly_hit = False

        # compute candidate finish for each replica, dropping failed ones
        survivor_finishes: dict[int, float] = {}
        for k in replicas:
            # task-instance fault: this exact instance fails
            if fault.kind == "task" and fault.i == i and fault.k == k:
                directly_hit = True
                continue
            start_k = node_free[k]
            start_k = max(start_k, input_ready(i, k, link_edge))
            finish_k = start_k + exec_time(instance, i, k)
            # node/domain fault: replica on a failed node survives only if it
            # would have finished by t_omega; else it is destroyed.
            if k in failed_nodes:
                if finish_k > t_omega + 1e-9:
                    directly_hit = True
                    continue  # destroyed
            survivor_finishes[k] = finish_k

        if link_edge is not None:
            directly_hit = True  # input transfer disrupted -> recovery accounted via retransmit

        if survivor_finishes:
            # apply active-switch floor if this task was directly hit
            if directly_hit and active:
                floor = t_omega + det + sw + sync
                for k in list(survivor_finishes):
                    survivor_finishes[k] = max(survivor_finishes[k], floor)
            eff_k = min(survivor_finishes, key=lambda k: survivor_finishes[k])
            for k, fin in survivor_finishes.items():
                node_free[k] = max(node_free[k], fin)
            f_omega[i] = survivor_finishes[eff_k]
            node_omega[i] = eff_k
        else:
            # dynamic reschedule + recompute on a fresh node
            forbidden_nodes = set(failed_nodes)
            forbidden_domains: set[str] = set()
            if active:
                for k in replicas:
                    forbidden_domains.add(instance.continuum.nodes[k].fault_domain)
            allowed_domains = None
            if not dynamic_resched:
                allowed_domains = {instance.continuum.nodes[k].fault_domain
                                   for k in replicas}
            kp = _choose_recovery_node(instance, solution, i, forbidden_nodes,
                                       forbidden_domains, used_cpu, used_mem,
                                       f_omega, node_omega, factory, cfg,
                                       allowed_domains=allowed_domains)
            if kp is None:
                return INF
            node = instance.continuum.nodes[kp]
            ready = input_ready(i, kp, link_edge)
            # Recovery shares the same per-node serial timeline as healthy
            # replicas and previously recovered tasks. Ignoring node_free lets
            # multiple recomputations overlap on the same physical node.
            start = max(ready, node_free[kp], t_omega + det + replan)
            finish = start + node.queue_wait + exec_time(instance, i, kp)
            used_cpu[kp] += wf.tasks[i].resource
            used_mem[kp] += wf.tasks[i].mem
            node_free[kp] = max(node_free[kp], finish)
            f_omega[i] = finish
            node_omega[i] = kp

    return max(f_omega.values()) if f_omega else 0.0


# ---------------------------------------------------------------------------
# Full verification over Omega(S)
# ---------------------------------------------------------------------------
def effective_budget(instance: Instance, c_base: float) -> float:
    """Every F4 revision has a separate W independent of deadline slack."""
    if "f4" in instance.meta:
        return instance.recovery_window
    return min(instance.recovery_window, instance.deadline - c_base)


def estimate_rmax(instance: Instance, solution: Solution, sched: ScheduleResult,
                  factory: LinkFactory, cfg: Config) -> float:
    """Cheap upper-bound-style estimate of R_max for search guidance (Spec 5.2.5).

    Per-task local recovery risk vs. its schedule slack; the maximum across
    tasks approximates the worst-case recovery delay without enumerating
    Omega(S). Used only to steer ALNS; the final incumbent is always confirmed
    by the exact :func:`verify`.
    """
    if cfg.get("recovery.model") == "f4":
        # The historical workflow-delay proxy does not implement either F4 clock.
        return verify(instance, solution, factory, cfg, sched).r_max
    wf = instance.workflow
    rcv = cfg["recovery"]
    det, replan = rcv["delta_detect"], rcv["delta_replan"]
    sw, sync = rcv["delta_switch"], rcv["delta_sync"]
    est = 0.0
    for i, repl in solution.placement.items():
        slack = sched.sched_slack.get(i, 0.0)
        comm_in = 0.0
        for p in wf.predecessors(i):
            d = wf.data.get((p, i), 0.0)
            kp = sched.eff_node.get(p)
            ki = sched.eff_node.get(i)
            if kp is not None and ki is not None:
                comm_in += factory.comm_delay(kp, ki, d)
        active = solution.is_active(i) and len(repl) >= 2
        if active:
            fins = sorted(sched.finish[(i, k)] for k in repl)
            f_i = fins[0]
            backup_gap = fins[1] - f_i if len(fins) > 1 else 0.0
            local = (det + sw + sync) + backup_gap
        else:
            k = repl[0]
            node = instance.continuum.nodes[k]
            p_ik = exec_time(instance, i, k)
            local = det + replan + node.queue_wait + comm_in + p_ik
        est = max(est, max(0.0, local - slack))
    return est


def _accelerated(instance, solution, factory, cfg, base, ablation, faults, pool, r_eff):
    from .verify_v11 import LinkReplay, priority, scenario_key

    order = schedule_order(instance.workflow, cfg)
    # A missing task can invoke dynamic rescheduling even on a link fault.
    complete = all(solution.replicas(i) and
                   len(set(solution.replicas(i))) == solution.num_replicas(i)
                   for i in order)
    links = None
    ends = [None] * len(faults)
    indices = range(len(faults)) if pool is None else priority(solution, faults, pool)
    for pos in indices:
        fault = faults[pos]
        if fault.kind == "link" and complete:
            if links is None:
                links = LinkReplay(instance, solution, base, factory, cfg, order)
            end = links.propagate(fault.i, fault.j, fault.k, fault.l)
        else:
            end = simulate_fault(instance, solution, base, fault, factory, cfg,
                                 ablation=ablation, order=order)
        if pool is not None:
            delay = INF if end == INF else max(0.0, end - base.cmax)
            if delay > r_eff + 1e-9:
                key = scenario_key(solution, fault)
                pool[key] = None
                pool.move_to_end(key, last=False)
                return None
        ends[pos] = end
    return ends


def verify(instance: Instance, solution: Solution, factory: LinkFactory,
           cfg: Config, base: ScheduleResult | None = None,
           ablation: dict | None = None, *, feasibility_only: bool = False,
           pool: OrderedDict | None = None) -> RecoveryResult | Rejected:
    """Run full recovery verification over the controllable fault set.

    ``ablation`` is consulted only for the *Dynamic Resched* switch so the
    quick search evaluation and the final verification agree; all other
    feasibility logic is identical for every method. Only an explicit v1.1
    feasibility request can return Rejected. A successful one-sided F4.2
    screen supplies D/W peaks only and is marked screened. Call without
    feasibility_only for the full report. The caller owns the pool.
    """
    model = cfg.get("recovery.model", "first_start")
    if model == "f4":
        from .recovery_f4 import verify_f4
        return verify_f4(instance, solution, factory, cfg, ablation, feasibility_only, pool)
    critical = model in CRITICAL_TIME_MODELS
    if model != "first_start" and not critical:
        raise ValueError(f"Unknown recovery model {model!r}")
    accelerated = cfg.get("verifier_impl", "v1") == "v1.1"
    if critical:
        from .recovery_ct import valid_structure, all_ends
        if not (ablation or {}).get("dynamic_resched", True):
            raise ValueError(f"{model.upper()} requires dynamic rescheduling")
        if not valid_structure(instance, solution, cfg):
            if accelerated and feasibility_only:
                return Rejected()
            return RecoveryResult(r_max=INF, c_worst=INF, margin=-INF)
    if accelerated:
        from .verify_v11 import indexed
        instance = indexed(instance)
    if base is None or (base.input_sources is not None) != critical:
        base = compute_schedule(instance, solution, factory, cfg)
    else:
        require_utilization(instance, cfg)

    res = RecoveryResult()
    res.c_base = base.cmax
    res.r_eff = effective_budget(instance, base.cmax)
    if (critical and accelerated and feasibility_only and
            (not base.feasible or base.cmax > instance.deadline + 1e-9
             or not check_resource_feasibility(instance, solution))):
        return Rejected()

    faults = build_fault_set(instance, solution, base)
    res.n_faults = len(faults)
    res.by_kind = {"task": [], "node": [], "link": []}

    worst_cmax = base.cmax
    r_max = 0.0
    sum_r = 0.0
    if critical:
        if accelerated and feasibility_only and pool is None:
            pool = OrderedDict()
        ends = all_ends(instance, solution, base, factory, cfg, faults,
                        pool if accelerated and feasibility_only else None, res.r_eff,
                        reference=not accelerated)
        if ends is None:
            return Rejected()
    elif accelerated:
        if feasibility_only and pool is None:
            pool = OrderedDict()
        ends = _accelerated(instance, solution, factory, cfg, base, ablation, faults,
                            pool if feasibility_only else None, res.r_eff)
        if ends is None:
            return Rejected()
    # Preserve floating-point addition order even when E1 visited nodes first.
    for pos, fault in enumerate(faults):
        c_omega = ends[pos] if accelerated or critical else simulate_fault(
            instance, solution, base, fault, factory, cfg, ablation=ablation)
        r_omega = INF if c_omega == INF else max(0.0, c_omega - base.cmax)
        res.per_fault[fault.label()] = r_omega
        res.per_fault_cmax[fault.label()] = c_omega
        res.by_kind[fault.kind].append(r_omega)
        if c_omega > worst_cmax:
            worst_cmax = c_omega
        r_max = max(r_max, r_omega)
        sum_r += 0.0 if r_omega == INF else r_omega

    res.c_worst = worst_cmax
    res.r_max = r_max
    res.avg_recovery = (sum_r / len(faults)) if faults else 0.0
    res.margin = res.r_eff - r_max
    # SLA timing alone cannot make an incomplete or over-capacity deployment
    # feasible. Count every deployed replica against remaining CPU and memory,
    # using the same footprint rule as the schedulers' placement checks.
    res.feasible = (
        base.feasible
        and check_resource_feasibility(instance, solution)
        and check_protection_policy(instance, solution, ablation,
                                    int(cfg.get("alns.m_max", 2)))
        and base.cmax <= instance.deadline + 1e-9
        and r_max <= res.r_eff + 1e-9
    )
    # secondary recovery cost proxy: mean extra makespan across faults
    res.recovery_cost = res.avg_recovery
    return res
