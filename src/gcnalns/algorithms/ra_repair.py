"""Deterministic exact recovery repair for baseline deployments."""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

from ..config import Config
from ..core.cost import compute_cost
from ..core.dag import schedule_order
from ..core.fault_set import build_fault_set
from ..core.model import Instance, Solution
from ..core.recovery import verify
from ..core.schedule_eval import (
    check_fault_domain, check_resource_feasibility, compute_schedule, exec_time,
)
from ..data.links import get_factory
from .base import Scheduler, topo_node_order
from .placement import candidate_f4
from .replicas import add_active_replicas

CONSTRUCTIVE = ("HEFT", "PEFT", "Reactive-Only", "Critical-Path Backup",
                "Criticality-Based Hybrid", "Reliability-Aware", "RECR-D", "HFWPF")
EVOLUTIONARY = ("Standard-GA", "RA-MOMA")


@dataclass
class RepairResult:
    solution: Solution
    feasible: bool
    accepted: int
    verify_calls: int
    cpu_seconds: float
    wall_seconds: float
    reason: str
    cost: float
    r_max: float
    c_base: float
    changes: list


def _evaluate(inst, sol, factory, cfg, *, trial_pool=None):
    base = compute_schedule(inst, sol, factory, cfg)
    if trial_pool is None:
        result = verify(inst, sol, factory, cfg, base)
    else:
        result = verify(inst, sol, factory, cfg, base, feasibility_only=True, pool=trial_pool)
        if getattr(result, "feasibility_only", False):
            return base, result, None
    price = compute_cost(inst, sol, base, factory, cfg, recovery_cost=result.recovery_cost)
    return base, result, price.total


def _candidates(inst, sol, base, result):
    # The verifier uses Fault.label() as the scenario ID. A disrupted edge
    # directly hits its consumer, not the producer or all downstream tasks.
    faults = build_fault_set(inst, sol, base)
    if not faults:
        return []
    if "f4" in inst.meta:
        if not result.per_fault:
            return []
        def violation(f):
            label = f.label()
            return max(result.per_fault[label] - inst.recovery_window,
                       result.per_fault_cmax[label] - inst.deadline)
        worst = min(faults, key=lambda f: (-violation(f), f.label()))
    else:
        worst = min(faults, key=lambda f: (-result.per_fault[f.label()], f.label()))
    if worst.kind == "node":
        hit = [i for i, nodes in sol.placement.items() if worst.k in nodes]
    elif worst.kind in ("task", "upload"):
        hit = [worst.i]
    elif worst.kind in ("link", "external"):
        hit = [worst.j]
    else:
        raise ValueError(worst.kind)
    return sorted((i for i in hit if not sol.is_active(i)),
                  key=lambda i: (-inst.workflow.tasks[i].criticality, i))


def _promote(inst, sol, task, base, factory, cfg):
    # Only tasks preceding this insertion in the canonical queue block it.
    free = dict.fromkeys(inst.continuum.nodes, 0.)
    wf = inst.workflow
    for i in schedule_order(wf, cfg):
        if i == task:
            break
        for k in sol.replicas(i):
            free[k] = base.finish[i, k]
    pred = wf.predecessors(task)
    if cfg.get("recovery.model") == "f4":
        commits = {p: {q: base.finish[p, q] for q in sol.replicas(p)} for p in pred}

    def finish(i, k):
        if cfg.get("recovery.model") == "f4":
            return candidate_f4(inst, cfg, i, k, commits).finish(free[k])
        ready = free[k]
        for p in pred:
            size = wf.data.get((p, i), 0.)
            ready = max(ready, min(base.finish[p, q] + factory.comm_delay(q, k, size)
                                   for q in sol.replicas(p)))
        return ready + exec_time(inst, i, k)

    trial = sol.clone()
    add_active_replicas(inst, trial, {task}, cfg["alns"]["m_max"], cfg, finish_time=finish)
    if (not trial.is_active(task) or not check_fault_domain(inst, trial)
            or not check_resource_feasibility(inst, trial)):
        return None
    trial.order = topo_node_order(inst, trial, cfg)
    return trial


def ra_repair(instance: Instance, solution: Solution, cfg: Config,
              budget: float | None = None) -> RepairResult:
    """Time is process CPU seconds. A verification crossing the cutoff cannot win."""
    if budget is not None and budget < 0:
        raise ValueError("Negative repair budget")
    start, wall = time.process_time(), time.perf_counter()
    limit = start + budget if budget is not None else float("inf")
    factory = get_factory(instance, cfg)
    current = solution.clone()
    base, res, cost = _evaluate(instance, current, factory, cfg)
    calls, changes = 1, []

    def done(reason):
        return RepairResult(current, bool(res.feasible), len(changes), calls,
                            time.process_time()-start, time.perf_counter()-wall,
                            reason, cost, res.r_max, base.cmax, changes)

    if base.cmax > instance.deadline:
        return done("deadline")
    if res.feasible:
        return done("already_feasible")
    while True:
        if time.process_time() >= limit:
            return done("budget")
        before = len(changes)
        for task in _candidates(instance, current, base, res):
            if time.process_time() >= limit:
                return done("budget")
            trial = _promote(instance, current, task, base, factory, cfg)
            if time.process_time() >= limit:
                return done("budget")
            if trial is None:
                continue
            sched, result, price = _evaluate(instance, trial, factory, cfg)
            calls += 1
            if time.process_time() > limit:
                return done("budget")
            improved = (result.margin > res.margin if cfg.get("recovery.model") == "f4"
                        else result.r_max < res.r_max)
            if improved and sched.cmax <= instance.deadline:
                changes.append((task, res.r_max, result.r_max, sched.cmax))
                trial.meta["found_feasible"] = bool(result.feasible)
                current, base, res, cost = trial, sched, result, price
                if res.feasible:
                    return done("feasible")
        if len(changes) == before:
            return done("budget" if time.process_time() >= limit else "no_candidate")


class _ExactTrials:
    """Interface for the optional appendix R1 pass, with no search or memoization."""
    verification_hits = 0
    verification_misses = 0

    def __init__(self, cfg):
        self.cfg = cfg
        early = cfg.get("verifier_impl") == "v1.1" and cfg.get("verifier_e1")
        self.pool = OrderedDict() if early else None

    def _full_eval(self, instance, trial, factory):
        self.verification_misses += 1
        _, result, cost = _evaluate(instance, trial, factory, self.cfg, trial_pool=self.pool)
        return result, cost


def after_r1(inst, repair, cfg):
    from .alns.pruning import R1Stats, prune_replicas

    stats = R1Stats()
    if not repair.feasible:
        return repair.solution, repair.cost, stats
    out, cost = prune_replicas(_ExactTrials(cfg), inst, get_factory(inst, cfg),
                              repair.solution, repair.cost, stats)
    return out, cost, stats


def repair_scheduler(label):
    from .registry import get_scheduler

    base, _, suffix = label.partition("+RA")
    if base not in CONSTRUCTIVE + EVOLUTIONARY or suffix not in ("", "+R1"):
        raise KeyError(label)
    original = get_scheduler(base)

    class Repaired(Scheduler):
        name = label

        def schedule(self, instance):
            start = time.perf_counter()
            original_sol = original(self.cfg, seed=self.seed).schedule(instance)
            self.repair = ra_repair(instance, original_sol, self.cfg)
            sol = self.repair.solution
            if suffix:
                sol, _, self.r1_stats = after_r1(instance, self.repair, self.cfg)
            self.runtime = time.perf_counter() - start
            return sol

    return Repaired
