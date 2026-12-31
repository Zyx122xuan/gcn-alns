"""Constraint-aware adaptation of RA-MOMA for critical-time recovery models.

The original Task R baseline remains in ra_moma_faithful. Keep its chromosome,
operators, three search objectives and CPU clock. Use feasible-first dominance
in the archive and environmental selection in addition to the tournament.
The returned incumbent is always evaluated with the full recovery cost.
"""
from __future__ import annotations

import math
from typing import NamedTuple

from ..algorithms.alns.solver import _model_scope, deployment_key
from ..algorithms.base import topo_node_order
from ..algorithms.replicas import footprint
from ..config import external_retry
from ..core.cost import compute_cost
from ..core.fault_set import build_fault_set
from ..core.protection import check_protection_policy
from ..core.recovery_ct import valid_structure
from ..core.recovery_f4 import FastReplay, fault_peaks
from ..core.schedule_eval import (CRITICAL_TIME_MODELS, check_fault_domain,
                                  check_resource_feasibility, compute_schedule)
from .ra_moma_faithful import RAMOMAFaithful

EPS = 1e-9


class _Peaks(NamedTuple):
    """Only the exact F4 objective inputs. Recovery adds no nominal charge."""

    r_eff: float
    c_worst: float = math.inf
    r_max: float = math.inf
    feasible: bool = False
    recovery_cost: float = 0.


def _excess(value, bound, scale):
    return (value - bound) / max(EPS, scale) if value > bound + EPS else 0.0


def capacity_violation(instance, sol):
    """Sum of relative per-node CPU and memory overages, including backups."""
    cpu, mem = footprint(instance, sol)
    total = 0.0
    for k in dict.fromkeys(k for hosts in sol.placement.values() for k in hosts):
        node = instance.continuum.nodes[k]
        total += _excess(cpu[k], node.res_cpu, node.res_cpu)
        total += _excess(mem[k], node.res_mem, node.res_mem)
    return total


class RAMOMAF2(RAMOMAFaithful):
    """The caller supplies the model and handles any post-search R1.

    Use fast=False for the original full F4.2/F4.3 diagnostic reports.
    Earlier models always use the original verifier.
    """

    name = "RA-MOMA-F2"

    def __init__(self, cfg, seed=0, *, pop_size=50, intensify_size=5, fast=True):
        if cfg.get("recovery.model") not in CRITICAL_TIME_MODELS:
            raise ValueError("RAMOMAF2 requires recovery.model=f2, f3 or f4")
        super().__init__(cfg, seed, pop_size=pop_size, intensify_size=intensify_size)
        self.fast = fast
        model = cfg.get("recovery.model").upper()
        if model == "F4" and cfg.get("f4.revision"):
            model = "F" + cfg.get("f4.revision")
        self.name = "RA-MOMA-" + model

    @staticmethod
    def _dominates(a, b):
        # Both _nondominated and _fast_nondominated_sort dispatch here. The
        # inherited tournament key is (feasibility tier, violation, cost).
        if a[1] != b[1]:
            return a[1]
        if not a[1]:
            return a[2] < b[2]
        return RAMOMAFaithful._dominates(a, b)

    @staticmethod
    def _crowding(front, evals):
        # A front with infinite violation can include multiple unrecoverable
        # deployments. Skip its undefined risk axis instead of taking inf/inf.
        if any(not math.isfinite(evals[i][0][2]) for i in front):
            evals = [((e[0][0], e[0][1], 0.), *e[1:]) for e in evals]
        return RAMOMAFaithful._crowding(front, evals)

    def _pick_incumbent(self, pop, evals, gen, *args, **kwargs):
        state = super()._pick_incumbent(pop, evals, gen, *args, **kwargs)
        if state[0] is None:
            # No finite violation yet. The GA driver decodes its internal
            # chromosome even on failure. Keep a real chromosome for that use
            # only. The public schedule result still requires a feasible event.
            return tuple(gene.copy() for gene in pop[0]), math.inf, False, gen
        return state

    def _verify_candidate(self, sol, sched):
        """F4.2 and F4.3 share the same one-sided grid and task-delay clock."""
        inst, cfg, verifier = self.instance, self.cfg, self.verifier
        if not self.fast or cfg.get("recovery.model") != "f4" or cfg.get("f4.revision") != "4.2":
            return verifier._verify_deployment(inst, sol, self.factory, sched)

        d, w = inst.deadline, inst.recovery_window
        if not verifier.ablation.get("dynamic_resched", True):
            raise ValueError("F4 requires dynamic rescheduling")
        if not (math.isfinite(d) and d > 0 and math.isfinite(w) and w >= 0):
            raise ValueError("Invalid F4 deadline or recovery window")
        external_retry(cfg)  # Validate the policy even on a rejected phenotype.
        if not inst.workflow.tasks or not valid_structure(inst, sol, cfg):
            return _Peaks(w)

        # Retain the per-run verifier cache, its model scope, replica order and
        # hit/miss accounting. A peaks-only entry cannot serve a full report.
        cache = verifier._verification_cache
        if cache is not None:
            key = ("ra-f4-peaks", inst.iid, d, w, tuple(sorted(cfg["recovery"].items())),
                   _model_scope(inst, cfg, verifier.ablation), deployment_key(sol), tuple(sol.placement))
            if key in cache:
                verifier.verification_hits += 1
                return cache[key][1]
        verifier.verification_misses += 1
        if (not check_protection_policy(inst, sol, verifier.ablation, cfg.get("alns.m_max", 2))
                or not check_resource_feasibility(inst, sol)):
            result = _Peaks(w)
        else:
            # Even a nominal miss or an early violating fault needs exact peaks
            # for tournament order, constraint violation and Pareto selection.
            replay = FastReplay(inst, sol, sched, cfg)
            end, delay = sched.cmax, 0.
            for fault in build_fault_set(inst, sol, sched):
                completion, interruption = fault_peaks(replay, fault)
                end, delay = max(end, completion), max(delay, interruption)
            result = _Peaks(w, end, delay, sched.feasible and end <= d + EPS and delay <= w + EPS)
        if cache is not None:
            cache[key] = (tuple(sol.placement), result)
        return result

    def _objectives(self, sol):
        self.clock.read()
        inst, cfg, fac = self.instance, self.cfg, self.factory
        # _decode already strips duplicate/same-domain backup genes. A malformed
        # phenotype indicates a decoder defect, not a candidate to admit.
        if not check_fault_domain(inst, sol):
            raise ValueError("RA-MOMA decoded a same-domain backup")
        sched = compute_schedule(inst, sol, fac, cfg)
        result = self._verify_candidate(sol, sched)
        self.evaluations += 1
        price = compute_cost(inst, sol, sched, fac, cfg).total
        f4 = cfg.get("recovery.model") == "f4"
        violation = capacity_violation(inst, sol)
        if f4 and violation:
            # F4 stops before fault simulation for resource-infeasible genes.
            # Preserve capacity gradients instead of treating every such gene
            # as having the same infinite temporal violation.
            violation += _excess(sched.cmax, inst.deadline, inst.deadline)
        else:
            end = result.c_worst if f4 else sched.cmax
            violation += _excess(end, inst.deadline, inst.deadline)
            violation += _excess(result.r_max, result.r_eff, inst.recovery_window)
        feasible = bool(result.feasible) and violation == 0
        if not feasible and not violation:
            # Fail closed for any additional hard constraint of the verifier.
            violation = math.inf
        if feasible:
            cost = compute_cost(inst, sol, sched, fac, cfg,
                                recovery_cost=result.recovery_cost).total
            if not self.events or cost < self.events[-1][2]:
                archived = sol.clone()
                archived.order = topo_node_order(inst, archived, cfg)
                cpu, wall = self.clock.read(stop=False)
                if cpu <= self.clock.limits[-1]:
                    self.events.append((cpu, wall, cost, archived, self.evaluations))
        return (sched.cmax, price, result.r_max), feasible, violation, price
