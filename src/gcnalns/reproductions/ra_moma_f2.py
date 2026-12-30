"""Constraint-aware adaptation of RA-MOMA for critical-time recovery models.

The original Task R baseline remains in ra_moma_faithful. Keep its chromosome,
operators, three search objectives and CPU clock. Use feasible-first dominance
in the archive and environmental selection in addition to the tournament.
The returned incumbent is always evaluated with the full recovery cost.
"""
from __future__ import annotations

import math

from ..algorithms.base import topo_node_order
from ..algorithms.replicas import footprint
from ..core.cost import compute_cost
from ..core.schedule_eval import CRITICAL_TIME_MODELS, check_fault_domain, compute_schedule
from .ra_moma_faithful import RAMOMAFaithful

EPS = 1e-9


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
    """F2 variant. The caller supplies the model and handles any post-search R1."""

    name = "RA-MOMA-F2"

    def __init__(self, cfg, seed=0, *, pop_size=50, intensify_size=5):
        if cfg.get("recovery.model") not in CRITICAL_TIME_MODELS:
            raise ValueError("RAMOMAF2 requires recovery.model=f2, f3 or f4")
        super().__init__(cfg, seed, pop_size=pop_size, intensify_size=intensify_size)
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

    def _objectives(self, sol):
        self.clock.read()
        inst, cfg, fac = self.instance, self.cfg, self.factory
        # _decode already strips duplicate/same-domain backup genes. A malformed
        # phenotype indicates a decoder defect, not a candidate to admit.
        if not check_fault_domain(inst, sol):
            raise ValueError("RA-MOMA decoded a same-domain backup")
        sched = compute_schedule(inst, sol, fac, cfg)
        result = self.verifier._verify_deployment(inst, sol, fac, sched)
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
