"""Deterministic R1 post-processing of an exact feasible incumbent."""
from dataclasses import dataclass
from time import perf_counter

from ..base import topo_node_order
from ...core.schedule_eval import exec_time


@dataclass
class R1Stats:
    scans: int = 0
    attempts: int = 0
    deleted: int = 0
    infeasible: int = 0
    nondecreasing: int = 0
    hits: int = 0
    misses: int = 0
    seconds: float = 0.0


def prune_replicas(solver, instance, factory, solution, cost, stats):
    """Keep the first placement. Reconsider rejected deletions after each pass."""
    nodes = instance.continuum.nodes
    hits, misses = solver.verification_hits, solver.verification_misses
    start = perf_counter()
    while True:
        candidates = sorted(
            (-nodes[k].cost_coef * exec_time(instance, i, k), i, pos, k)
            for i, replicas in solution.placement.items()
            for pos, k in enumerate(replicas) if pos
        )
        stats.scans += 1
        changed = False
        for _, i, _, k in candidates:
            trial = solution.clone()
            replicas = trial.placement[i]
            # Positions shift after a deletion. Look up the node again.
            replicas.pop(replicas.index(k, 1))
            trial.mode[i] = len(replicas) > 1
            trial.order = topo_node_order(instance, trial, solver.cfg)
            result, price = solver._full_eval(instance, trial, factory)
            stats.attempts += 1
            if not result.feasible:
                stats.infeasible += 1
            elif price < cost:
                solution, cost = trial, price
                stats.deleted += 1
                changed = True
            else:
                stats.nondecreasing += 1
        if not changed:
            break
    stats.hits = solver.verification_hits - hits
    stats.misses = solver.verification_misses - misses
    stats.seconds = perf_counter() - start
    return solution, cost
