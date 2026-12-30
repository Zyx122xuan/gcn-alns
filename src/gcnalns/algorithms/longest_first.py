"""Fixed-primary longest-first protection baseline for F4.2."""
from __future__ import annotations

from collections import OrderedDict
from time import perf_counter

from ..config import Config
from ..core.cost import compute_cost
from ..core.model import Instance, Solution
from ..core.recovery import verify
from ..core.schedule_eval import compute_schedule, exec_time
from ..data.links import get_factory
from .alns.pruning import R1Stats, prune_replicas
from .ba_heft import ba_heft
from .base import Scheduler
from .ra_repair import _promote


class _Trials:
    """Use the same binary verifier and nominal bill for additions and R1."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.pool = OrderedDict()
        self.verification_hits = self.verification_misses = 0

    def check(self, instance, sol, factory):
        self.verification_misses += 1
        sched = compute_schedule(instance, sol, factory, self.cfg)
        result = verify(instance, sol, factory, self.cfg, sched,
                        feasibility_only=True, pool=self.pool)
        # F4.2 costs only the nominal placement. A binary certificate suffices.
        price = (compute_cost(instance, sol, sched, factory, self.cfg).total
                 if result.feasible else None)
        return sched, result, price

    def _full_eval(self, instance, sol, factory):
        _, result, price = self.check(instance, sol, factory)
        return result, price


def _protect(instance, cfg, sol, factory, trials, stats, *, checkpoint=None):
    """Protect one fixed primary layout. Both longest-first methods use this rule."""
    order = sorted(sol.placement, key=lambda i: (-exec_time(instance, i, sol.placement[i][0]), i))
    added, skipped = [], []
    base, result, cost = trials.check(instance, sol, factory)
    for i in order:
        if result.feasible:
            break
        if checkpoint is not None:
            checkpoint()  # a skipped promotion has no verifier checkpoint
        # This helper considers only earlier queue positions at each
        # candidate and leaves every primary where BA-HEFT or search put it.
        trial = _promote(instance, sol, i, base, factory, cfg)
        if trial is None:
            skipped.append(i)
            continue
        sol = trial
        added.append((i, sol.placement[i][1]))
        base, result, cost = trials.check(instance, sol, factory)

    if result.feasible and added:
        sol, cost = prune_replicas(trials, instance, factory, sol, cost, stats)
    status = ("exhausted" if not result.feasible else
              "protected" if added else "primary_feasible")
    sol.meta["found_feasible"] = bool(result.feasible)
    sol.meta["longest_first"] = dict(
        status=status, added=added, skipped=skipped, cost=cost,
        checks=trials.verification_misses, r1_attempts=stats.attempts,
        r1_deleted=stats.deleted,
    )
    return sol


class LongestFirst(Scheduler):
    """Add one backup per task in descending primary execution time, then R1."""

    name = "Longest-First+R1"

    def schedule(self, instance: Instance) -> Solution:
        cfg = self.cfg
        if cfg.get("f4.revision") != "4.2" or cfg.get("alns.m_max") != 2:
            raise ValueError("Longest-First+R1 requires F4.2 with m_max=2")
        start = perf_counter()
        factory = get_factory(instance, cfg)
        trials = _Trials(cfg)
        self.r1_stats = R1Stats()
        sol = ba_heft(instance, cfg, backup=False)
        sol = _protect(instance, cfg, sol, factory, trials, self.r1_stats)
        self.runtime = perf_counter() - start
        return sol


def longest_first(instance: Instance, cfg: Config) -> Solution:
    """Return the verified solution or the last failed attempt with its status."""
    return LongestFirst(cfg).schedule(instance)
