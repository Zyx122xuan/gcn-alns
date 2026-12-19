"""Independent frozen RC-ALNS starts on a single process CPU clock."""
from __future__ import annotations

import time
from dataclasses import dataclass

from ..core.model import Solution
from ..experiments.budget_panel import Clock, Cutoff
from ..experiments.budget_rc import ObservedRC
from ..utils.provenance import content_hash
from .base import Scheduler


def round_seed(iid, original, k):
    if k < 1:
        raise ValueError("rounds start at one")
    if k == 1:
        return original
    return int(content_hash(["rc-alns-b-v1", iid, original, k])[-16:], 16)


class _Start(ObservedRC):
    # schedule() installs a fresh local cache before _search and clears its
    # reference in finally. Keep only this dictionary between identical instances.
    def _search(self, instance):
        if self.shared is None:
            self.shared = self._verification_cache
        else:
            self._verification_cache = self.shared
        return super()._search(instance)


@dataclass
class Round:
    k: int
    seed: int
    start: float
    end: float
    hits: int
    misses: int
    final: Solution | None
    events: list

    def at(self, limit):
        return next((e for e in reversed(self.events) if e[0] <= limit), None)


def best_at(rounds, limit):
    # Strict improvement only. On a tie keep the earliest verified solution.
    candidates = ((r.k, e) for r in rounds if (e := r.at(limit)) is not None)
    return min(candidates, key=lambda x: x[1][2], default=(None, None))


class RCALNSBudget(Scheduler):
    name = "RC-ALNS-B"

    def __init__(self, cfg=None, seed=0, ablation=None):
        super().__init__(_Start(cfg, seed, ablation).cfg, seed)

    def schedule(self, instance, *, audit_first=None):
        self.rounds = []
        self.verification_hits = self.verification_misses = 0
        current = _Start(self.cfg, self.seed)
        self.clock = clock = Clock(instance.workflow.num_tasks)
        limit = clock.limits[-1]
        shared = None
        start = 0.
        while start < limit:
            current.clock, current.events, current.shared = clock, [], shared
            try:
                final = current.schedule(instance)
            except Cutoff:
                final = None
            end, _ = clock.read(stop=False)
            k = len(self.rounds) + 1
            record = Round(k, current.seed, start, end, current.verification_hits,
                           current.verification_misses, final, current.events)
            self.rounds.append(record)
            self.verification_hits += record.hits
            self.verification_misses += record.misses
            if k == 1 and audit_first is not None:
                # Independent replay checks, like final verification, are outside
                # the search budget. Do not touch any recorded event timestamps.
                before, wall = time.process_time(), time.perf_counter()
                audit_first(record)
                clock.start += time.process_time() - before
                clock.wall += time.perf_counter() - wall
            if final is None or end >= limit:
                break
            shared = current.shared
            current = _Start(self.cfg, round_seed(instance.iid, self.seed, k + 1))
            start, _ = clock.read(stop=False)
        self.cpu, self.runtime = clock.finish()
        self.best_round, best = best_at(self.rounds, limit)
        self.feasible = best is not None
        if best is not None:
            return best[3].clone()
        # No feasible deployment. A completed infeasible fallback is only
        # diagnostic, never promoted by a verification after the cutoff.
        return self.rounds[0].final
