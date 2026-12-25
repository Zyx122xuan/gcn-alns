"""RC-ALNS v2.1: find a feasible deployment first, then lower its cost.

Phase "find":    V2-lite rounds (pooled violation feedback, violated/promote operators,
                 without the five old recovery operators) until one completed round has
                 produced a fully verified deployment.
Phase "improve": the frozen v1.2 rounds, restarted from their own first round.

Both phases run on one CPU clock and share the exact verification cache and the pool of
violated scenarios. The cheapest verified deployment of all rounds is returned. Neither
phase changes a decision inside a round: find round j equals V2-lite round j and improve
round j equals v1.2 round j whenever the clock does not interrupt them.
"""
from __future__ import annotations

from ..config import Config
from ..experiments.budget_panel import Clock, Cutoff
from . import rc_alns_b_v12 as v12
from .base import Scheduler
from .rc_alns_v2 import RCALNSV2, Start

FIND = "find"


class RCALNSV21(Scheduler):
    name = "RC-ALNS-v2.1"

    def __init__(self, v2_cfg: Config, v12_cfg: Config, seed: int = 0):
        super().__init__(v12_cfg, seed)
        self.finder = RCALNSV2(v2_cfg, seed)
        o = self.finder.options
        if not (o.pool and o.guide and o.lite and o.objective_feedback and o.k == 5):
            raise ValueError("v2.1 requires the V2-lite switches in the find phase", o)
        same = lambda c: {k: v for k, v in c.data.items() if k not in ("v2", "v12")}
        if same(v2_cfg) != same(v12_cfg):
            raise ValueError("the two phases must share every setting outside v2/v12")
        self.improver = v12.RCALNSBv12(v12_cfg, seed)
        if self.improver.runtime_config["round_mode"] != "alternating":
            raise ValueError("the improve phase is the frozen alternating v1.2")

    def _round(self, instance, phase, j):
        seed = v12.round_seed(instance.iid, self.seed, j)
        if phase == FIND:
            f = self.finder
            return FIND, Start(f._round_config("hybrid"), seed, f.ablation, empty_fix=True,
                               options=f.options)
        mode = self.improver._round_mode(j)
        return mode, v12._Start(self.improver._round_config(mode), seed,
                                empty_fix=self.improver.empty_fix)

    def schedule(self, instance, *, max_find=None, max_improve=None):
        """max_find / max_improve only serve the fixed-round regression."""
        self.rounds, self.iterations = [], []
        self.pool_simulations, self.pool_cpu_seconds = 0, 0.0
        self.switch_cpu = None
        clock = self.clock = Clock(instance.workflow.num_tasks)
        limit = clock.limits[-1]
        shared, start, phase, j = None, 0.0, FIND, 1
        while start < limit:
            if phase == FIND and max_find is not None and j > max_find:
                break
            if phase != FIND and max_improve is not None and j > max_improve:
                break
            mode, cur = self._round(instance, phase, j)
            cur.clock, cur.events, cur.shared = clock, [], shared
            cur.iterations, cur.hit_times, cur.miss_times = [], [], []
            try:
                final = cur.schedule(instance)
            except Cutoff:
                final = None
            end, _ = clock.read(stop=False)
            self.rounds.append(v12.Round(
                len(self.rounds)+1, cur.seed, mode, start, end, cur.verification_hits,
                cur.verification_misses, final, cur.events, len(cur.iterations),
                cur.events[-1][2] if cur.events else None, cur.over_backup_excluded,
                cur.r1_stats.attempts, cur.r1_stats.deleted))
            self.iterations.extend(cur.iterations)
            self.pool_simulations += getattr(cur, "pool_simulations", 0)
            self.pool_cpu_seconds += getattr(cur, "pool_cpu_seconds", 0.0)
            if final is None or end >= limit:
                break
            shared = cur.shared
            j += 1
            if phase == FIND and cur.events:
                phase, j, self.switch_cpu = "improve", 1, end
            start, _ = clock.read(stop=False)
        self.cpu, self.runtime = clock.finish()
        self.best_round, best = v12.best_at(self.rounds, limit)
        self.feasible = best is not None
        result = best[3].clone() if best is not None else self.rounds[0].final
        if result is not None:
            chosen = next((r for r in self.rounds if r.k == self.best_round), None)
            result.meta["v2_return_round"] = chosen.k if chosen else None
            result.meta["v2_return_mode"] = chosen.mode if chosen else None
            result.meta["v21_switch_cpu"] = self.switch_cpu
        return result
