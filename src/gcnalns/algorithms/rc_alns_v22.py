"""RC-ALNS v2.2 candidates: v2.1 preceded by one pruned backup-aware HEFT deployment.

Round "ba_heft": build backup-aware HEFT, verify it on every scenario, then delete redundant
backups with the existing R1 pass. Every improvement is a verified event on the common clock.
floor:  afterwards v2.1 runs from its own first round with its rules unchanged. The verification
        cache and the pool of violated scenarios carry over, as they do between v2.1 rounds.
        The pruned deployment is only a fallback: the cheapest verified one is returned.
seeded: if the pruned deployment is feasible, one V2-lite round starts from it and replaces the
        find phase. The v1.2 rounds follow. Otherwise identical to floor.
"""
from __future__ import annotations

from ..experiments.budget_panel import Clock, Cutoff
from . import rc_alns_b_v12 as v12
from .ba_heft import ba_heft
from .rc_alns_v2 import Start
from .rc_alns_v21 import FIND, RCALNSV21

SEED = "ba_heft"


class _BaHeftRound(v12._Start):
    """ALNS.schedule() calls _search and then the R1 pass, both on the observed clock."""

    def _search(self, instance):
        from ..data.links import get_factory
        self.event_step = 0
        self.shared = self._verification_cache
        self.pending = False
        self.iterations, self.hit_times, self.miss_times = [], [], []
        sol = ba_heft(instance, self.cfg)
        result, _ = self._full_eval(instance, sol, get_factory(instance, self.cfg))
        sol.meta["found_feasible"] = bool(result.feasible)
        self.runtime = 0.0
        return sol


class _SeededStart(Start):
    warm = None

    def _initial_solution(self, *args):
        return self.warm.clone()


class RCALNSV22(RCALNSV21):
    name = "RC-ALNS-v2.2"

    def __init__(self, v2_cfg, v12_cfg, seed=0, *, variant="floor", seed_only=False):
        super().__init__(v2_cfg, v12_cfg, seed)
        if variant not in ("floor", "seeded"):
            raise ValueError(variant)
        self.variant, self.seed_only = variant, seed_only

    def _plan(self, instance):
        """Yield (mode, start). The caller reports each round's outcome before the next one."""
        cur = _BaHeftRound(self.improver._round_config("hybrid"), self.seed, empty_fix=True)
        yield SEED, cur
        if self.seed_only:
            return
        if self.variant == "seeded" and cur.events:
            _, r = super()._round(instance, FIND, 1)
            warm = _SeededStart(r.cfg, r.seed, r.ablation, empty_fix=True, options=r.v2_options)
            warm.warm = cur.events[-1][3]
            yield "seeded", warm
        else:
            j = 1
            while True:
                mode, r = super()._round(instance, FIND, j)
                yield mode, r
                j += 1
                if r.events:
                    break
        self.switch_cpu, _ = self.clock.read(stop=False)
        j = 1
        while True:
            yield super()._round(instance, "improve", j)
            j += 1

    def schedule(self, instance):
        self.rounds, self.iterations = [], []
        self.pool_simulations, self.pool_cpu_seconds = 0, 0.0
        self.switch_cpu = None
        clock = self.clock = Clock(instance.workflow.num_tasks)
        limit, shared = clock.limits[-1], None
        for mode, cur in self._plan(instance):
            start, _ = clock.read(stop=False)
            if start >= limit:
                break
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
        self.cpu, self.runtime = clock.finish()
        self.best_round, best = v12.best_at(self.rounds, limit)
        self.feasible = best is not None
        return best[3].clone() if best is not None else self.rounds[0].final
