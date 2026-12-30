"""RC-ALNS V3.3. Alternate unchanged V3.2 searches with feasible-incumbent recovery."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from itertools import count

from ..config import Config
from ..core.dag import schedule_order
from ..core.model import Instance, Solution
from ..core.schedule_eval import check_fault_domain, check_resource_feasibility
from ..core.verify_v11 import indexed
from ..data.links import get_factory
from .alns.pruning import prune_replicas
from .alns.solver import deployment_key
from .rc_alns_b_v12 import round_seed
from .rc_alns_v2 import _record_failed_pool_key
from .rc_alns_v32 import RCALNSV32, V32Options, V32Round, _Info32
from .v33_refresh import refresh_pool


@dataclass(frozen=True)
class V33Options(V32Options):
    enabled: bool = True
    refresh: bool = False
    early_r1: bool = True
    reset_after: int = 50
    refresh_after: int = 25
    penalty_factor: float = 1.05
    penalty_max: float = 1e4

    def __post_init__(self):
        super().__post_init__()
        if not all(type(n) is int and n > 0 for n in (self.reset_after, self.refresh_after)):
            raise ValueError("V3.3 intervals must be positive integers")
        if self.enabled and self.refresh and self.refresh_after >= self.reset_after:
            raise ValueError("Refresh must precede the return to the incumbent")
        if not all(math.isfinite(x) and x >= 1 for x in (self.penalty_factor, self.penalty_max)):
            raise ValueError("V3.3 penalty multipliers must be finite and at least one")


@dataclass
class _Info33(_Info32):
    regression: bool = False
    infeasible_steps: int = 0
    resets: int = 0
    max_multiplier: float = 1.
    refresh_calls: int = 0
    refresh_completed: int = 0
    refresh_events: int = 0
    refresh_cpu_s: float = 0.
    refresh_increased: int = 0
    refresh_before_s: float = 0.
    refresh_after_s: float = 0.
    early_r1_calls: int = 0
    early_r1_deleted: int = 0
    early_r1_cpu_s: float = 0.
    early_r1_savings: float = 0.


class V33Round(V32Round):
    """Only recovery rounds replace the V3.2 inner loop. They always start feasible."""

    def __init__(self, *args, regression=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.info = _Info33(self.info.start, self.info.warm_from, regression=regression)

    def _proposal(self, inst, fac, cur, cur_e, names, weights):
        # Observe the current state at the start of a proposal, including ordinary rounds.
        self.info.infeasible_steps += int(not cur_e[4])
        return super()._proposal(inst, fac, cur, cur_e, names, weights)

    def _evaluate(self, inst, sol, fac):
        # Same seven slots as V3Round. Keep the base objective unscaled so an
        # old state and a new candidate always use the very same multiplier.
        obj, price, sched, _, budget, ok, viol = self._quick_eval(inst, sol, fac)
        if (not sched.feasible or not check_resource_feasibility(inst, sol)
                or not check_fault_domain(inst, sol)):
            return [math.inf, price, sched, budget, False, math.inf, None]
        return [obj, price, sched, budget, ok, viol, None]

    @staticmethod
    def _value(e, multiplier):
        if not math.isfinite(e[0]):
            return math.inf
        return e[1] + multiplier * (e[0] - e[1])

    def _apply_excess(self, inst, e, excess, key):
        late = max(0., e[2].cmax - inst.deadline)
        old = max(0., e[5] - late)
        if excess > old:
            e[0] += self.w_pen * (excess - old)
            e[5] = late + excess
        e[4], e[6] = False, key

    def _prune_now(self, inst, fac, sol, cost):
        # Only the new record launches R1. Its verified deletion events cannot
        # recursively launch another pass. Preserve eligible events at Cutoff.
        info = self.info
        info.early_r1_calls += 1
        before, stage = len(self.events), self.stage
        start = time.process_time()
        self.stage = "early_r1"
        try:
            return prune_replicas(self, inst, fac, sol, cost, self.r1_stats)
        finally:
            info.early_r1_cpu_s += time.process_time() - start
            info.early_r1_deleted += len(self.events) - before
            if len(self.events) > before:
                info.early_r1_savings += cost - self.events[-1][2]
            self.stage = stage

    def _check(self, inst, fac, sol, e):
        # The journal is written only by the original clock-aware _full_eval.
        # A negative pool screen can reject a candidate but never certify it.
        if not math.isfinite(e[5]):
            return sol, e
        for _ in range(2):
            excess, key = self.pooled(inst, sol, e[2], e[3], fac)
            if excess > 1e-9:
                self._apply_excess(inst, e, excess, key)
                break
            if not e[4] or e[5] > 1e-9:
                break
            result, price = self._full_eval(inst, sol, fac)
            if not result.feasible:
                self.vio.pop(deployment_key(sol), None)
                _record_failed_pool_key(self, sol, e, result)
                e[4] = False
                continue
            if price < self.verified_cost - 1e-9:
                # The inherited global winner initializes the round. It is not a gain.
                if (self.verified is not None and self.policy.early_r1 and self.r1_enabled
                        and any(sol.mode.values())):
                    pruned, new_price = self._prune_now(inst, fac, sol, price)
                    if new_price < price:
                        sol, price = pruned, new_price
                        e = self._evaluate(inst, sol, fac)
                self.verified, self.verified_cost = sol.clone(), price
                self.verified_e = e.copy()
                if self.first_feasible_iter < 0:
                    self.first_feasible_iter = self.event_step
            break
        return sol, e

    def _refresh(self, inst, cur, e):
        start = time.process_time()
        info = self.info
        info.refresh_calls += 1
        try:
            excess, key, events = refresh_pool(self, inst, cur, e[2])
        finally:
            info.refresh_cpu_s += time.process_time() - start
        info.refresh_completed += 1
        info.refresh_events += events
        old = max(0., e[5] - max(0., e[2].cmax - inst.deadline))
        info.refresh_before_s += old
        info.refresh_after_s += excess
        if excess > old + 1e-9:
            info.refresh_increased += 1
            self._apply_excess(inst, e, excess, key)

    def _search(self, inst):
        if not self.info.regression:
            return super()._search(inst)
        start = time.perf_counter()
        self.event_step = 0
        if self.shared is None:
            self.shared = self._verification_cache
        else:
            self._verification_cache = self.shared
        self.pending = False
        self.iterations, self.hit_times, self.miss_times = [], [], []
        self.vio, self._vio_pool_version = {}, {}
        self.over_backup_excluded, self.first_feasible_iter = 0, -1
        self.verified, self.verified_cost = None, math.inf
        fac = get_factory(inst, self.cfg)
        self.view, self.ordr = indexed(inst), schedule_order(inst.workflow, self.cfg)
        o, rng, policy = self.v3, self.rng, self.policy
        names = (["random", "criticality", "congested"] + ["few"]*o.few + ["violated"]*o.guide,
                 ["insert", "min_cost"] + ["joint"]*o.joint + ["promote"]*o.guide)
        weights = [dict.fromkeys(n, 1.) for n in names]
        scores = [dict.fromkeys(n, 0.) for n in names]
        counts = [dict.fromkeys(n, 0) for n in names]

        cur = self._initial_solution(inst, fac, None, None)
        cur, cur_e = self._check(inst, fac, cur, self._evaluate(inst, cur, fac))
        if self.verified is None:
            raise RuntimeError("V3.3 could not reverify the inherited feasible deployment")
        record_e = cur_e
        multiplier, streak = 1., 0
        temperature, stale, restarts = self.T0, 0, self.restarts
        for step in range(1, self.max_iter + 1):
            now = self._value(cur_e, multiplier)
            record = self._value(record_e, multiplier)
            cand, picks = self._proposal(inst, fac, cur, cur_e, names, weights)
            e = self._evaluate(inst, cand, fac) if cand is not None else None
            limit = now - max(temperature, 1e-9) * math.log(max(rng.random(), 1e-300))
            v = self._value(e, multiplier) if e is not None else math.inf
            if e is not None and (v < limit or (e[4] and e[1] < self.verified_cost - 1e-9)):
                cand, e = self._check(inst, fac, cand, e)
                v = self._value(e, multiplier)
            reward = 0.
            if v < limit:
                reward = self.scores["better" if v < now - 1e-9 else "accepted"]
                cur, cur_e = cand, e
            stale += 1
            if v < record - 1e-9:
                record_e, reward, stale = e, self.scores["best"], 0
            for name, s, n in zip(picks, scores, counts):
                s[name] += reward
                n[name] += 1
            if step % self.seg == 0:
                for j, n in enumerate(names):
                    self._update_weights(weights[j], scores[j], counts[j])
                    scores[j], counts[j] = dict.fromkeys(n, 0.), dict.fromkeys(n, 0)
            temperature *= self.cooling

            # Count residence in an infeasible state, including rejected and
            # empty proposals. A rejected proposal alone never starts a streak.
            if cur_e[4]:
                streak = 0
                multiplier = max(1., multiplier / policy.penalty_factor)
            else:
                streak += 1
                multiplier = min(policy.penalty_max, multiplier * policy.penalty_factor)
                self.info.max_multiplier = max(self.info.max_multiplier, multiplier)
                if (policy.refresh and streak == policy.refresh_after
                        and math.isfinite(cur_e[5])):
                    self._refresh(inst, cur, cur_e)
                    record_e = self.verified_e
                if streak >= policy.reset_after:
                    cur, cur_e = self.verified.clone(), self.verified_e.copy()
                    record_e, streak = cur_e, 0
                    self.info.resets += 1
                    # Keep the penalty and the original stagnation budget.
                    # Do not immediately replace this return with a restart.
                    continue
            if stale >= self.no_improve_stop:
                if not restarts:
                    break
                restarts -= 1
                self.inner_restarts += 1
                cur = self._restart_solution(inst, fac, self.verified, None, None)
                cur, cur_e = self._check(inst, fac, cur, self._evaluate(inst, cur, fac))
                temperature, stale, streak = self.T0, 0, 0
        if self.pending:
            self.iterations.append(time.process_time() - self.clock.start)
        self.runtime = time.perf_counter() - start
        self.verified.meta["found_feasible"] = True
        return self.verified


class RCALNSV33(RCALNSV32):
    """Keep independent attempts at physical rounds 2 and 4, then adapt."""

    name = "RC-ALNS-v3.3"

    def __init__(self, cfg: Config, seed: int = 0, *, options: V33Options | None = None):
        super().__init__(cfg, seed, options=options or V33Options())

    def _plan(self, instance):
        if not self.policy.enabled:
            yield from super()._plan(instance)
            return
        # Reuse the entire V3.2 seed phase, including preprocessing and its journal.
        mode, seed = next(super()._plan(instance))
        yield mode, seed
        self.switch_cpu, _ = self.clock.read(stop=False)
        incumbent, source = (seed.events[-1], 0) if seed.events else (None, None)
        misses, warm_count = 0, 0
        for j in count(1):
            warm = incumbent is not None and (j % 2 == 1 or misses >= 2)
            regression = warm and warm_count % 2 == 1
            warm_count += int(warm)
            cur = V33Round(
                seed.cfg, round_seed(instance.iid, self.seed, j), profile=seed.profile,
                v3=self.v3, options=self.finder.options, policy=self.policy,
                warm=incumbent[3] if warm else None, warm_from=source if warm else None,
                regression=regression,
            )
            self._info.append(cur.info)
            yield "search", cur
            if cur.info.construction_failed and incumbent is None:
                return
            if not warm and incumbent is not None:
                misses = 0 if cur.events else misses + 1
            if cur.events and (incumbent is None or cur.events[-1][2] < incumbent[2]):
                incumbent, source = cur.events[-1], j

    def schedule(self, instance: Instance) -> Solution:
        result = super().schedule(instance)
        result.meta["v33"] = result.meta.pop("v32")

        def relabel(sol):
            if sol is not None and "v32_source" in sol.meta:
                sol.meta["v33_source"] = sol.meta.pop("v32_source")

        for record in self.rounds:
            relabel(record.final)
            for _, _, _, snapshot, _ in record.events:
                relabel(snapshot)
        relabel(result)
        return result
