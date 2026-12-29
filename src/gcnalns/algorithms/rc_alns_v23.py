"""V2.2-floor with a separate, CPU-budgeted check of screened deployments.

The regular search never sees review events, their cache or their failures.
Only the reported incumbent may change. All yields use the original phase seeds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import inf
import time

from ..core.cost import compute_cost
from ..core.recovery import verify
from ..core.schedule_eval import check_fault_domain, check_resource_feasibility, compute_schedule
from ..data.links import get_factory
from ..experiments.budget_panel import Cutoff
from . import rc_alns_b_v12 as v12
from .alns.solver import deployment_key
from .rc_alns_v2 import Start
from .rc_alns_v21 import FIND
from .rc_alns_v22 import RCALNSV22, SEED, _BaHeftRound

EPS = 1e-9


@dataclass
class ReviewState:
    best: float = inf
    checked: set = field(default_factory=set)
    winners: list = field(default_factory=list)
    screened: int = 0
    eligible: int = 0
    attempted: int = 0
    completed: int = 0
    feasible: int = 0
    cpu: float = 0.0

    def counters(self, iterations):
        return dict(screened=self.screened, eligible=self.eligible, attempted=self.attempted,
                    completed=self.completed, feasible=self.feasible, improved=len(self.winners),
                    cpu=self.cpu, iterations=iterations)


class _Review:
    """Intercept only the first quick evaluation of each destroy/repair step."""

    def _search(self, instance):
        self._last_proposal = 0
        self._batch = {}
        self._instance = instance
        return super()._search(instance)

    def _incumbent(self):
        return min(self.state.best, self.events[-1][2] if self.events else inf)

    def _known(self, key):
        # The ordinary verifier may cache negative certificates. The V2 screen
        # also records an exact violation before the full verifier is reached.
        ordinary_key, cache_key = key
        if cache_key in self.state.checked or cache_key in self._verification_cache:
            return True
        violation = getattr(self, 'vio', {}).get(ordinary_key)
        return violation is not None and violation[0] > EPS

    def _quick_eval(self, instance, sol, factory):
        values = super()._quick_eval(instance, sol, factory)
        # Both inherited loops increment event_step before the proposal, including
        # the 'violated' operator. Seed evaluation and restarts have no new step.
        if self.event_step != self._last_proposal:
            self._last_proposal = self.event_step
            _, lower, base, estimate, budget, _, _ = values
            if base.cmax <= instance.deadline + EPS and estimate > budget + EPS:
                self.state.screened += 1
                best = self._incumbent()
                if best < inf and lower < best - EPS and base.feasible:
                    self._consider(instance, sol, lower, estimate)
        return values

    def _consider(self, inst, sol, lower, estimate):
        dep = deployment_key(sol)
        cache_key = (dep, tuple(sol.placement)) if self._order_sensitive_resources else dep
        key = dep, cache_key
        if self._known(key):
            return
        if (sol.placement.keys() != inst.workflow.tasks.keys()
                or sol.mode.keys() != inst.workflow.tasks.keys()
                or any(not 1 <= len(ks) <= self.m_max or sol.is_active(t) != (len(ks) > 1)
                       for t, ks in sol.placement.items())
                or not check_fault_domain(inst, sol)
                or not check_resource_feasibility(inst, sol)):
            return
        self.state.eligible += 1
        if key not in self._batch:
            self._batch[key] = lower, estimate, sol.clone()

    def _update_weights(self, weights, score, count):
        super()._update_weights(weights, score, count)
        # The loops update destroy then repair weights. Empty the batch on
        # the first call so at most one review can occur in this segment.
        if not self._batch:
            return
        batch, self._batch = self._batch, {}
        before = self._incumbent()
        candidates = ((key, rec) for key, rec in batch.items()
                      if rec[0] < before - EPS and not self._known(key))
        chosen = min(candidates, key=lambda pair: pair[1][0], default=None)
        if chosen is not None:
            key, (lower, estimate, sol) = chosen
            self._review(key[1], sol, lower, estimate, before)

    def _review(self, cache_key, sol, lower, estimate, before):
        self.clock.read()
        start = time.process_time()
        st, inst = self.state, self._instance
        st.attempted += 1
        st.checked.add(cache_key)
        # A private factory and no ordinary cache/pool writes. The recovery
        # cost is nonnegative, hence the unpenalized quick cost is a bound.
        fac = get_factory(inst, self.cfg)
        base = compute_schedule(inst, sol, fac, self.cfg)
        result = verify(inst, sol, fac, self.cfg, base)
        if result.feasible:
            price = compute_cost(inst, sol, base, fac, self.cfg,
                                 recovery_cost=result.recovery_cost).total
            if price < lower - EPS:
                raise RuntimeError("Invalid review lower bound")
        elapsed, _ = self.clock.read(stop=False)
        st.cpu += time.process_time() - start
        if elapsed <= self.clock.limits[-1]:
            st.completed += 1
            if result.feasible:
                st.feasible += 1
                if price < before - EPS:
                    st.best = price
                    detail = dict(cpu=elapsed, cost=price, k=self.round_no,
                                  step=self.event_step, prior=before, lower=lower,
                                  estimate=estimate, r_eff=result.r_eff, r_max=result.r_max,
                                  active=sum(bool(x) for x in sol.mode.values()))
                    st.winners.append((detail, sol))
        if elapsed >= self.clock.limits[-1]:
            raise Cutoff


class _Find(_Review, Start):
    pass


class _Improve(_Review, v12._Start):
    pass


def best_at(rounds, winners, limit):
    """Cheapest verified event by cutoff; earliest clock on ties."""
    k, event = v12.best_at(rounds, limit)
    best = (event[0], event[2], k, rounds[k-1].mode, event[3]) if event else None
    for entry, sol in winners:
        t, price = entry['cpu'], entry['cost']
        if t <= limit and (best is None or (price, t) < (best[1], best[0])):
            best = (t, price, entry['k'], 'review', sol)
    return best


class RCALNSV23(RCALNSV22):
    name = 'RC-ALNS-v2.3'

    def __init__(self, v2_cfg, v12_cfg, seed=0):
        super().__init__(v2_cfg, v12_cfg, seed, variant="floor")
        if self.cfg["cost"]["recovery_cost_weight"] < 0:
            raise ValueError("The lower bound requires nonnegative recovery cost weight")
        if self.cfg["alns"]["segment_length"] != 50 or not self.cfg["alns"]["verification_cache"]:
            raise ValueError("Task S requires 50-step segments and the ordinary verifier cache")

    def _plan(self, instance):
        # Same loop as floor. Use the original seed formula, alternating modes
        # and only ordinary find events to decide when to switch phases.
        initial = _BaHeftRound(self.improver._round_config("hybrid"), self.seed, empty_fix=True)
        yield SEED, initial
        if initial.events:
            self.review.best = initial.events[-1][2]
        finding, j = True, 1
        while True:
            seed = v12.round_seed(instance.iid, self.seed, j)
            if finding:
                mode, finder = FIND, self.finder
                cur = _Find(finder._round_config("hybrid"), seed, finder.ablation,
                            empty_fix=True, options=finder.options)
            else:
                mode = self.improver._round_mode(j)
                cur = _Improve(self.improver._round_config(mode), seed,
                               empty_fix=self.improver.empty_fix)
            cur.state, cur.round_no = self.review, len(self.rounds) + 1
            yield mode, cur
            if cur.events:
                self.review.best = min(self.review.best, cur.events[-1][2])
            j += 1
            if finding and cur.events:
                self.switch_cpu, _ = self.clock.read(stop=False)
                finding, j = False, 1

    def schedule(self, instance):
        self.review = ReviewState()
        ordinary = super().schedule(instance)
        best = best_at(self.rounds, self.review.winners, self.clock.limits[-1])
        self.feasible = best is not None
        if best is None:
            return ordinary
        self.review.best = best[1]
        self.best_round = best[2]
        return best[4].clone()
