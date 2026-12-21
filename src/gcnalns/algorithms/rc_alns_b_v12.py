"""RC-ALNS-B v1.2 development candidates.

This module is deliberately separate from the frozen v1.1 implementation.  It
keeps the v1.1 round wrapper and search semantics, changing only the per-round
``m_max`` policy and, for candidate b, the empty ``over_backup`` selection.
"""
from __future__ import annotations

import math
import time
from copy import deepcopy
from dataclasses import dataclass

from ..config import Config
from ..core.model import Solution
from ..experiments.budget_panel import Clock, Cutoff
from ..utils.provenance import content_hash
from . import rc_alns_b as v11
from .alns import solver
from .alns.insertion import Repairer
from .alns.operators import DESTROY_OPS, REPAIR_OPS
from .alns.pruning import R1Stats, prune_replicas
from .alns.solver import deployment_key
from ..core.cost import compute_cost
from ..core.protection import check_protection_policy
from ..core.recovery import effective_budget, estimate_rmax
from ..core.schedule_eval import compute_schedule
from ..data.links import get_factory
from .base import Scheduler


def round_seed(iid, original, k):
    """The v1.1 round seed rule, retained for exact same-numbered alignment."""
    if k < 1:
        raise ValueError("rounds start at one")
    if k == 1:
        return original
    return int(content_hash(["rc-alns-b-v1", iid, original, k])[-16:], 16)


class _Start(v11._Start):
    """v1.1 observed start with optional empty-destroy accounting."""

    def __init__(self, cfg=None, seed=0, ablation=None, *, empty_fix=False):
        # Bypass the frozen RCALNS constructor.  The development configuration
        # intentionally contains the new ``v12`` section, while all ALNS
        # behavior still comes from the same implementation as v1.1.
        solver.ALNS.__init__(self, cfg, seed, ablation)
        self.empty_fix = bool(empty_fix)
        self.over_backup_excluded = 0
        self.best_verified_cost = None

    def _has_active(self, sol):
        return any(bool(sol.mode.get(i)) for i in sol.placement)

    def choose_destroy(self, choices, weights, current):
        """Select a destroy operator, excluding empty ``over_backup`` draws."""
        name = self._roulette(choices, weights)
        if self.empty_fix and name == "over_backup" and not self._has_active(current):
            self.over_backup_excluded += 1
            name = self._roulette([n for n in choices if n != "over_backup"], weights)
        return name

    def _search(self, instance):
        # Candidate a is exactly the v1.1 search.  Candidate b uses a local copy
        # of the frozen loop so the excluded draw consumes no search step.
        if not self.empty_fix:
            out = super()._search(instance)
            self.best_verified_cost = (self.events[-1][2] if self.events else None)
            return out
        out = _search_with_empty_fix(self, instance)
        self.best_verified_cost = (self.events[-1][2] if self.events else None)
        return out


@dataclass
class Round:
    k: int
    seed: int
    mode: str
    start: float
    end: float
    hits: int
    misses: int
    final: Solution | None
    events: list
    iterations: int
    best_verified_cost: float | None
    over_backup_excluded: int
    r1_calls: int
    r1_removed: int

    def at(self, limit):
        return next((e for e in reversed(self.events) if e[0] <= limit), None)


def best_at(rounds, limit):
    candidates = ((r.k, e) for r in rounds if (e := r.at(limit)) is not None)
    return min(candidates, key=lambda x: x[1][2], default=(None, None))


class RCALNSBv12(v11.RCALNSBudget):
    """Alternating-round v1.2a/v1.2b scheduler for development use."""

    name = "RC-ALNS-B-v1.2"
    _V12_KEYS = frozenset(("variant", "max_rounds", "round_mode",
                           "alternating", "empty_fix"))

    @classmethod
    def validate_config(cls, cfg):
        """Validate and serialize the runtime switches used by v1.2."""
        data = cfg.get("v12")
        if not isinstance(data, dict):
            raise ValueError("v1.2 requires a v12 mapping")
        unknown = sorted(set(data) - cls._V12_KEYS)
        missing = sorted({"alternating", "empty_fix"} - set(data))
        if unknown:
            raise ValueError("unknown v12 keys", unknown)
        if missing:
            raise ValueError("missing explicit v12 switches", missing)
        if data["alternating"] is not True or data["empty_fix"] is not True:
            raise ValueError("v1.2 alternating and empty_fix must be true")
        if data.get("variant") not in ("a", "b"):
            raise ValueError("v12.variant must be a or b")
        if data.get("round_mode", "alternating") not in ("alternating", "passive", "hybrid"):
            raise ValueError("unknown v12.round_mode")
        return {
            "variant": data["variant"],
            "max_rounds": data.get("max_rounds"),
            "round_mode": data.get("round_mode", "alternating"),
            "alternating": data["alternating"],
            "empty_fix": data["empty_fix"],
            "effective_empty_fix": True,
        }

    def __init__(self, cfg=None, seed=0, ablation=None, *, variant=None):
        if cfg is None:
            from ..config import load_config
            cfg = load_config()
        Scheduler.__init__(self, cfg, seed)
        self.runtime_config = self.validate_config(self.cfg)
        self.variant = variant or self.runtime_config["variant"]
        self.empty_fix = self.runtime_config["effective_empty_fix"]

    def _round_config(self, mode):
        data = deepcopy(self.cfg.data)
        data.setdefault("alns", {})["m_max"] = 1 if mode == "passive" else 2
        return Config(data)

    def _round_mode(self, k):
        """Return the configured round policy, with alternating as the base."""
        policy = self.cfg.get("v12.round_mode", "alternating")
        if policy == "passive":
            return "passive"
        if policy == "hybrid":
            return "hybrid"
        return "hybrid" if k % 2 else "passive"

    def schedule(self, instance, *, audit_first=None, max_rounds=None):
        self.rounds = []
        self.iterations, self.hits, self.misses = [], [], []
        self.verification_hits = self.verification_misses = 0
        current = None
        self.clock = clock = Clock(instance.workflow.num_tasks)
        limit = clock.limits[-1]
        shared = None
        start = 0.0
        configured_max = self.cfg.get("v12.max_rounds")
        if max_rounds is None:
            max_rounds = configured_max
        while start < limit and (max_rounds is None or len(self.rounds) < int(max_rounds)):
            k = len(self.rounds) + 1
            mode = self._round_mode(k)
            cfg = self._round_config(mode)
            current = _Start(cfg, round_seed(instance.iid, self.seed, k),
                             empty_fix=self.empty_fix)
            current.clock, current.events, current.shared = clock, [], shared
            current.iterations, current.hit_times, current.miss_times = [], [], []
            try:
                final = current.schedule(instance)
            except Cutoff:
                final = None
            if current.events:
                current.best_verified_cost = current.events[-1][2]
            end, _ = clock.read(stop=False)
            record = Round(k, current.seed, mode, start, end,
                           current.verification_hits, current.verification_misses,
                           final, current.events, len(current.iterations),
                           current.best_verified_cost, current.over_backup_excluded,
                           current.r1_stats.attempts, current.r1_stats.deleted)
            self.iterations.extend(current.iterations)
            self.hits.extend(current.hit_times)
            self.misses.extend(current.miss_times)
            self.rounds.append(record)
            self.verification_hits += record.hits
            self.verification_misses += record.misses
            if k == 1 and audit_first is not None:
                before, wall = time.process_time(), time.perf_counter()
                audit_first(record)
                clock.start += time.process_time() - before
                clock.wall += time.perf_counter() - wall
            if final is None or end >= limit:
                break
            shared = current.shared
            start, _ = clock.read(stop=False)
        self.cpu, self.runtime = clock.finish()
        self.best_round, best = best_at(self.rounds, limit)
        self.feasible = best is not None
        if best is not None:
            result = best[3].clone()
        elif self.rounds:
            result = self.rounds[0].final
        else:
            result = None
        if result is not None:
            selected = next(r for r in self.rounds if r.k == self.best_round) if self.best_round else None
            result.meta["v12_rounds"] = [
                {"round": r.k, "mode": r.mode, "seed": r.seed,
                 "best_verified_cost": r.best_verified_cost,
                 "over_backup_excluded": r.over_backup_excluded,
                 "start": r.start, "end": r.end}
                for r in self.rounds]
            result.meta["v12_return_round"] = selected.k if selected else None
            result.meta["v12_return_mode"] = selected.mode if selected else None
            result.meta["v12_variant"] = self.variant
        return result


def _search_with_empty_fix(self, instance):
    """Copy of the frozen ALNS loop with only the v1.2b draw repair added."""
    t0 = time.perf_counter()
    self.event_step = 0
    if self.shared is None:
        self.shared = self._verification_cache
    else:
        self._verification_cache = self.shared
    self.pending = False
    self.iterations, self.hit_times, self.miss_times = [], [], []
    factory = get_factory(instance, self.cfg)
    gcn_score = gcn_mode = None
    if not self.phase_gcn:
        gcn_score = self._gcn_hook(instance, factory)
        gcn_mode = self._gcn_mode_hook(instance, factory)
    cur = self._initial_solution(instance, factory, gcn_score, gcn_mode)
    obj, cost, sched, est_r, r_eff, est_feas, viol = self._quick_eval(instance, cur, factory)
    cur_pen, cur_cost, cur_viol, cur_cbase = obj, cost, viol, sched.cmax
    best = cur.clone()
    best_pen, best_cost, best_viol = obj, cost, viol
    best_feasible = None
    best_feasible_cost = math.inf
    first_feas_iter = -1
    if est_feas:
        res0, cost0 = self._full_eval(instance, cur, factory)
        if res0.feasible:
            best_feasible, best_feasible_cost = cur.clone(), cost0
            first_feas_iter = 0
    d_names = [n for n in DESTROY_OPS if n != "low_gcn"]
    if gcn_score is not None and self.ablation.get("gcn_destroy", True):
        d_names.append("low_gcn")
    if self.cfg.get("alns.worst_node_removal", False):
        d_names.append("worst_node")
    plain_names = [n for n in d_names if n != "low_gcn"]
    r_names = list(REPAIR_OPS)
    dw = {n: 1.0 for n in d_names}
    rw = {n: 1.0 for n in r_names}
    dscore = {n: 0.0 for n in d_names}
    rscore = {n: 0.0 for n in r_names}
    dcount = {n: 0 for n in d_names}
    rcount = {n: 0 for n in r_names}
    T = self.T0
    no_improve = 0
    restarts_left = self.restarts
    total_eval = total_prune = conv_iter = 0
    self.over_backup_excluded = 0
    for it in range(self.max_iter):
        have_feasible = best_feasible is not None
        cur_val = self._search_objective(cur_pen, cur_viol, cur_cost, have_feasible)
        best_val = self._search_objective(best_pen, best_viol, best_cost, have_feasible)
        if self.phase_gcn and have_feasible and self.phase_start is None:
            self.phase_start = it + 1
            gcn_score, gcn_mode = self._phase_hooks(instance, factory)
            if gcn_score is not None and self.ablation.get("gcn_destroy", True):
                d_names.insert(len(d_names) - int("worst_node" in d_names), "low_gcn")
                dw["low_gcn"] = 1.0
                dscore["low_gcn"] = 0.0
                dcount["low_gcn"] = 0
        budget = max(effective_budget(instance, min(cur_cbase, instance.deadline)), 0.0)
        self.compressed_steps += int(budget < instance.recovery_window)
        suppressed = self._suppress_gcn(instance, budget)
        self.gated_steps += int(suppressed)
        step_score, step_mode = (None, None) if suppressed else (gcn_score, gcn_mode)
        self.guided_steps += int(step_score is not None)
        choices = plain_names if suppressed else d_names
        d_name = self.choose_destroy(choices, dw, cur)
        r_name = self._roulette(r_names, rw)
        repairer = Repairer(instance, factory, self.cfg, budget, step_score,
                            ablation=self.ablation, gcn_mode=step_mode)
        cand = cur.clone()
        removed = self._destroy(d_name, instance, cand, factory, step_score)
        REPAIR_OPS[r_name](instance, cand, removed, repairer, self.m_max)
        total_eval += repairer.n_eval
        total_prune += repairer.n_pruned
        cobj, ccost, csched, cest_r, creff, cest_feas, cviol = self._quick_eval(instance, cand, factory)
        cand_val = self._search_objective(cobj, cviol, ccost, have_feasible)
        dcount[d_name] += 1
        rcount[r_name] += 1
        outcome = 0.0
        accept = False
        if cand_val < cur_val - 1e-9:
            accept, outcome = True, self.scores["better"]
        elif math.exp(-(cand_val - cur_val) / max(T, 1e-9)) > self.rng.random():
            accept, outcome = True, self.scores["accepted"]
        if accept:
            cur = cand
            cur_pen, cur_cost, cur_viol, cur_cbase = cobj, ccost, cviol, csched.cmax
        if cand_val < best_val - 1e-9:
            best = cand.clone()
            best_pen, best_cost, best_viol = cobj, ccost, cviol
            outcome = self.scores["best"]
            no_improve = 0
        else:
            no_improve += 1
        if cest_feas and ccost < best_feasible_cost - 1e-9:
            cres, cost_exact = self._full_eval(instance, cand, factory)
            if cres.feasible and cost_exact < best_feasible_cost:
                best_feasible, best_feasible_cost = cand.clone(), cost_exact
                conv_iter = it
                if first_feas_iter < 0:
                    first_feas_iter = it
        dscore[d_name] += outcome
        rscore[r_name] += outcome
        if (it + 1) % self.seg == 0:
            self._update_weights(dw, dscore, dcount)
            self._update_weights(rw, rscore, rcount)
            dscore = {n: 0.0 for n in d_names}
            rscore = {n: 0.0 for n in r_names}
            dcount = {n: 0 for n in d_names}
            rcount = {n: 0 for n in r_names}
        T *= self.cooling
        if no_improve >= self.no_improve_stop:
            if restarts_left > 0:
                restarts_left -= 1
                base_kick = best_feasible if best_feasible is not None else best
                cur = self._restart_solution(instance, factory, base_kick, step_score, step_mode)
                o, c, s, er, rf, ef, v = self._quick_eval(instance, cur, factory)
                cur_pen, cur_cost, cur_viol, cur_cbase = o, c, v, s.cmax
                T = self.T0
                no_improve = 0
                if ef and c < best_feasible_cost - 1e-9:
                    r2, ce = self._full_eval(instance, cur, factory)
                    if r2.feasible and ce < best_feasible_cost:
                        best_feasible, best_feasible_cost = cur.clone(), ce
                        conv_iter = it
                        if first_feas_iter < 0:
                            first_feas_iter = it
            else:
                break
    out = best_feasible if best_feasible is not None else best
    self.runtime = time.perf_counter() - t0
    self.convergence_iter = conv_iter
    self.first_feasible_iter = first_feas_iter
    self.prune_ratio = total_prune / total_eval if total_eval else 0.0
    out.meta["found_feasible"] = best_feasible is not None
    if self.protection_mode is not None:
        out.meta["protection_policy"] = self.protection_mode
        out.meta["protection_policy_satisfied"] = check_protection_policy(instance, out, self.ablation, self.m_max)
    if self.pending:
        self.iterations.append(time.process_time() - self.clock.start)
    return out


RCALNSBv12A = RCALNSBv12
RCALNSBv12B = RCALNSBv12

