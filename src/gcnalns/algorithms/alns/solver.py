"""Adaptive Large Neighborhood Search solver (Spec sec.15).

Loop: destroy -> repair -> full recovery verification -> simulated-annealing
acceptance. Operators are selected by adaptive roulette weights. Only solutions
passing full verification update the feasible incumbent; the augmented
objective (cost + recovery/deadline penalties) guides the search toward the
SLA-feasible region. GCN guidance is injected via a ``gcn_score`` hook
(``None`` for plain ALNS).
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import replace

import numpy as np

from ...config import Config
from ...core.cost import compute_cost
from ...core.fault_set import build_fault_set
from ...core.model import Instance, Solution
from ...core.protection import check_protection_policy, forced_protection_mode
from ...core.recovery import effective_budget, estimate_rmax, verify
from ...core.schedule_eval import CRITICAL_TIME_MODELS, compute_schedule, require_utilization
from ...data.links import get_factory
from ..base import Scheduler
from ..baselines import CriticalityHybrid
from .insertion import Repairer
from .pruning import R1Stats, prune_replicas
from .operators import DESTROY_OPS, REPAIR_OPS, worst_node_removal


def deployment_key(sol: Solution):
    """Task order is immaterial. Replica order, absent modes and empty lists are not."""
    return tuple((i, tuple(sol.placement[i]), sol.mode.get(i)) for i in sorted(sol.placement))


def _model_scope(inst, cfg, ablation):
    """Keep a small cache key even for large inputs with the same public ID.

    Capacity and tier-price sensitivity change node data in memory. Node order
    also breaks ties in recovery placement, so use the original mapping order.
    """
    from hashlib import sha256

    wf = inst.workflow
    inputs = (
        [(k, n.res_cpu, n.res_mem, n.compute, n.layer, n.cost_coef, n.failure_rate,
          n.queue_wait, n.fault_domain) for k, n in inst.continuum.nodes.items()],
        [(i, t.resource, t.mem, t.workload, t.ranku, t.criticality) for i, t in wf.tasks.items()],
        [(i, j, wf.data.get((i, j), 0.)) for i, j in wf.edges],
        cfg.get("links"), cfg.get("schedule"), cfg.get("rec_cost"), cfg.get("cost"),
        cfg.get("alns.m_max"), ablation,
    )
    if cfg.get("recovery.model") == "f4":
        inputs += (inst.meta["f4"], cfg["f4"])
    return sha256(repr(inputs).encode()).digest()


class _ScreenCache(dict):
    """RC-ALNS-B already shares this object for exactly one run."""

    def __init__(self):
        super().__init__()
        self.pool = OrderedDict()


class ALNS(Scheduler):
    name = "ALNS"
    use_gcn = False

    def __init__(self, cfg: Config, seed: int = 0, ablation: dict | None = None):
        super().__init__(cfg, seed)
        a = cfg["alns"]
        self.max_iter = a["max_iter"]
        self.m_max = a["m_max"]
        self.T0 = a["initial_temperature"]
        self.cooling = a["cooling_rate"]
        self.seg = a["segment_length"]
        self.react = a["reaction_factor"]
        self.scores = a["scores"]
        self.no_improve_stop = a["no_improve_stop"]
        self.restarts = int(a.get("restarts", 0))
        self.w_pen = a["recovery_penalty_weight"]
        self.w_dead = a["deadline_penalty_weight"]
        self.ablation = ablation or {}
        self.protection_mode = forced_protection_mode(self.ablation)
        if self.protection_mode == "all-active" and self.m_max < 2:
            raise ValueError("all-active requires alns.m_max >= 2")
        # B2 restart diversification can be ablated off (falls back to plain
        # break-on-stagnation).
        if not self.ablation.get("restarts", True):
            self.restarts = 0
        self.rng = np.random.default_rng(cfg.get("seeds.alns", 2026) + seed)
        self._gcn_score = None  # set by GCN-ALNS subclass
        self.slack_gate = self.use_gcn and cfg.get("alns.slack_gate", False)
        self.phase_gcn = self.use_gcn and cfg.get("alns.phase_gcn", False)
        self.r1_enabled = bool(cfg.get("alns.r1", True))
        self.phase_entry = cfg.get("alns.phase_entry", "P3") if self.phase_gcn else "P3"
        if self.phase_entry not in ("P1", "P2", "P3"):
            raise ValueError("alns.phase_entry must be P1, P2 or P3")
        if self.phase_entry != "P3":
            self.ablation = dict(self.ablation, gcn_destroy=False)
            if self.phase_entry == "P1":
                # The replica selector checks gcn_mode before using the score.
                self.ablation["gcn_mode"] = False
        if self.phase_gcn and self.slack_gate:
            raise ValueError("phase_gcn and slack_gate are separate policies")
        self._verification_cache = None
        self._uncached_pool = None
        self.verification_hits = 0
        self.verification_misses = 0

    # -- objective ----------------------------------------------------------
    def _quick_eval(self, instance, sol, factory):
        """Fast objective for the search loop (no full Omega enumeration).

        Returns ``(obj, cost, sched, est_r, r_eff, est_feasible, viol)`` where
        ``obj`` is the cost + penalty objective and ``viol`` is the raw
        constraint-violation magnitude V (deadline + recovery) used by the
        feasibility-first search phase.
        """
        sched = compute_schedule(instance, sol, factory, self.cfg)
        r_eff = effective_budget(instance, sched.cmax)
        if self.cfg.get("recovery.model") == "f4":
            # The legacy slack proxy measures completion delay. F4 has two
            # independent peaks and the old proxy cannot screen either one.
            result = self._verify_deployment(instance, sol, factory, sched)
            est_r, end = result.r_max, result.c_worst
        else:
            result = None
            est_r = estimate_rmax(instance, sol, sched, factory, self.cfg)
            end = sched.cmax
        bd = compute_cost(instance, sol, sched, factory, self.cfg)
        dead_viol = max(0.0, end - instance.deadline)
        rec_viol = max(0.0, est_r - r_eff)
        obj = bd.total + self.w_dead * dead_viol
        if self.ablation.get("recovery_penalty", True):
            obj += self.w_pen * rec_viol
        # V reflects the *definition* of feasibility (both deadline & recovery),
        # regardless of whether the recovery penalty is included in the cost obj.
        viol = dead_viol + rec_viol
        est_feasible = ((dead_viol <= 1e-9) and (est_r <= r_eff + 1e-9)
                        and check_protection_policy(instance, sol, self.ablation, self.m_max))
        if result is not None and not result.feasible:
            est_feasible = False
            if viol <= 1e-9:
                obj = viol = math.inf
        return obj, bd.total, sched, est_r, r_eff, est_feasible, viol

    def _search_objective(self, obj, viol, cost, have_feasible):
        """Feasibility-first (B1): before any feasible incumbent is found,
        minimise the violation V (cost only breaks ties); once feasible, switch
        to the cost + penalty objective. Ablating ``feasibility_first`` off
        always optimises the cost + penalty objective (plain-ALNS behaviour)."""
        if have_feasible or not self.ablation.get("feasibility_first", True):
            return obj
        return viol + 1e-4 * cost

    def _verify_deployment(self, instance, sol, factory, sched, *, pool=None):
        cache = self._verification_cache
        if cache is not None:
            key = deployment_key(sol)
            model = self.cfg.get("recovery.model")
            if model in CRITICAL_TIME_MODELS:
                from ...core.recovery_ct import valid_structure
                require_utilization(instance, self.cfg)
                if not valid_structure(instance, sol, self.cfg):
                    return verify(instance, sol, factory, self.cfg, sched,
                                  ablation=self.ablation, feasibility_only=pool is not None)
                # The same cache is shared across passive and hybrid rounds.
                # Never reuse results across L/T sensitivity or an SLA change.
                key = (model, instance.iid, instance.deadline, instance.recovery_window,
                       tuple(sorted(self.cfg["recovery"].items())), key)
                if model in ("f3", "f4"):
                    key = (key, _model_scope(instance, self.cfg, self.ablation))
            if model == "f4" or self._order_sensitive_resources:
                # Fractional CPU/memory sums may depend on dictionary iteration order.
                # F4 also keeps exact per-object metrics in their original order.
                key = (key, tuple(sol.placement))
            entry = cache.get(key)
            # A partial rejection or a successful one-sided F4.2 check
            # cannot serve a request for a two-sided diagnostic report.
            if entry is not None and (pool is not None or
                                      not (getattr(entry[1], "feasibility_only", False)
                                           or getattr(entry[1], "screened", False))):
                self.verification_hits += 1
                order, result = entry
                if order == tuple(sol.placement) or getattr(result, "feasibility_only", False):
                    return result
                # Repair can reinsert the same tasks in a different dict order.
                # Match verify's floating point additions exactly, including on Python 3.12.
                total = 0.0
                for fault in build_fault_set(instance, sol, sched):
                    delta = result.per_fault[fault.label()]
                    total += 0.0 if delta == math.inf else delta
                avg = total / result.n_faults if result.n_faults else 0.0
                return replace(result, avg_recovery=avg, recovery_cost=avg)
        self.verification_misses += 1
        options = {} if pool is None else dict(feasibility_only=True, pool=pool)
        res = verify(instance, sol, factory, self.cfg, sched, ablation=self.ablation, **options)
        if cache is not None:
            cache[key] = (tuple(sol.placement), res)
        return res

    def _full_eval(self, instance, sol, factory):
        sched = compute_schedule(instance, sol, factory, self.cfg)
        pool = getattr(self._verification_cache, "pool", self._uncached_pool)
        if pool is None:
            res = self._verify_deployment(instance, sol, factory, sched)
        else:
            res = self._verify_deployment(instance, sol, factory, sched, pool=pool)
            if getattr(res, "feasibility_only", False):
                return res, None
        bd = compute_cost(instance, sol, sched, factory, self.cfg,
                          recovery_cost=res.recovery_cost)
        return res, bd.total

    def _gcn_hook(self, instance, factory):
        return None  # overridden by GCN-ALNS

    def _gcn_mode_hook(self, instance, factory):
        return None  # overridden by GCN-ALNS (learned FT-mode head)

    def _suppress_gcn(self, instance, budget):
        return self.slack_gate and budget < instance.recovery_window

    # -- initial / restart solutions ----------------------------------------
    def _candidate_inits(self, instance, factory, gcn_score, gcn_mode):
        """Candidate warm-start solutions. Base ALNS offers the criticality
        hybrid plus a makespan-minimising HEFT-fastest solution (B3), which
        helps deadline-bound (tight) scenarios."""
        inits = [CriticalityHybrid(self.cfg).schedule(instance)]
        if self.ablation.get("init_diversify", True):
            try:
                from ..heft import HEFT
                inits.append(HEFT(self.cfg).schedule(instance))
            except Exception:
                pass
        return inits

    def _initial_solution(self, instance, factory, gcn_score, gcn_mode):
        """Pick the best warm-start among the candidates: prefer estimated
        feasible, then lower violation V, then lower objective."""
        best_sol, best_key = None, None
        for sol in self._candidate_inits(instance, factory, gcn_score, gcn_mode):
            if sol is None:
                continue
            if self.protection_mode is not None:
                # Project ALL tasks of every seed (hybrid, HEFT and GCN) into
                # the forced policy before ranking or verifying warm starts.
                sched = compute_schedule(instance, sol, factory, self.cfg)
                budget = max(effective_budget(
                    instance, min(sched.cmax, instance.deadline)), 0.0)
                repairer = Repairer(instance, factory, self.cfg, budget, gcn_score,
                                    ablation=self.ablation, gcn_mode=gcn_mode)
                from .operators import repair_insert
                repair_insert(instance, sol, [], repairer, self.m_max)
            obj, cost, sched, est_r, r_eff, est_feas, viol = self._quick_eval(
                instance, sol, factory)
            key = (0 if est_feas else 1, viol, obj)
            if best_key is None or key < best_key:
                best_key, best_sol = key, sol
        return best_sol

    def _restart_solution(self, instance, factory, base, gcn_score, gcn_mode):
        """Diversify on stagnation (B2): a large-kick destroy of the current
        best, repaired with the GCN-guided insertion operator."""
        if self.phase_entry != "P3":
            gcn_score = gcn_mode = None
        cand = base.clone()
        n = instance.workflow.num_tasks
        q = max(1, int(round(0.5 * n)))
        tasks = list(cand.placement.keys())
        if tasks:
            removed = [int(x) for x in self.rng.choice(
                tasks, size=min(q, len(tasks)), replace=False)]
        else:
            removed = list(instance.workflow.tasks.keys())
        for i in removed:
            cand.placement.pop(i, None)
            cand.mode.pop(i, None)
        sched = compute_schedule(instance, base, factory, self.cfg)
        budget = max(effective_budget(instance, min(sched.cmax, instance.deadline)), 0.0)
        # The triggering round may already have withheld both hooks. A restart
        # from a different base can further restrict, but never restore, them.
        if self._suppress_gcn(instance, budget):
            gcn_score = gcn_mode = None
        if self.slack_gate and gcn_score is None:
            self.gated_restarts += 1
        repairer = Repairer(instance, factory, self.cfg, budget, gcn_score,
                            ablation=self.ablation, gcn_mode=gcn_mode)
        from .operators import repair_insert
        repair_insert(instance, cand, removed, repairer, self.m_max)
        return cand

    # -- main loop ----------------------------------------------------------
    def _destroy(self, name, instance, cand, factory, gcn_score):
        if name == "worst_node":
            base = compute_schedule(instance, cand, factory, self.cfg)
            result = self._verify_deployment(instance, cand, factory, base)
            removed, node, count = worst_node_removal(
                instance, cand, self.cfg, self.rng, base, result, factory, self.ablation)
            self.last_worst_node = (node, count)
            return removed
        return DESTROY_OPS[name](instance, cand, self.cfg, self.rng, gcn_score)

    def schedule(self, instance: Instance) -> Solution:
        self.r1_stats = R1Stats()
        self.verification_hits = self.verification_misses = 0
        self.compressed_steps = self.gated_steps = self.gated_restarts = 0
        self.greedy_suppressed = False
        self.phase_start = None
        self.guided_steps = 0
        early = self.cfg.get("verifier_impl") == "v1.1" and self.cfg.get("verifier_e1")
        if self.cfg.get("alns.verification_cache", False):
            self._verification_cache = _ScreenCache() if early else {}
            self._order_sensitive_resources = any(
                not float(x).is_integer() for task in instance.workflow.tasks.values()
                for x in (task.resource, task.mem))
        elif early:
            self._uncached_pool = OrderedDict()
        try:
            out = self._search(instance)
            if self.r1_enabled and out.meta.get("found_feasible", False):
                t = time.perf_counter()
                out = self._postprocess(instance, out)
                self.r1_stats.seconds = time.perf_counter() - t
                self.runtime += self.r1_stats.seconds
            return out
        finally:
            # The evaluator always verifies the returned solution independently.
            self._verification_cache = None
            self._uncached_pool = None

    def _postprocess(self, instance, out):
        if not any(len(v) > 1 for v in out.placement.values()):
            return out
        factory = get_factory(instance, self.cfg)
        result, cost = self._full_eval(instance, out, factory)
        if not result.feasible:
            raise RuntimeError("R1 received an unverified incumbent")
        return prune_replicas(self, instance, factory, out, cost, self.r1_stats)[0]

    def _search(self, instance: Instance) -> Solution:
        t0 = time.perf_counter()
        factory = get_factory(instance, self.cfg)

        # The phase policy starts with the exact plain-ALNS warm start. In
        # particular no model or features are constructed on this path.
        gcn_score = gcn_mode = None
        if not self.phase_gcn:
            gcn_score = self._gcn_hook(instance, factory)
            gcn_mode = self._gcn_mode_hook(instance, factory)

        cur = self._initial_solution(instance, factory, gcn_score, gcn_mode)
        obj, cost, sched, est_r, r_eff, est_feas, viol = self._quick_eval(
            instance, cur, factory)
        cur_pen, cur_cost, cur_viol, cur_cbase = obj, cost, viol, sched.cmax
        best = cur.clone()
        best_pen, best_cost, best_viol = obj, cost, viol

        best_feasible = None
        best_feasible_cost = math.inf
        first_feas_iter = -1  # iteration at which feasibility was first reached
        # confirm the initial solution if it looks feasible
        if est_feas:
            res0, cost0 = self._full_eval(instance, cur, factory)
            if res0.feasible:
                best_feasible, best_feasible_cost = cur.clone(), cost0
                first_feas_iter = 0

        # GCN-guided destroy is only offered when a score hook + switch are on
        # (keeps plain ALNS behaviour identical for backward compatibility).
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
        total_eval = 0
        total_prune = 0
        conv_iter = 0

        for it in range(self.max_iter):
            have_feasible = best_feasible is not None
            cur_val = self._search_objective(cur_pen, cur_viol, cur_cost, have_feasible)
            best_val = self._search_objective(best_pen, best_viol, best_cost, have_feasible)

            # Only at a round boundary: a restart on the discovery step must
            # still use the same repair as plain ALNS.
            if self.phase_gcn and have_feasible and self.phase_start is None:
                self.phase_start = it + 1
                gcn_score, gcn_mode = self._phase_hooks(instance, factory)
                if gcn_score is not None and self.ablation.get("gcn_destroy", True):
                    # Preserve learned weights and any partial segment.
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
            d_name = self._roulette(plain_names if suppressed else d_names, dw)
            r_name = self._roulette(r_names, rw)

            repairer = Repairer(instance, factory, self.cfg, budget, step_score,
                                ablation=self.ablation, gcn_mode=step_mode)

            cand = cur.clone()
            removed = self._destroy(d_name, instance, cand, factory, step_score)
            REPAIR_OPS[r_name](instance, cand, removed, repairer, self.m_max)
            total_eval += repairer.n_eval
            total_prune += repairer.n_pruned

            cobj, ccost, csched, cest_r, creff, cest_feas, cviol = self._quick_eval(
                instance, cand, factory)
            cand_val = self._search_objective(cobj, cviol, ccost, have_feasible)

            dcount[d_name] += 1
            rcount[r_name] += 1
            outcome = 0.0
            accept = False
            if cand_val < cur_val - 1e-9:
                accept = True
                outcome = self.scores["better"]
            elif math.exp(-(cand_val - cur_val) / max(T, 1e-9)) > self.rng.random():
                accept = True
                outcome = self.scores["accepted"]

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

            # The quick cost excludes recovery. It can screen a proposal, but
            # only a strictly lower verified total may replace the incumbent.
            if cest_feas and ccost < best_feasible_cost - 1e-9:
                cres, cost_exact = self._full_eval(instance, cand, factory)
                if cres.feasible and cost_exact < best_feasible_cost:
                    best_feasible = cand.clone()
                    best_feasible_cost = cost_exact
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
                    # B2: diversifying restart instead of terminating.
                    restarts_left -= 1
                    base_kick = best_feasible if best_feasible is not None else best
                    cur = self._restart_solution(instance, factory, base_kick,
                                                 step_score, step_mode)
                    o, c, s, er, rf, ef, v = self._quick_eval(instance, cur, factory)
                    cur_pen, cur_cost, cur_viol, cur_cbase = o, c, v, s.cmax
                    T = self.T0
                    no_improve = 0
                    if ef and c < best_feasible_cost - 1e-9:
                        r2, ce = self._full_eval(instance, cur, factory)
                        if r2.feasible and ce < best_feasible_cost:
                            best_feasible = cur.clone()
                            best_feasible_cost = ce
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
            out.meta["protection_policy_satisfied"] = check_protection_policy(
                instance, out, self.ablation, self.m_max)
        return out

    # -- adaptive helpers ---------------------------------------------------
    def _roulette(self, names, weights):
        w = np.array([weights[n] for n in names], dtype=float)
        w = w / w.sum()
        return names[int(self.rng.choice(len(names), p=w))]

    def _update_weights(self, weights, score, count):
        for n in weights:
            if count[n] > 0:
                weights[n] = (1 - self.react) * weights[n] + self.react * (score[n] / count[n])
            weights[n] = max(weights[n], 1e-3)
