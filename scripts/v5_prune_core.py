"""Experiment-only replica pruning. Keep the frozen v5-phase source untouched."""
import math
import time
from dataclasses import dataclass

from gcnalns.algorithms.alns.solver import (ALNS, Repairer, Solution, Instance, DESTROY_OPS,
    REPAIR_OPS, effective_budget, check_protection_policy, get_factory)
from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms.gcn_alns import GCNALNS
from gcnalns.core.schedule_eval import exec_time


@dataclass
class PruneStats:
    triggers: int = 0
    scans: int = 0
    attempts: int = 0
    cache_hits: int = 0
    full: int = 0
    deleted: int = 0
    infeasible: int = 0
    nondecreasing: int = 0
    verify_s: float = 0.
    prune_s: float = 0.
    refresh_s: float = 0.


def extra(sol):
    return sum(len(v)-1 for v in sol.placement.values())


def prune(s,instance,factory,sol,cost,stats):
    """Immutable input. Every preserved deletion strictly lowers feasible exact cost."""
    start=time.perf_counter()
    stats.triggers+=1
    h,m=s.verification_hits,s.verification_misses
    nodes=instance.continuum.nodes
    while True:
        seq=sorted((-nodes[k].cost_coef*exec_time(instance,i,k),i,pos,k)
                   for i,repl in sol.placement.items() for pos,k in enumerate(repl) if pos)
        stats.scans+=1
        changed=False
        for _,i,_,k in seq:
            trial=sol.clone()
            repl=trial.placement[i]
            assert k in repl[1:] and k!=repl[0]
            repl.remove(k)
            trial.mode[i]=len(repl)>1
            trial.order=topo_node_order(instance,trial,s.cfg)
            t=time.perf_counter()
            res,new=s._full_eval(instance,trial,factory)
            stats.verify_s+=time.perf_counter()-t
            stats.attempts+=1
            if not res.feasible:
                stats.infeasible+=1
            elif new>=cost:
                stats.nondecreasing+=1
            else:
                assert math.isfinite(new) and new<cost
                sol,cost=trial,new
                stats.deleted+=1
                changed=True
        if not changed:
            break
    stats.cache_hits+=s.verification_hits-h
    stats.full+=s.verification_misses-m
    stats.prune_s+=time.perf_counter()-start
    assert stats.cache_hits+stats.full==stats.attempts==stats.deleted+stats.infeasible+stats.nondecreasing
    return sol,cost


class IncumbentPruning:
    def schedule(self,instance):
        # R2 is a historical standalone comparator, never combined with R1.
        self.r1_enabled=False
        self.pruning=PruneStats()
        return super().schedule(instance)

    def _pruned_state(self,instance,factory,best,cost):
        best,cost=prune(self,instance,factory,best,cost,self.pruning)
        start=time.perf_counter()
        cur=best.clone()
        obj,quick,sched,_,_,_,viol=self._quick_eval(instance,cur,factory)
        sec=time.perf_counter()-start
        self.pruning.refresh_s+=sec
        self.pruning.prune_s+=sec
        return best,cost,cur,obj,quick,viol,sched.cmax

    # This is the v5-phase loop with exactly three marked update sites.
    # A source-equality test rejects any unmarked change.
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
                # R2 BEGIN
                (best_feasible, best_feasible_cost, cur, cur_pen, cur_cost,
                 cur_viol, cur_cbase) = self._pruned_state(
                     instance, factory, best_feasible, best_feasible_cost)
                # R2 END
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
                    # R2 BEGIN
                    (best_feasible, best_feasible_cost, cur, cur_pen, cur_cost,
                     cur_viol, cur_cbase) = self._pruned_state(
                         instance, factory, best_feasible, best_feasible_cost)
                    # R2 END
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
                            # R2 BEGIN
                            (best_feasible, best_feasible_cost, cur, cur_pen, cur_cost,
                             cur_viol, cur_cbase) = self._pruned_state(
                                 instance, factory, best_feasible, best_feasible_cost)
                            # R2 END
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


class ALNSR2(IncumbentPruning,ALNS):
    pass


class PhaseR2(IncumbentPruning,GCNALNS):
    pass
