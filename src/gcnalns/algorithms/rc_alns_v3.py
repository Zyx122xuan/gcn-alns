"""RC-ALNS v3: search which tasks to protect and where, on exact failure scenarios.

Round 0 is the fallback of v2.2: backup-aware HEFT, verified and pruned. Then independent rounds
of one search run until the CPU budget ends. The cheapest fully verified deployment is returned.
The caller supplies the recovery model in both configurations. Changes against v2.2:
* no quick estimate. A promising candidate is checked on the pooled violated scenarios and, if it
  passes, on all scenarios;
* repair "joint" chooses protection mode, primary node and backup node of a task together;
* destroy "few" removes one to three tasks, for small moves;
* one search phase. The estimate-driven v1.2 phase is dropped.
Switches (all on in the method): exact, joint, few, feedback, guide, seed, restart; m_max.
"""
from __future__ import annotations

import math
import time
from copy import deepcopy
from dataclasses import dataclass

from ..config import Config
from ..core.cost import compute_cost
from ..core.dag import schedule_order
from ..core.recovery import effective_budget
from ..core.schedule_eval import (check_fault_domain, check_resource_feasibility,
                                  compute_schedule, exec_time)
from ..core.verify_v11 import indexed
from ..data.links import get_factory
from . import rc_alns_b_v12 as v12
from .alns.insertion import Repairer, _apply_place
from .alns.operators import DESTROY_OPS, REPAIR_OPS, _strip
from .alns.solver import deployment_key
from .base import topo_node_order
from .rc_alns_v2 import Start, _record_failed_pool_key, promote_repair, violated_removal
from .rc_alns_v22 import RCALNSV22, SEED, _BaHeftRound


@dataclass(frozen=True)
class V3Options:
    exact: bool = True      # False: gate candidates by the quick estimate, as v2.2 does
    joint: bool = True      # repair operator "joint"
    few: bool = True        # destroy operator "few"
    feedback: bool = True   # violation of pooled scenarios enters objective and acceptance
    guide: bool = True      # operators "violated" and "promote"
    seed: bool = True       # round 0
    restart: bool = True    # both independent rounds and within-round restarts
    m_max: int = 2          # 1: passive recovery only. Round 0 uses backups, so it is left out


def few_removal(sol, rng):
    tasks = list(sol.placement)
    size = min(int(rng.integers(1, 4)), len(tasks))
    removed = [int(x) for x in rng.choice(tasks, size=size, replace=False)]
    _strip(sol, removed)
    return removed


def joint_repair(inst, sol, removed, repairer, m_max, rng, *, parent=None):
    """Active or passive with equal chance. Each copy goes to the cheapest or the earliest
    finishing node, with equal chance, of a random subset of the admissible nodes.

    Reserve the original primary of every pending task before assigning any new
    replicas. If the parent is feasible this guarantees a place for every primary.
    Callers without a parent use first fit for the reservation. Return None when
    no complete reservation is found. No deliberately overfull fallback is used.
    """
    nodes, removed = inst.continuum.nodes, set(removed)
    where, finish = {}, {}
    free = dict.fromkeys(nodes, 0.0)
    load = repairer.reset_placement()
    load.reserve(sol, removed)
    order = schedule_order(inst.workflow, repairer.cfg)
    reserved = {}
    for i in order:
        if i not in removed:
            continue
        if parent is not None:
            k = parent.placement[i][0]
            if not load.fits(i, k):
                return None
        else:
            k = next((k for k in nodes if load.fits(i, k)), None)
            if k is None:
                return None
        reserved[i] = k
        load.add(i, k)
    for i in order:
        if i not in removed:
            hosts, active = sol.placement[i], sol.mode[i]
            for k in hosts:
                load.remove(i, k)
        else:
            k = reserved[i]
            load.remove(i, k)
            hosts = []
            for _ in range(2 if m_max > 1 and rng.random() < 0.5 else 1):
                domains = {nodes[k].fault_domain for k in hosts}
                pool = [k for k, n in nodes.items() if n.fault_domain not in domains
                        and load.fits(i, k)]
                if not pool:
                    break
                cheap = rng.random() < 0.5
                size = max(1, int(len(pool)*rng.random()))
                pool = [pool[x] for x in rng.permutation(len(pool))[:size]]
                if load.f4:
                    def metric(k):
                        c = repairer.candidate(i, k)
                        return c.price if cheap else c.finish(free[k])
                    hosts.append(min(pool, key=metric))
                elif cheap:
                    hosts.append(min(pool, key=lambda k: nodes[k].cost_coef*exec_time(inst, i, k)))
                else:
                    hosts.append(min(pool, key=lambda k: max(
                        free[k], repairer._comm_in(i, k, where, finish)[0])+exec_time(inst, i, k)))
            if not hosts:
                return None
            active = len(hosts) > 1
        _apply_place(repairer, sol, i, hosts, active, where, finish, free, load.cpu, load.mem)
    sol.order = topo_node_order(inst, sol, repairer.cfg)
    return sol if check_resource_feasibility(inst, sol) else None


class V3Round(Start):
    """One round. Clock, event journal, verification cache and scenario pool are inherited."""

    def __init__(self, cfg, seed, *, v3, options):
        super().__init__(cfg, seed, None, empty_fix=True, options=options)
        self.v3 = v3
        if not v3.restart:
            self.restarts = 0
        self.joint_rejections = 0
        self.inner_restarts = 0

    def _quick_eval(self, inst, sol, fac):
        if not self.v3.exact:
            return super()._quick_eval(inst, sol, fac)
        sched = compute_schedule(inst, sol, fac, self.cfg)
        r_eff = effective_budget(inst, sched.cmax)
        price = compute_cost(inst, sol, sched, fac, self.cfg).total
        late, short = max(0.0, sched.cmax-inst.deadline), max(0.0, -r_eff)
        return (price+self.w_dead*late+self.w_pen*short, price, sched, 0.0, r_eff,
                late <= 1e-9, late+short)

    def _begin_iteration(self):
        if self.pending:
            self.iterations.append(time.process_time()-self.clock.start)
        self.pending = True
        self.clock.read()
        self.event_step += 1

    def _joint(self, inst, cur, cand, removed, repairer):
        return joint_repair(inst, cand, removed, repairer, self.m_max, self.rng, parent=cur)

    def _proposal(self, inst, fac, cur, cur_e, names, weights):
        """Return the candidate and the operators that should receive credit."""
        rng = self.rng
        picks = [self._roulette(n, w) for n, w in zip(names, weights)]
        destroy, repair = picks
        budget = max(effective_budget(inst, min(cur_e[2].cmax, inst.deadline)), 0.0)
        repairer = Repairer(inst, fac, self.cfg, budget, None, ablation=self.ablation)
        cand = cur.clone()
        self._begin_iteration()
        if destroy == "few":
            removed = few_removal(cand, rng)
        elif destroy == "violated":
            removed = violated_removal(self, inst, cand, cur_e[6])
        else:
            removed = DESTROY_OPS[destroy](inst, cand, self.cfg, rng, None)
        if repair == "joint":
            if self._joint(inst, cur, cand, removed, repairer) is None:
                # This is possible with an infeasible starting solution.
                # Keep the normal weight/temperature/iteration accounting.
                self.joint_rejections += 1
                cand = None
        elif repair == "promote":
            promote_repair(self, inst, cand, removed, repairer, fac)
        else:
            REPAIR_OPS[repair](inst, cand, removed, repairer, self.m_max)
        return cand, picks

    def _search(self, inst):
        t0 = time.perf_counter()
        self.event_step = 0
        if self.shared is None:
            self.shared = self._verification_cache
        else:
            self._verification_cache = self.shared
        self.pending = False
        self.iterations, self.hit_times, self.miss_times = [], [], []
        self.vio, self._vio_pool_version = {}, {}
        self.over_backup_excluded, self.first_feasible_iter = 0, -1
        fac = get_factory(inst, self.cfg)
        self.view, self.ordr = indexed(inst), schedule_order(inst.workflow, self.cfg)
        o, rng = self.v3, self.rng
        names = (["random", "criticality", "congested"]+["few"]*o.few+["violated"]*o.guide,
                 ["insert", "min_cost"]+["joint"]*o.joint+["promote"]*o.guide)
        weights = [dict.fromkeys(n, 1.0) for n in names]
        scores = [dict.fromkeys(n, 0.0) for n in names]
        counts = [dict.fromkeys(n, 0) for n in names]
        found, found_cost = None, math.inf

        # e = [objective, cost, schedule, budget, may be feasible, violation, scenario]
        def evaluate(sol):
            obj, price, sched, _, r_eff, ok, viol = self._quick_eval(inst, sol, fac)
            # Other inherited repair heuristics can fall back to an overfull
            # host. Do not reward such a trial or spend scenario checks on it.
            if (not sched.feasible or not check_resource_feasibility(inst, sol)
                    or not check_fault_domain(inst, sol)):
                return [math.inf, price, sched, r_eff, False, math.inf, None]
            return [obj, price, sched, r_eff, ok, viol, None]

        def value(e):
            return self._search_objective(e[0], e[5], e[1], found is not None)

        def check(e, sol):
            """Pooled scenarios, then all of them. A scenario found by the full check is pooled and
            measured in the second pass."""
            nonlocal found, found_cost
            if not math.isfinite(e[5]):
                return
            for _ in range(2):
                viol, key = self.pooled(inst, sol, e[2], e[3], fac)
                if viol > 1e-9:
                    e[6] = key
                    if o.feedback:
                        late = max(0.0, e[2].cmax-inst.deadline)
                        old = max(0.0, e[5]-late)
                        if viol > old:
                            e[0] += self.w_pen*(viol-old)
                            e[5] = late+viol
                        e[4] = False
                    return
                if not (e[4] and e[5] <= 1e-9):
                    return
                result, price = self._full_eval(inst, sol, fac)
                if result.feasible:
                    if price < found_cost-1e-9:
                        found, found_cost = sol.clone(), price
                        if self.first_feasible_iter < 0:
                            self.first_feasible_iter = self.event_step
                    return
                self.vio.pop(deployment_key(sol), None)
                _record_failed_pool_key(self, sol, e, result)
                e[4] = False

        cur = self._initial_solution(inst, fac, None, None)
        cur_e = evaluate(cur)
        check(cur_e, cur)
        best, best_e = cur.clone(), cur_e
        temperature, stale, restarts = self.T0, 0, self.restarts
        for step in range(1, self.max_iter+1):
            now, record = value(cur_e), value(best_e)
            cand, picks = self._proposal(inst, fac, cur, cur_e, names, weights)
            e = evaluate(cand) if cand is not None else None
            limit = max(now-1e-9,
                        now-max(temperature, 1e-9)*math.log(max(rng.random(), 1e-300)))
            had = found is not None
            v = value(e) if e is not None else math.inf
            if e is not None and (v < limit or (e[4] and e[1] < found_cost-1e-9)):
                check(e, cand)
                v = self._search_objective(e[0], e[5], e[1], had)
            reward = 0.0
            if v < limit:
                reward = self.scores["better" if v < now-1e-9 else "accepted"]
                cur, cur_e = cand, e
            stale += 1
            if v < record-1e-9:
                best, best_e, reward, stale = cand.clone(), e, self.scores["best"], 0
            for name, s, n in zip(picks, scores, counts):
                s[name] += reward
                n[name] += 1
            if step % self.seg == 0:
                for j, n in enumerate(names):
                    self._update_weights(weights[j], scores[j], counts[j])
                    scores[j], counts[j] = dict.fromkeys(n, 0.0), dict.fromkeys(n, 0)
            temperature *= self.cooling
            if stale >= self.no_improve_stop:
                if not restarts:
                    break
                restarts -= 1
                self.inner_restarts += 1
                cur = self._restart_solution(inst, fac, found if found is not None else best,
                                             None, None)
                cur_e = evaluate(cur)
                check(cur_e, cur)
                temperature, stale = self.T0, 0
        if self.pending:
            self.iterations.append(time.process_time()-self.clock.start)
        out = found if found is not None else best
        self.runtime = time.perf_counter()-t0
        out.meta["found_feasible"] = found is not None
        return out


class RCALNSV3(RCALNSV22):
    name = "RC-ALNS-v3"

    def __init__(self, v2_cfg, v12_cfg=None, seed=0, *, options=None):
        # The single F4 profile carries both sets of switches. Historical
        # callers continue to supply two separate configurations.
        super().__init__(v2_cfg, v2_cfg if v12_cfg is None else v12_cfg, seed)
        self.v3 = options or V3Options()
        if self.v3.m_max not in (1, 2):
            raise ValueError("V3 requires one or two replicas")

    def _plan(self, instance):
        """Yield (mode, round). RCALNSV22.schedule runs them on one clock."""
        data = deepcopy(self.improver._round_config("hybrid").data)
        data["alns"]["m_max"] = self.v3.m_max
        if not self.v3.restart:
            data["alns"]["restarts"] = 0
        data["v2"] = self.finder.cfg.data["v2"]
        cfg = Config(data)
        if self.v3.seed and self.v3.m_max > 1:
            yield SEED, _BaHeftRound(cfg, self.seed, empty_fix=True)
        self.switch_cpu, _ = self.clock.read(stop=False)
        j = 1
        while j == 1 or self.v3.restart:
            yield "search", V3Round(cfg, v12.round_seed(instance.iid, self.seed, j),
                                    v3=self.v3, options=self.finder.options)
            j += 1
