"""RC-ALNS v2 search used for the development-only Task N evaluation.

The v2 search keeps the frozen RC-ALNS-B implementation intact and adds two
explicit, opt-in mechanisms.  A small pool of recent failed node/task
scenarios is simulated exactly before an apparently promising candidate is
accepted, and two operators use the most recently identified scenario to
repair the affected part of a deployment.  The module is deliberately
standalone so importing it never changes the v1/v1.2 implementations.

Only development inputs are intended for this module.  It does not change the
verifier, cost model, or any frozen configuration.
"""
from __future__ import annotations

import math
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from ..config import Config, load_config
from ..core.cost import compute_cost
from ..core.dag import schedule_order
from ..core.fault_set import Fault
from ..core.model import Instance, Solution
from ..core.recovery import effective_budget, simulate_fault, verify
from ..core.schedule_eval import compute_schedule, exec_time
from ..core.verify_v11 import indexed
from ..data.links import get_factory
from . import rc_alns_b_v12 as v12
from .alns.insertion import Repairer
from .alns.operators import (
    DESTROY_OPS,
    REPAIR_OPS,
    _q,
    _strip,
    random_removal,
    repair_insert,
)
from .alns.solver import deployment_key
from .base import Scheduler
from .ra_repair import _promote


OLD_DESTROY_OPERATORS = frozenset(("high_risk", "over_backup"))
OLD_REPAIR_OPERATORS = frozenset(
    ("min_recdelay", "active_enhance", "passive_downgrade")
)


@dataclass(frozen=True)
class V2Options:
    """Search switches recorded in the v2 configuration.

    ``objective_feedback`` is an optional extension used by V2-op.  It keeps
    the pooled violation only as a location hint while leaving the objective
    and acceptance calculation unchanged.  The four required switches remain
    ``pool``, ``guide``, ``lite`` and ``k``.
    """

    pool: bool = True
    guide: bool = True
    lite: bool = False
    k: int = 5
    objective_feedback: bool = True

    @classmethod
    def from_config(cls, cfg: Config) -> "V2Options":
        data = cfg.get("v2")
        if not isinstance(data, dict):
            raise ValueError("RC-ALNS v2 requires a v2 mapping")
        unknown = sorted(
            set(data)
            - {"pool", "guide", "lite", "k", "objective_feedback"}
        )
        if unknown:
            raise ValueError(f"unknown v2 keys: {unknown}")
        missing = sorted({"pool", "guide", "lite", "k"} - set(data))
        if missing:
            raise ValueError(f"missing v2 keys: {missing}")
        k = int(data["k"])
        if k < 1:
            raise ValueError("v2.k must be a positive integer")
        return cls(
            pool=bool(data["pool"]),
            guide=bool(data["guide"]),
            lite=bool(data["lite"]),
            k=k,
            objective_feedback=bool(data.get("objective_feedback", True)),
        )


def _copy_solution(dst: Solution, src: Solution) -> None:
    """Replace a mutated solution with a trial returned by ``_promote``."""

    dst.placement = {i: list(v) for i, v in src.placement.items()}
    dst.mode = dict(src.mode)
    dst.order = {k: list(v) for k, v in src.order.items()}
    dst.meta = dict(src.meta)


class Start(v12._Start):
    """One all-hybrid RC-ALNS v2 round.

    The inherited start retains the v1.2b empty ``over_backup`` draw fix and
    the observed full-verification event journal.  The search loop below is a
    local copy of the frozen loop with only the v2 changes added.
    """

    def __init__(
        self,
        cfg: Config | None = None,
        seed: int = 0,
        ablation: dict | None = None,
        *,
        empty_fix: bool = True,
        options: V2Options | None = None,
    ):
        super().__init__(cfg, seed, ablation, empty_fix=empty_fix)
        self.v2_options = options or V2Options.from_config(self.cfg)
        self.vio: dict[Any, tuple[float, Any]] = {}
        self._vio_pool_version: dict[Any, int] = {}
        self.pool_simulations = 0
        self.pool_cpu_seconds = 0.0
        self.pool_cache_hits = 0
        self.pool_cache_stale = 0
        self.pool_cache_misses = 0
        self.pool_rejections = 0
        self.pool_full_checks = 0

    def pooled(self, inst, sol, sched, reff, fac):
        """Return the largest exact pooled violation and its scenario key.

        At most ``k`` node/task scenarios are simulated.  Link scenarios are
        deliberately left to the full verifier, matching the v2 specification.
        Values are cached per deployment for the current round.  A later pool
        insertion therefore does not retroactively refill an already cached
        deployment, which is the documented approximation.
        """

        if not self.v2_options.pool:
            return 0.0, None
        key = deployment_key(sol)
        pool = getattr(self._verification_cache, "pool", None)
        version = len(pool) if pool is not None else 0
        if key in self.vio:
            self.pool_cache_hits += 1
            if self._vio_pool_version.get(key, version) < version:
                self.pool_cache_stale += 1
            return self.vio[key]
        self.pool_cache_misses += 1
        best: tuple[float, Any] = (0.0, None)
        if pool:
            # E1 keeps newest failures at the front.  Only node/task keys are
            # eligible for the v2 feedback simulation.
            replay = None
            candidates = [x for x in pool if x and x[0] in ("node", "task")]
            for pooled_key in candidates[: self.v2_options.k]:
                fault = None
                if pooled_key[0] == "node":
                    hosts = {
                        node for replicas in sol.placement.values() for node in replicas
                    }
                    if pooled_key[1] not in hosts:
                        continue
                    fault = Fault(kind="node", k=pooled_key[1])
                else:
                    task = pooled_key[1]
                    if task not in sol.placement or len(pooled_key) < 3:
                        continue
                    replica_index = pooled_key[2]
                    replicas = sol.placement[task]
                    if replica_index >= len(replicas):
                        continue
                    fault = Fault(kind="task", i=task, k=replicas[replica_index])
                sim_start = time.process_time()
                if self.cfg.get("f4.revision") == "4.2":
                    from ..core.recovery_f4 import FastReplay, fault_peaks
                    if replay is None:
                        replay = FastReplay(self.view, sol, sched, self.cfg)
                    end, delay = fault_peaks(replay, fault)
                    violation = max(end - inst.deadline, delay - inst.recovery_window)
                elif self.cfg.get("recovery.model") == "f4":
                    from ..core.recovery_f4 import simulate_fault_f4
                    end, elapsed = simulate_fault_f4(
                        self.view, sol, sched, fault, fac, self.cfg)
                    # These maxima can occur at different fault times.
                    violation = max(end - inst.deadline, elapsed - inst.recovery_window)
                else:
                    end = simulate_fault(
                        self.view, sol, sched, fault, fac, self.cfg, order=self.ordr)
                    violation = (math.inf if end == math.inf
                                 else max(0.0, end - sched.cmax) - reff)
                self.pool_cpu_seconds += time.process_time() - sim_start
                self.pool_simulations += 1
                if violation > 1e-9 and violation > best[0]:
                    best = (violation, pooled_key)
        self.vio[key] = best
        self._vio_pool_version[key] = version
        return best

    def _search(self, instance):
        return search(self, instance)


def violated_removal(start: Start, inst: Instance, sol: Solution, key):
    """Remove tasks involved in the selected pooled node/task scenario."""

    q = _q(inst, start.cfg, start.rng)
    if key is None or not key or key[0] in ("link", "external"):
        return random_removal(inst, sol, start.cfg, start.rng)
    if key[0] == "node":
        tasks = [i for i, replicas in sol.placement.items() if key[1] in replicas]
    else:
        task = key[1]
        if task not in sol.placement or len(key) < 3:
            return random_removal(inst, sol, start.cfg, start.rng)
        replica_index = key[2]
        replicas = sol.placement[task]
        if replica_index >= len(replicas):
            return random_removal(inst, sol, start.cfg, start.rng)
        host = replicas[replica_index]
        # A task-instance violation removes the failed task, its predecessors,
        # and all tasks sharing the failed node.
        tasks = [i for i, placed in sol.placement.items() if host in placed]
        tasks.extend(inst.workflow.predecessors(task))
        tasks.append(task)
        tasks = list(dict.fromkeys(tasks))
    start.rng.shuffle(tasks)
    removed = [int(t) for t in tasks[:q]]
    if not removed:
        return random_removal(inst, sol, start.cfg, start.rng)
    _strip(sol, removed)
    return removed


def promote_repair(
    start: Start,
    inst: Instance,
    sol: Solution,
    removed,
    repairer: Repairer,
    fac,
):
    """Insert removed tasks, then promote the longest one or two to active."""

    repair_insert(inst, sol, removed, repairer, start.m_max)
    if start.m_max < 2:
        return sol
    candidates = [
        i
        for i in removed
        if i in sol.placement and sol.placement[i] and not sol.is_active(i)
    ]
    if not candidates:
        return sol
    candidates.sort(key=lambda i: -exec_time(inst, i, sol.placement[i][0]))
    count = 1 + int(start.rng.integers(0, 2))
    for task in candidates[:count]:
        base = compute_schedule(inst, sol, fac, start.cfg)
        trial = _promote(inst, sol, task, base, fac, start.cfg)
        if trial is not None:
            _copy_solution(sol, trial)
    return sol


def _record_failed_pool_key(start: Start, sol: Solution, e: list, result=None) -> None:
    """Expose the newest E1 failure to ``violated`` after a rejected check."""

    pool = getattr(start._verification_cache, "pool", None)
    if start.cfg.get("recovery.model") == "f4":
        # A failed read is not a pooled node/task violation. A cached
        # rejection can also refer to a different key than the pool head.
        e[6] = getattr(result, "failure_key", None)
    elif pool:
        newest = next(iter(pool))
        e[6] = newest
    start.pool_rejections += 1


def search(start: Start, instance: Instance):
    """Run one v2 search round using the inherited CPU clock and event journal."""

    t0 = time.perf_counter()
    start.event_step = 0
    if start.shared is None:
        start.shared = start._verification_cache
    else:
        start._verification_cache = start.shared
    start.pending = False
    start.iterations, start.hit_times, start.miss_times = [], [], []
    start.vio = {}
    start._vio_pool_version = {}
    start.pool_simulations = 0
    start.pool_cpu_seconds = 0.0
    start.pool_cache_hits = 0
    start.pool_cache_stale = 0
    start.pool_cache_misses = 0
    start.pool_rejections = 0
    start.pool_full_checks = 0

    # A pool-disabled variant must use complete verification immediately.  E1
    # normally installs an OrderedDict on the screen cache, so explicitly
    # remove it for this ablation.
    if not start.v2_options.pool and hasattr(start._verification_cache, "pool"):
        start._verification_cache.pool = None

    fac = get_factory(instance, start.cfg)
    start.view = indexed(instance)
    start.ordr = schedule_order(instance.workflow, start.cfg)

    if start.v2_options.guide:
        destroy_names = [n for n in DESTROY_OPS if n != "low_gcn"] + ["violated"]
        repair_names = list(REPAIR_OPS) + ["promote"]
    else:
        destroy_names = [n for n in DESTROY_OPS if n != "low_gcn"]
        repair_names = list(REPAIR_OPS)
    if start.v2_options.lite:
        destroy_names = [
            n for n in destroy_names if n not in OLD_DESTROY_OPERATORS
        ]
        repair_names = [n for n in repair_names if n not in OLD_REPAIR_OPERATORS]

    destroy_weights = {n: 1.0 for n in destroy_names}
    repair_weights = {n: 1.0 for n in repair_names}
    destroy_scores = {n: 0.0 for n in destroy_names}
    repair_scores = {n: 0.0 for n in repair_names}
    destroy_counts = {n: 0 for n in destroy_names}
    repair_counts = {n: 0 for n in repair_names}

    best_feasible, best_feasible_cost = None, math.inf
    start.first_feasible_iter = -1

    def full(sol, e: list) -> bool:
        """Run complete verification only after quick/pool screens pass."""

        nonlocal best_feasible, best_feasible_cost
        if not (e[4] and e[5] <= 1e-9):
            return False
        start.pool_full_checks += int(start.v2_options.pool)
        result, exact_cost = start._full_eval(instance, sol, fac)
        if getattr(result, "feasible", False):
            if exact_cost is not None and exact_cost < best_feasible_cost - 1e-9:
                best_feasible, best_feasible_cost = sol.clone(), exact_cost
                if start.first_feasible_iter < 0:
                    start.first_feasible_iter = start.event_step
            return True
        # A partial E1 rejection inserts a fresh scenario into the shared pool.
        # Remove the deployment cache so the next pass can inspect it.  Link
        # failures remain a full-verifier concern and are marked infeasible
        # without fabricating a recovery amount.
        start.vio.pop(deployment_key(sol), None)
        _record_failed_pool_key(start, sol, e, result)
        e[4] = False
        return False

    def evaluate(sol):
        obj, cost, sched, est_r, r_eff, est_feas, viol = start._quick_eval(
            instance, sol, fac
        )
        return [obj, cost, sched, r_eff, est_feas, viol, None]

    def tighten(e: list, sol: Solution):
        if not start.v2_options.pool:
            full(sol, e)
            return e
        # Two passes preserve the prototype's documented behaviour.  The
        # second pass sees a scenario newly added by a failed full check.
        for _ in range(2):
            exact_violation, key = start.pooled(
                instance, sol, e[2], e[3], fac
            )
            if exact_violation > 1e-9:
                e[6] = key
                if start.v2_options.objective_feedback:
                    dead = max(0.0, e[2].cmax - instance.deadline)
                    old_recovery = max(0.0, e[5] - dead)
                    if exact_violation > old_recovery:
                        e[0] += start.w_pen * (exact_violation - old_recovery)
                        e[5] = dead + exact_violation
                    e[4] = False
                # V2-op intentionally leaves objective, violation and
                # acceptance untouched.  It still records the location.
                return e
            if e[4] and e[5] <= 1e-9:
                if full(sol, e):
                    return e
                # A newly inserted node/task key will be seen on the next pass.
                continue
            return e
        return e

    current = start._initial_solution(instance, fac, None, None)
    current_eval = evaluate(current)
    if start.v2_options.pool:
        current_eval = tighten(current_eval, current)
    else:
        full(current, current_eval)
    best, best_eval = current.clone(), current_eval

    temperature = start.T0
    no_improve = 0
    restarts_left = start.restarts
    start.over_backup_excluded = 0

    for iteration in range(start.max_iter):
        have_feasible = best_feasible is not None
        search_objective = start._search_objective
        current_value = search_objective(
            current_eval[0], current_eval[5], current_eval[1], have_feasible
        )
        best_value = search_objective(
            best_eval[0], best_eval[5], best_eval[1], have_feasible
        )
        budget = max(
            effective_budget(instance, min(current_eval[2].cmax, instance.deadline)),
            0.0,
        )
        destroy_name = start.choose_destroy(destroy_names, destroy_weights, current)
        repair_name = start._roulette(repair_names, repair_weights)
        repairer = Repairer(
            instance,
            fac,
            start.cfg,
            budget,
            None,
            ablation=start.ablation,
            gcn_mode=None,
        )
        candidate = current.clone()
        if destroy_name == "violated":
            # ``_destroy`` performs the same observation bookkeeping for the
            # built-in operators.  Keep it identical for the new operator.
            if start.pending:
                start.iterations.append(time.process_time() - start.clock.start)
            start.pending = True
            start.clock.read()
            start.event_step += 1
            removed = violated_removal(start, instance, candidate, current_eval[6])
        else:
            removed = start._destroy(destroy_name, instance, candidate, fac, None)
        if repair_name == "promote":
            promote_repair(start, instance, candidate, removed, repairer, fac)
        else:
            REPAIR_OPS[repair_name](instance, candidate, removed, repairer, start.m_max)

        candidate_eval = evaluate(candidate)
        u = start.rng.random()
        limit = max(
            current_value - 1e-9,
            current_value - max(temperature, 1e-9) * math.log(max(u, 1e-300)),
        )
        candidate_value = search_objective(
            candidate_eval[0], candidate_eval[5], candidate_eval[1], have_feasible
        )
        destroy_counts[destroy_name] += 1
        repair_counts[repair_name] += 1
        outcome = 0.0
        promising = candidate_value < limit or (
            candidate_eval[4] and candidate_eval[1] < best_feasible_cost - 1e-9
        )
        if promising:
            if start.v2_options.pool:
                candidate_eval = tighten(candidate_eval, candidate)
                candidate_value = search_objective(
                    candidate_eval[0],
                    candidate_eval[5],
                    candidate_eval[1],
                    have_feasible,
                )
            else:
                full(candidate, candidate_eval)
        if candidate_value < limit:
            outcome = (
                start.scores["better"]
                if candidate_value < current_value - 1e-9
                else start.scores["accepted"]
            )
            current, current_eval = candidate, candidate_eval
        if candidate_value < best_value - 1e-9:
            best, best_eval = candidate.clone(), candidate_eval
            outcome = start.scores["best"]
            no_improve = 0
        else:
            no_improve += 1
        destroy_scores[destroy_name] += outcome
        repair_scores[repair_name] += outcome

        if (iteration + 1) % start.seg == 0:
            start._update_weights(destroy_weights, destroy_scores, destroy_counts)
            start._update_weights(repair_weights, repair_scores, repair_counts)
            destroy_scores = {n: 0.0 for n in destroy_names}
            repair_scores = {n: 0.0 for n in repair_names}
            destroy_counts = {n: 0 for n in destroy_names}
            repair_counts = {n: 0 for n in repair_names}

        temperature *= start.cooling
        if no_improve >= start.no_improve_stop:
            if restarts_left <= 0:
                break
            restarts_left -= 1
            current = start._restart_solution(
                instance, fac, best_feasible if best_feasible is not None else best, None, None
            )
            current_eval = evaluate(current)
            if start.v2_options.pool:
                current_eval = tighten(current_eval, current)
            else:
                full(current, current_eval)
            temperature = start.T0
            no_improve = 0

    out = best_feasible if best_feasible is not None else best
    start.runtime = time.perf_counter() - t0
    start.convergence_iter = 0
    start.prune_ratio = 0.0
    out.meta["found_feasible"] = best_feasible is not None
    out.meta["v2_options"] = {
        "pool": start.v2_options.pool,
        "guide": start.v2_options.guide,
        "lite": start.v2_options.lite,
        "k": start.v2_options.k,
        "objective_feedback": start.v2_options.objective_feedback,
    }
    out.meta["v2_pool_simulations"] = start.pool_simulations
    out.meta["v2_pool_cpu_seconds"] = start.pool_cpu_seconds
    out.meta["v2_pool_cache_stale"] = start.pool_cache_stale
    if start.pending:
        start.iterations.append(time.process_time() - start.clock.start)
    return out


class RCALNSV2(Scheduler):
    """All-hybrid RC-ALNS v2 scheduler for development inputs."""

    name = "RC-ALNS-v2"

    def __init__(
        self,
        cfg: Config | None = None,
        seed: int = 0,
        ablation: dict | None = None,
        *,
        options: V2Options | None = None,
    ):
        if cfg is None:
            cfg = load_config()
        super().__init__(cfg, seed)
        self.options = options or V2Options.from_config(cfg)
        self.ablation = ablation or {}
        if not cfg.get("verifier_e1", False):
            raise ValueError("RC-ALNS v2 requires verifier_e1 for pooled screening")

    def _round_config(self, mode: str = "hybrid") -> Config:
        data = deepcopy(self.cfg.data)
        data.setdefault("alns", {})["m_max"] = 2
        data.setdefault("v12", {})["round_mode"] = "hybrid"
        return Config(data)

    def schedule(self, instance: Instance, *, max_rounds: int | None = None):
        # Import locally to keep the module import path light for callers that
        # only need the v1/v1.2 schedulers.
        from ..experiments.budget_panel import Clock, Cutoff

        self.rounds = []
        self.iterations, self.hits, self.misses = [], [], []
        self.verification_hits = self.verification_misses = 0
        self.pool_simulations = self.pool_cache_stale = 0
        self.pool_cpu_seconds = 0.0
        self.pool_cache_hits = self.pool_cache_misses = 0
        self.pool_rejections = self.pool_full_checks = 0
        clock = self.clock = Clock(instance.workflow.num_tasks)
        limit = clock.limits[-1]
        shared = None
        start_cpu = 0.0
        while start_cpu < limit and (max_rounds is None or len(self.rounds) < int(max_rounds)):
            number = len(self.rounds) + 1
            cfg = self._round_config("hybrid")
            current = Start(
                cfg,
                v12.round_seed(instance.iid, self.seed, number),
                self.ablation,
                empty_fix=True,
                options=self.options,
            )
            current.clock, current.events, current.shared = clock, [], shared
            current.iterations, current.hit_times, current.miss_times = [], [], []
            try:
                final = current.schedule(instance)
            except Cutoff:
                final = None
            end, _ = clock.read(stop=False)
            record = v12.Round(
                number,
                current.seed,
                "hybrid",
                start_cpu,
                end,
                current.verification_hits,
                current.verification_misses,
                final,
                current.events,
                len(current.iterations),
                current.events[-1][2] if current.events else None,
                current.over_backup_excluded,
                current.r1_stats.attempts,
                current.r1_stats.deleted,
            )
            self.iterations.extend(current.iterations)
            self.hits.extend(current.hit_times)
            self.misses.extend(current.miss_times)
            self.rounds.append(record)
            self.verification_hits += record.hits
            self.verification_misses += record.misses
            for name in (
                "pool_simulations",
                "pool_cpu_seconds",
                "pool_cache_stale",
                "pool_cache_hits",
                "pool_cache_misses",
                "pool_rejections",
                "pool_full_checks",
            ):
                setattr(self, name, getattr(self, name) + getattr(current, name, 0))
            if final is None or end >= limit:
                break
            shared = current.shared
            start_cpu, _ = clock.read(stop=False)

        self.cpu, self.runtime = clock.finish()
        self.best_round, best = v12.best_at(self.rounds, limit)
        self.feasible = best is not None
        if best is not None:
            result = best[3].clone()
            selected = next(r for r in self.rounds if r.k == self.best_round)
        elif self.rounds:
            result = self.rounds[0].final
            selected = None
        else:
            result = None
            selected = None
        if result is not None:
            result.meta["v2_rounds"] = [
                {
                    "round": r.k,
                    "mode": r.mode,
                    "seed": r.seed,
                    "best_verified_cost": r.best_verified_cost,
                    "start": r.start,
                    "end": r.end,
                }
                for r in self.rounds
            ]
            result.meta["v2_return_round"] = selected.k if selected else None
            result.meta["v2_return_mode"] = selected.mode if selected else None
            result.meta["v2_options"] = self.options.__dict__.copy()
        return result


def independent_exact(instance: Instance, solution: Solution, cfg: Config) -> dict:
    """Independently verify a returned deployment and compute its exact cost."""

    factory = get_factory(instance, cfg)
    base = compute_schedule(instance, solution, factory, cfg)
    result = verify(instance, solution, factory, cfg, base)
    cost = compute_cost(
        instance,
        solution,
        base,
        factory,
        cfg,
        recovery_cost=result.recovery_cost,
    ).total
    return {
        "feasible": bool(result.feasible),
        "cost": cost,
        "r_max": result.r_max,
        "r_eff": result.r_eff,
        "c_base": base.cmax,
        "result": result,
    }


# A concise alias makes the class convenient from experiment dispatchers.
RCALNSBv2 = RCALNSV2

