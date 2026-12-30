"""One F4.2 development timing check, without an experiment runner.

Choose verify (one complete BA-HEFT verification), seed (only V3's initial
BA-HEFT + R1 round), or v3 (one original 200 CPU second V3 schedule).
Only JSON is printed. No search budget, configuration or result file is edited.
"""
from __future__ import annotations

import argparse
from functools import wraps
import json
import os
from pathlib import Path
import time

if __name__ == "__main__":
    # Match the T1 single-process worker before importing numerical libraries.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

from ..algorithms.ba_heft import ba_heft
from ..algorithms.rc_alns_v3 import RCALNSV3, SEED
from ..config import load_f42_config
from ..core.recovery import verify
from ..data.instance_builder import load_instance
from ..data.links import get_factory
from ..utils.provenance import file_hash, json_safe
from .budget_panel import RATES, ROOTS

# Median edge count (161) among the seven medium-load, medium-SLA cases.
DEFAULT_CASE = "v5_SIPHT_medium_medium_medium_2.json"
DEFAULT_SEED = 970  # First T1 offset


def _observe_r1(postprocess, clock, entry):
    """Time the entire R1 call, including its incumbent check and interrupted trials."""
    @wraps(postprocess)
    def observed(*args, **kwargs):
        if entry:
            raise RuntimeError("Expected at most one R1 pass per V3 round")
        start, wall = time.process_time() - clock.start, time.perf_counter() - clock.wall
        completed = False
        try:
            result = postprocess(*args, **kwargs)
            completed = True
            return result
        finally:
            end, stop = time.process_time() - clock.start, time.perf_counter() - clock.wall
            limit = clock.limits[-1]
            entry.update(start_cpu_s=start, end_cpu_s=end, cpu_s=end - start,
                         in_budget_cpu_s=max(0., min(end, limit) - start),
                         start_wall_s=wall, end_wall_s=stop, wall_s=stop - wall,
                         returned=completed, completed_in_budget=completed and end <= limit)
    return observed


class _TimedV3(RCALNSV3):
    """Keep the production V3 plan, clock, shared cache and event journal."""

    def __init__(self, cfg, seed, *, seed_only):
        super().__init__(cfg, cfg, seed)
        self.seed_only = seed_only

    def _plan(self, instance):
        self.r1_intervals = []
        self.stop_reason = None
        for mode, cur in super()._plan(instance):
            interval = {}
            self.r1_intervals.append(interval)
            # Instrument only this new round object. No global monkeypatch.
            cur._postprocess = _observe_r1(cur._postprocess, self.clock, interval)
            try:
                yield mode, cur
            finally:
                del cur._postprocess
            if mode == SEED and (not cur.events or not interval):
                self.stop_reason = "seed_not_verified_or_not_pruned"
                return
            if sum(x.get("cpu_s", 0.) for x in self.r1_intervals) > .1 * self.clock.limits[-1]:
                self.stop_reason = "r1_over_10_percent"
                return
            if mode == SEED and self.seed_only:
                self.stop_reason = "seed_only"
                return


def summarize(solver, *, intervals=False):
    """Count only completed iterations timestamped at or before the CPU cutoff."""
    budget = solver.clock.limits[-1]
    rows = []
    for r, interval in zip(solver.rounds, solver.r1_intervals):
        if interval:
            rows.append(dict(round=r.k, mode=r.mode, seed=r.seed,
                             trials=r.r1_calls, removed=r.r1_removed, **interval))
    seed = next((x for x in rows if x["mode"] == SEED), None)
    actual_cpu = sum(x["cpu_s"] for x in rows)
    covered = sum(x["in_budget_cpu_s"] for x in rows)
    search = [r for r in solver.rounds if r.mode == "search"]
    target = .1 * budget
    seed_ok = bool(seed and seed["completed_in_budget"] and seed["cpu_s"] <= target)
    summary = dict(
        budget_cpu_s=budget, cpu_s=solver.cpu, wall_s=solver.runtime,
        overrun_cpu_s=max(0., solver.cpu - budget),
        stop_reason=solver.stop_reason or "budget", feasible=solver.feasible,
        seed_round_cpu_s=solver.rounds[0].end - solver.rounds[0].start,
        seed_r1=seed, seed_r1_target_met=seed_ok, r1_target_cpu_s=target,
        additional_r1_cpu_s=sum(x["cpu_s"] for x in rows if x["mode"] != SEED),
        total_r1_cpu_s=actual_cpu, total_r1_wall_s=sum(x["wall_s"] for x in rows),
        total_r1_in_budget_cpu_s=covered, total_r1_fraction=actual_cpu / budget,
        total_r1_target_met=seed_ok and actual_cpu <= target,
        search_rounds_started=len(search),
        search_rounds_completed=sum(r.final is not None and r.end <= budget for r in search),
        search_iterations_completed=sum(t <= budget for t in solver.iterations),
        iterations_completed_after_cutoff=sum(t > budget for t in solver.iterations),
    )
    if intervals:
        summary["r1_intervals"] = rows
    return summary


def measure(instance, cfg, phase, seed=DEFAULT_SEED, *, intervals=False):
    if cfg.get("f4.revision") != "4.2" or instance.meta["f4"].get("revision") != "4.2":
        raise ValueError("This check requires F4.2 inputs and configuration")
    if phase == "verify":
        fac = get_factory(instance, cfg)
        sol = ba_heft(instance, cfg)
        cpu, wall = time.process_time(), time.perf_counter()
        result = verify(instance, sol, fac, cfg, feasibility_only=False)
        cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
        return dict(verify_cpu_s=cpu, verify_wall_s=wall, faults=result.n_faults,
                    events=result.events, feasible=result.feasible, c_worst=result.c_worst,
                    r_max=result.r_max, active_tasks=sum(sol.mode.values()))
    if phase not in ("seed", "v3"):
        raise ValueError("Expected verify, seed or v3")
    if instance.workflow.num_tasks != 100 or RATES[-1] * instance.workflow.num_tasks != 200.:
        raise ValueError("Choose a 100-task input with the original 200 CPU second budget")
    solver = _TimedV3(cfg, seed, seed_only=phase == "seed")
    solver.schedule(instance)
    return dict(seed=seed, **summarize(solver, intervals=intervals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("verify", "seed", "v3"), default="verify")
    parser.add_argument("--instance", type=Path, default=Path(DEFAULT_CASE),
                        help="medium60 filename or path to one development input")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--intervals", action="store_true", help="include each R1 timing interval")
    args = parser.parse_args()
    path = args.instance
    if path.parent == Path("."):
        path = ROOTS["medium60"] / path
    cfg = load_f42_config()
    inst = load_instance(path, cfg)
    report = dict(model="f4.2", phase=args.phase, iid=inst.iid, sha256=file_hash(path),
                  data_source=inst.meta.get("data_source"), tasks=inst.workflow.num_tasks,
                  edges=inst.workflow.num_edges, nodes=inst.continuum.num_nodes,
                  sla=inst.meta["f4"]["sla"])
    report.update(measure(inst, cfg, args.phase, args.seed, intervals=args.intervals))
    print(json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
