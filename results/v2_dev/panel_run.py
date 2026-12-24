"""Development-panel runner for Task N.

The default invocation schedules all 240 development inputs for the six
pre-registered methods at offsets 800--802.  ``--limit`` and ``--methods`` are
provided for the mandatory 12-case V2-op cost pilot and for resumable local
checks.  No formal or sealed input path is accepted by the panel guard.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import platform
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

# Allow the runner to be invoked directly from a clean checkout.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gcnalns.algorithms import rc_alns_b_v12 as v12
from gcnalns.algorithms.rc_alns_v2 import RCALNSV2, independent_exact
from gcnalns.config import Config, load_config
from gcnalns.core.model import Solution
from gcnalns.data.instance_builder import load_instance
from gcnalns.experiments.budget_panel import RATES
from gcnalns.reproductions.ra_moma_exact import RAMOMAExact
from gcnalns.utils.provenance import content_hash, file_hash

SOURCE = ROOT / "results/v11_search_dev/panel.csv"
OUT = ROOT / "results/v2_dev"
V2_CONFIG = ROOT / "config/dev/rc_alns_v2.yaml"
V12_CONFIG = ROOT / "config/frozen/rc_alns_v12_r3.yaml"
METHODS = ("v1.2", "V2", "V2-lite", "V2-pool", "V2-op", "RA-MOMA-exact")
OFFSETS = (800, 801, 802)


def check(value, message):
    if not value:
        raise RuntimeError(message)


def read_panel():
    rows = list(csv.DictReader(SOURCE.open(encoding="utf-8")))
    check(len(rows) == 240, f"panel size {len(rows)}")
    for row in rows:
        path_text = row["path"].replace("\\", "/").lower()
        forbidden = ("formal_panel", "formal_rows", "/test/", "sealed", "archive")
        check(not any(token in path_text for token in forbidden), row["iid"])
        path = ROOT / row["path"]
        check(path.is_file(), row["iid"])
        check(file_hash(path) == row["sha"], f"input hash {row['iid']}")
        obj = json.loads(path.read_bytes())
        check(obj["iid"] == row["iid"], row["iid"])
        check(obj.get("meta", {}).get("role") == "train", row["iid"])
    return rows


def deployment(solution: Solution | None):
    if solution is None:
        return None
    return content_hash(
        {k: getattr(solution, k) for k in ("placement", "mode", "order")}
    )


def active_count(solution: Solution | None):
    if solution is None:
        return None
    return sum(bool(solution.mode.get(i)) for i in solution.placement)


def _v2_config(method: str) -> Config:
    cfg = load_config(V2_CONFIG)
    data = deepcopy(cfg.data)
    switches = {
        "V2": (True, True, False, True),
        "V2-lite": (True, True, True, True),
        "V2-pool": (True, False, False, True),
        # The pool is still used to locate the failed scenario.  Its exact
        # amount is excluded from the objective and acceptance calculation.
        "V2-op": (True, True, False, False),
    }[method]
    pool, guide, lite, objective_feedback = switches
    data["v2"].update(
        pool=pool,
        guide=guide,
        lite=lite,
        k=5,
        objective_feedback=objective_feedback,
    )
    return Config(data)


def make_scheduler(method: str, offset: int):
    if method == "v1.2":
        return v12.RCALNSBv12(load_config(V12_CONFIG), offset)
    if method in {"V2", "V2-lite", "V2-pool", "V2-op"}:
        return RCALNSV2(_v2_config(method), offset)
    if method == "RA-MOMA-exact":
        return RAMOMAExact(load_config(V12_CONFIG), offset)
    raise KeyError(method)


def _clock_rows(scheduler, final, instance, cfg):
    """Select best verified event at each budget and preserve round history."""

    if hasattr(scheduler, "clock"):
        budgets = [round(c * instance.workflow.num_tasks, 9) for c in RATES]
        times = scheduler.clock.times
        history = []
        events = []
        for record in getattr(scheduler, "rounds", []):
            events.extend(record.events)
            history.append(
                {
                    "round": int(record.k),
                    "seed": int(record.seed),
                    "mode": getattr(record, "mode", "hybrid"),
                    "start": float(record.start),
                    "end": float(record.end),
                    "iterations": int(record.iterations),
                    "events": [
                        {
                            "cpu": float(e[0]),
                            "wall": float(e[1]),
                            "cost": float(e[2]),
                            "step": int(e[4]),
                            "solution": deployment(e[3]),
                            "active_tasks": active_count(e[3]),
                        }
                        for e in record.events
                    ],
                }
            )
        rows = []
        for c, budget in zip(RATES, budgets):
            eligible = [e for e in events if e[0] <= budget]
            best = min(eligible, key=lambda e: e[2], default=None)
            chosen = best[3] if best is not None else None
            if chosen is None and final is not None and scheduler.cpu <= budget:
                # Natural completion with no verified event is an infeasible
                # fallback and is deliberately not promoted to feasible.
                chosen = final
            rows.append(
                {
                    "c": float(c),
                    "budget": float(budget),
                    "cpu": float(times[budget][0]),
                    "wall": float(times[budget][1]),
                    "iterations": sum(
                        1 for x in getattr(scheduler, "iterations", []) if x <= budget
                    ),
                    "feasible": bool(best is not None),
                    "cost": None if best is None else float(best[2]),
                    "solution": deployment(chosen),
                    "active_tasks": active_count(chosen),
                    "best_round": next(
                        (r.k for r in scheduler.rounds if best in r.events), None
                    )
                    if best is not None
                    else None,
                    "best_mode": next(
                        (getattr(r, "mode", "hybrid") for r in scheduler.rounds if best in r.events),
                        None,
                    )
                    if best is not None
                    else None,
                    "return_round": (
                        chosen.meta.get("v2_return_round")
                        if chosen is not None and "v2_return_round" in chosen.meta
                        else getattr(scheduler, "best_round", None)
                    ),
                    "return_mode": (
                        chosen.meta.get("v2_return_mode")
                        if chosen is not None and "v2_return_mode" in chosen.meta
                        else ("hybrid" if scheduler.name.startswith("RC-ALNS") else None)
                    ),
                    "r1_calls": int(
                        getattr(getattr(scheduler, "r1_stats", None), "attempts", 0)
                    ),
                    "r1_removed": int(
                        getattr(getattr(scheduler, "r1_stats", None), "deleted", 0)
                    ),
                }
            )
        return rows, history

    # RA-MOMA-exact is a descriptive, non-budget scheduler.  Its one returned
    # deployment is assessed independently and is available at all budgets
    # only when the measured CPU time fits that budget.
    exact = independent_exact(instance, final, cfg) if final is not None else None
    rows = []
    for c in RATES:
        budget = round(c * instance.workflow.num_tasks, 9)
        available = final is not None and scheduler.runtime <= budget
        rows.append(
            {
                "c": float(c),
                "budget": float(budget),
                "cpu": float(scheduler.runtime),
                "wall": float(scheduler.runtime),
                "iterations": int(getattr(scheduler, "convergence_iter", 0)),
                "feasible": bool(available and exact and exact["feasible"]),
                "cost": None if not available or not exact or not exact["feasible"] else float(exact["cost"]),
                "solution": deployment(final) if available else None,
                "active_tasks": active_count(final) if available else None,
                "best_round": None,
                "best_mode": None,
                "return_round": None,
                "return_mode": None,
                "r1_calls": 0,
                "r1_removed": 0,
            }
        )
    return rows, []


def one_job(job):
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    method = job["method"]
    cfg = load_config(V12_CONFIG) if method in {"v1.2", "RA-MOMA-exact"} else _v2_config(method)
    instance = load_instance(ROOT / job["path"], cfg)
    started = time.process_time()
    scheduler = make_scheduler(method, int(job["offset"]))
    final = scheduler.schedule(instance)
    job_cpu = time.process_time() - started
    rows, history = _clock_rows(scheduler, final, instance, cfg)

    # Independent full verification is performed once for every distinct
    # selected deployment.  It guards both the event cost and the returned
    # solution without tripling the same check across budgets.
    selected = {r["solution"]: r for r in rows if r["feasible"] and r["solution"]}
    event_solutions = {
        deployment(e[3]): (e[3], e[2])
        for record in getattr(scheduler, "rounds", [])
        for e in record.events
    }
    checks = {}
    for key in selected:
        solution, recorded_cost = event_solutions.get(key, (final, None))
        check_result = independent_exact(instance, solution, cfg)
        check(check_result["feasible"], f"independent verification failed {job['iid']}")
        if recorded_cost is not None:
            check(
                abs(check_result["cost"] - recorded_cost) <= 1e-9,
                f"cost mismatch {job['iid']} {method}",
            )
        checks[key] = check_result

    pool_simulations = int(getattr(scheduler, "pool_simulations", 0))
    pool_cpu_seconds = float(getattr(scheduler, "pool_cpu_seconds", 0.0))
    total_cpu = float(getattr(scheduler, "cpu", scheduler.runtime))
    for row in rows:
        row.update(
            pool_simulations=pool_simulations,
            pool_cpu_seconds=pool_cpu_seconds,
            pool_cpu_share=(pool_cpu_seconds / total_cpu if total_cpu else 0.0),
        )
    return {
        "job": job,
        "rows": rows,
        "history": history,
        "job_cpu": float(job_cpu),
        "total_cpu": total_cpu,
        "total_wall": float(getattr(scheduler, "runtime", job_cpu)),
        "rounds": len(getattr(scheduler, "rounds", [])),
        "pool_simulations": pool_simulations,
        "pool_cpu_seconds": pool_cpu_seconds,
    }


def make_jobs(panel, methods, offsets):
    jobs = []
    for row in panel:
        for method in methods:
            for rep, offset in enumerate(offsets):
                jobs.append(dict(row, method=method, rep=rep, offset=offset))
    random.Random(2026).shuffle(jobs)
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--offsets", default=",".join(map(str, OFFSETS)))
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=str(OUT / "panel.jsonl"))
    args = parser.parse_args(argv)
    methods = tuple(x for x in args.methods.split(",") if x)
    offsets = tuple(int(x) for x in args.offsets.split(",") if x)
    check(set(methods) <= set(METHODS), methods)
    panel = read_panel()
    jobs = make_jobs(panel, methods, offsets)
    if args.limit is not None:
        jobs = jobs[: args.limit]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    check(not out_path.exists(), f"output already exists: {out_path}")

    records = []
    started = time.monotonic()
    with out_path.open("x", encoding="utf-8", newline="\n") as fh:
        with mp.Pool(max(1, args.workers)) as pool:
            for n, result in enumerate(pool.imap_unordered(one_job, jobs), 1):
                fh.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
                fh.flush()
                records.append(result)
                if n % 20 == 0 or n == 1:
                    print(n, round(time.monotonic() - started, 1), flush=True)
    info = {
        "jobs": len(jobs),
        "workers": args.workers,
        "threads": 1,
        "seed": 2026,
        "wall": time.monotonic() - started,
        "python": platform.python_version(),
        "methods": methods,
        "offsets": offsets,
        "config_hashes": {
            "v2": file_hash(V2_CONFIG),
            "v1.2": file_hash(V12_CONFIG),
        },
        "input_panel_hash": file_hash(SOURCE),
        "output": str(out_path.relative_to(ROOT)) if out_path.is_relative_to(ROOT) else str(out_path),
    }
    metadata = out_path.with_name(out_path.stem + "_execution.json")
    metadata.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

