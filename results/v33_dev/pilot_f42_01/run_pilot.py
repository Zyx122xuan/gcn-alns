"""Matched F4.2 development pilot. One isolated process and one atomic file per run."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT / "results/v32_dev/pilot_f42_01"
MANIFEST = HERE / "manifest.json"
METHODS = {"v32": "RC-ALNS-v3.2", "v33": "RC-ALNS-v3.3",
           "v33_refresh": "RC-ALNS-v3.3 (refresh)"}
sys.path.insert(0, str(ROOT / "src"))

from gcnalns.config import load_f42_config
from gcnalns.utils.provenance import content_hash, file_hash, write_manifest


def versions():
    paths = [*sorted((ROOT / "src/gcnalns").rglob("*.py")), ROOT / "config/dev/rc_alns_v2.yaml",
             Path(__file__).resolve()]
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}


def scheduler(key, cfg, seed):
    if key == "v32":
        from gcnalns.algorithms.rc_alns_v32 import RCALNSV32
        return RCALNSV32(cfg, seed=seed)
    from gcnalns.algorithms.rc_alns_v33 import RCALNSV33, V33Options
    return RCALNSV33(cfg, seed=seed, options=V33Options(refresh=key == "v33_refresh"))


def select():
    old = json.loads((PRIOR / "manifest.json").read_bytes())
    with (PRIOR / "runs.csv").open(encoding="utf-8-sig", newline="") as f:
        ref = {r["iid"]: float(r["cost"]) for r in csv.DictReader(f)
               if r["method"] == METHODS["v32"] and r["seed"] == "970"
               and r["tier"] == "tight" and r["feasible"] == "True"}
    inputs = {i: d for i, d in old["inputs"].items() if i in ref}
    assert len(inputs) == len(ref) == 17
    assert sum(d["n"] == 100 for d in inputs.values()) == 5
    assert all(d["sla"] == "tight" and file_hash(ROOT / d["path"]) == d["sha"]
               for d in inputs.values())
    cfg = load_f42_config()
    assert old["config_hash"] == content_hash(cfg.data)
    jobs = [dict(iid=i, seed=seed, method=key)
            for i in sorted(inputs, key=lambda i: (-inputs[i]["n"], i))
            for seed in ((970, 973) if inputs[i]["n"] == 100 else (970,))
            for key in METHODS]
    assert len(jobs) == 66
    return dict(inputs=inputs, jobs=jobs, methods=METHODS, rates=old["rates"],
                previous_sha=file_hash(PRIOR / "manifest.json"), prior_runs_sha=file_hash(PRIOR / "runs.csv"),
                prior_v32_cost_970=ref, python=platform.python_version(), config_hash=old["config_hash"],
                options={k: asdict(scheduler(k, cfg, 970).policy) for k in METHODS}, code=versions())


def deployment(sol):
    return dict(placement=sol.placement, mode=sol.mode, order=sol.order)


def execute(plan, job):
    from gcnalns.core.cost import compute_cost
    from gcnalns.core.recovery import verify
    from gcnalns.core.schedule_eval import compute_schedule
    from gcnalns.data.instance_builder import load_instance, instance_to_dict
    from gcnalns.data.links import get_factory

    iid, key = job["iid"], job["method"]
    tag = "v32" if key == "v32" else "v33"
    desc = plan["inputs"][iid]
    cfg = load_f42_config()
    path = ROOT / desc["path"]
    assert file_hash(path) == desc["sha"] and content_hash(cfg.data) == plan["config_hash"]
    inst = load_instance(path, cfg)
    model = inst.meta["f4"]
    assert (inst.iid, inst.meta["role"], model["revision"], model["sla"]["tier"],
            inst.workflow.num_tasks) == (iid, "train", "4.2", "tight", desc["n"])
    fingerprint = content_hash(instance_to_dict(inst))
    solver = scheduler(key, cfg, job["seed"])
    start = time.process_time()
    sol = solver.schedule(inst)
    cpu = time.process_time() - start
    limit = solver.clock.limits[-1]
    assert limit == 2.0 * desc["n"]

    # Full two-sided replay and pricing outside the solver clock, using only the deployment.
    from gcnalns.core.model import Solution
    fac = get_factory(inst, cfg)

    def audit(snapshot):
        s = Solution(**deployment(snapshot))
        r = verify(inst, s, fac, cfg, feasibility_only=False)
        rec = dict(feasible=r.feasible, cmax=r.c_worst, delay=r.r_max, nominal=r.c_base,
                   backups=sum(s.mode.values()), objects=r.n_faults, events=r.events,
                   layout=content_hash(deployment(s)), cost=None)
        if r.feasible:
            price = compute_cost(inst, s, compute_schedule(inst, s, fac, cfg), fac, cfg)
            rec.update(cost=price.total, compute=price.compute, comm=price.comm, storage=price.storage)
        return rec

    final = audit(sol)
    report = sol.meta[tag]
    assert final["feasible"] == solver.feasible == sol.meta["found_feasible"]
    assert final["cost"] == report["cost"]
    row = dict(**job, name=METHODS[key], n=desc["n"], sla=model["sla"], f42_sha256=fingerprint,
               input_kind=model["provenance"]["files"], final=final, solution=deployment(sol),
               meta=sol.meta, observed_cpu_s=cpu, cpu_s=solver.cpu, wall_s=solver.runtime, limit=limit,
               iterations=sum(t <= limit for t in solver.iterations), log=[], rounds=[], checkpoints={})
    seed = solver.rounds[0].at(limit)
    if seed is not None:
        row.update(initial=audit(seed[3]), initial_solution=deployment(seed[3]))
        assert row["initial"]["cost"] == seed[2]
    assert report["seed_cost"] == row.get("initial", {}).get("cost")
    events = []
    for i, r in enumerate(solver.rounds):
        row["rounds"].append(dict(index=i, mode=r.mode, start=r.start, end=r.end, steps=r.iterations,
                                  hits=r.hits, misses=r.misses, records=len(r.events),
                                  closed=r.final is not None and r.end <= limit, removed=r.r1_removed))
        for t, _, cost, snapshot, step in r.events:
            assert 0 <= t <= limit
            events.append((i, t, cost, snapshot, step))
            row["log"].append(dict(round=i, cpu=t, cost=cost, step=step,
                                   backups=sum(snapshot.mode.values()), source=snapshot.meta.get(tag + "_source"),
                                   layout=content_hash(deployment(snapshot))))
    for rate in (.5, 2.):
        best = min((e for e in events if e[1] <= rate * desc["n"]), key=lambda e: e[2], default=None)
        if best is None:
            assert rate < 2. or not solver.feasible
            row["checkpoints"][str(rate)] = None
            continue
        i, t, cost, snapshot, step = best
        rec = final if rate == 2. else audit(snapshot)
        assert rec["cost"] == cost and rec["layout"] == content_hash(deployment(snapshot))
        row["checkpoints"][str(rate)] = dict(cpu=t, best_round=i, step=step, **rec)
        if rate == .5:
            row["quarter_solution"] = deployment(snapshot)
    return row


def jobfile(j):
    return HERE / "raw" / f"{j:03d}.json"


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable audit checks")
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--job", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.job is not None:
        plan = json.loads(MANIFEST.read_bytes())
        assert versions() == plan["code"] and not jobfile(args.job).exists()
        row = execute(plan, plan["jobs"][args.job])
        write_manifest([row], jobfile(args.job))
        return
    spec = select()
    if MANIFEST.exists():
        plan = json.loads(MANIFEST.read_bytes())
        assert all(plan[k] == v for k, v in spec.items()), "Pilot configuration changed"
    else:
        assert not any((HERE / "raw").glob("*.json")), "Missing manifest for existing runs"
        plan = dict(**spec, workers=args.workers, start=datetime.now(timezone.utc).isoformat())
        write_manifest(plan, MANIFEST)
    pending = []
    for j, job in enumerate(plan["jobs"]):
        if not jobfile(j).exists():
            pending.append(j)
            continue
        row, = json.loads(jobfile(j).read_bytes())
        assert all(row[k] == v for k, v in job.items()) and row["final"]["layout"] == content_hash(row["solution"])
    print("inputs", len(plan["inputs"]), "pending", len(pending), "workers", args.workers, flush=True)
    if args.plan_only:
        return

    def run(j):
        p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--job", str(j)],
                           capture_output=True, cwd=ROOT)
        return j, p.returncode, p.stderr.decode(errors="replace")[-1800:]

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for task in as_completed([pool.submit(run, j) for j in pending]):
            j, code, error = task.result()
            if code:
                failures.append(j)
                print("error", j, error, flush=True)
            else:
                print("done", j, plan["jobs"][j], flush=True)
    assert not failures, failures
    assert versions() == plan["code"]
    print("complete", len(plan["jobs"]), flush=True)


if __name__ == "__main__":
    main()
