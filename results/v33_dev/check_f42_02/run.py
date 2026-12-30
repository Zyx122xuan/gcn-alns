"""Locked F4.2 three-arm check, one fresh interpreter per timed job."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = HERE.parent / "pilot_f42_01" / "manifest.json"
MANIFEST = HERE / "manifest.json"
METHODS = {"v32": "RC-ALNS-v3.2", "v33": "RC-ALNS-v3.3",
           "v33_noearly": "RC-ALNS-v3.3 (early_r1=False)"}
SEEDS = {"medium60": list(range(1101, 1111)), "small": list(range(1101, 1106))}
WORKERS = 30
sys.path.insert(0, str(ROOT / "src"))

from gcnalns.config import load_f42_config
from gcnalns.experiments.budget_panel import panel, RATES
from gcnalns.utils.provenance import content_hash, file_hash, json_safe, write_manifest


def versions():
    paths = [*sorted((ROOT / "src/gcnalns").rglob("*.py")), ROOT / "config/dev/rc_alns_v2.yaml",
             HERE / "run.py", HERE / "decide.py", HERE / "PLAN_ZH.md"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def scheduler(key, cfg, seed):
    assert key in METHODS
    if key == "v32":
        from gcnalns.algorithms.rc_alns_v32 import RCALNSV32
        return RCALNSV32(cfg, seed=seed)
    from gcnalns.algorithms.rc_alns_v33 import RCALNSV33, V33Options
    return RCALNSV33(cfg, seed=seed, options=V33Options(
        enabled=True, refresh=False, early_r1=key == "v33"))


def select():
    import numpy as np
    prior = json.loads(PRIOR.read_bytes())
    diagnostic = sorted(i for i, d in prior["inputs"].items() if d["size"] == "medium60")
    guard = sorted(i for i, d in prior["inputs"].items() if d["size"] == "small")
    assert len(diagnostic) == 5 and len(guard) == 12
    inputs = {}
    for c in panel():
        iid = c["iid"]
        if c["sla"] != "tight" or iid in diagnostic or (c["group"] == "small" and iid not in guard):
            continue
        meta = json.loads(c["path"].read_bytes())["meta"]
        assert meta["role"] == "train"
        inputs[iid] = dict(path=c["path"].relative_to(ROOT).as_posix(), sha=c["sha"], n=c["n"],
                           family=c["workflow"], size=c["group"], load=meta["load"],
                           window=meta["window"], sla=c["sla"])
    inputs = dict(sorted(inputs.items()))
    assert sorted(i for i, d in inputs.items() if d["size"] == "small") == guard
    assert all(inputs[i]["sha"] == prior["inputs"][i]["sha"] for i in guard)
    assert Counter(d["family"] for d in inputs.values() if d["size"] == "medium60") == {
        f: 3 for f in ("CyberShake", "Epigenomics", "LIGO", "Montage", "SIPHT")}
    assert len(inputs) == 27 and not set(inputs).intersection(diagnostic)
    cfg = load_f42_config()
    assert content_hash(cfg.data) == prior["config_hash"] and list(RATES) == prior["rates"]
    opts = {k: asdict(scheduler(k, cfg, 1101).policy) for k in METHODS}
    assert opts["v32"] == prior["options"]["v32"] and opts["v33"] == prior["options"]["v33"]
    assert opts["v33_noearly"] == dict(opts["v33"], early_r1=False)
    jobs = []
    rng = random.Random(20261231)
    for size, seeds in SEEDS.items():
        cases = [(i, s) for i, d in inputs.items() if d["size"] == size for s in seeds]
        rng.shuffle(cases)
        for i, s in cases:
            keys = list(METHODS)
            rng.shuffle(keys)
            jobs.extend(dict(iid=i, seed=s, method=k) for k in keys)
    total = sum(inputs[j["iid"]]["n"] * 2 for j in jobs)
    assert len(jobs) == 630 and total == 99720
    return dict(inputs=inputs, diagnostic_only=diagnostic, jobs=jobs, methods=METHODS, seeds=SEEDS,
                rates=list(RATES), previous_sha=file_hash(PRIOR), python=platform.python_version(),
                numpy=np.__version__, config_hash=content_hash(cfg.data), options=opts, code=versions(),
                workers=WORKERS, total_cpu_s=total, solver_commit="99da5addf05a97d18f2a9def2fba79d1e709f0cd")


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
    assert asdict(solver.policy) == plan["options"][key]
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

    final = audit(sol) if sol.placement else dict(feasible=False, cost=None, layout=None)
    report = sol.meta[tag]
    assert solver.feasible == sol.meta["found_feasible"]
    assert final["feasible"] == solver.feasible
    assert report["policy"] == plan["options"][key]
    assert all(not r.get("refresh_calls") for r in report["rounds"])
    if key == "v33_noearly":
        assert all(not r.get("early_r1_calls") for r in report["rounds"])
    assert final["cost"] == report["cost"]
    row = dict(**job, name=METHODS[key], n=desc["n"], sla=model["sla"], f42_sha256=fingerprint,
               input_kind=model["provenance"]["files"], final=final, solution=deployment(sol) if sol.placement else None,
               meta=sol.meta, observed_cpu_s=cpu, cpu_s=solver.cpu, wall_s=solver.runtime, limit=limit,
               iterations=sum(t <= limit for t in solver.iterations), log=[], rounds=[], checkpoints={})
    seed = solver.rounds[0].at(limit)
    if seed is not None:
        row.update(initial=audit(seed[3]), initial_solution=deployment(seed[3]))
        assert row["initial"]["cost"] == seed[2]
    assert report["seed_cost"] == row.get("initial", {}).get("cost")
    events = []
    for i, r in enumerate(solver.rounds):
        row["rounds"].append(dict(index=i, seed=r.seed, mode=r.mode, start=r.start, end=r.end, steps=r.iterations,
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
    return HERE / "raw" / f"{j:03d}.json.gz"


def read_job(j, plan):
    row, = json.loads(gzip.decompress(jobfile(j).read_bytes()))
    assert all(row[k] == v for k, v in plan["jobs"][j].items())
    assert row["plan_sha256"] == file_hash(MANIFEST)
    assert row["final"]["layout"] == (content_hash(row["solution"]) if row["solution"] else None)
    return row


def run_job(j, digest):
    assert file_hash(MANIFEST) == digest
    plan = json.loads(MANIFEST.read_bytes())
    assert 0 <= j < len(plan["jobs"]) and not jobfile(j).exists()
    assert plan["code"] == versions()
    row = execute(plan, plan["jobs"][j])
    row["plan_sha256"] = digest
    payload = json.dumps(json_safe([row]), ensure_ascii=False, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    path = jobfile(j)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(payload, compresslevel=5, mtime=0))
    assert not path.exists()
    tmp.rename(path)


def main():
    if not __debug__:
        raise RuntimeError("Do not use -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--job", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--digest", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.job is not None:
        return run_job(args.job, args.digest)
    spec = select()
    if args.freeze:
        assert not args.run and not MANIFEST.exists() and not (HERE / "raw").exists()
        spec["locked_utc"] = datetime.now(timezone.utc).isoformat()
        write_manifest(spec, MANIFEST)
    plan = json.loads(MANIFEST.read_bytes())
    assert all(plan[k] == v for k, v in spec.items())
    digest = file_hash(MANIFEST)
    pending = []
    for j in range(len(plan["jobs"])):
        if jobfile(j).exists():
            read_job(j, plan)
        else:
            pending.append(j)
    print("plan", digest, "jobs", len(plan["jobs"]), "pending", len(pending), flush=True)
    if not args.run or not pending:
        return
    (HERE / "raw").mkdir(exist_ok=True)
    def launch(j):
        proc = subprocess.run([sys.executable, "-B", str(HERE / "run.py"), "--job", str(j),
                               "--digest", digest], capture_output=True, cwd=ROOT)
        return j, proc.returncode, proc.stderr.decode(errors="replace")[-2400:]

    failures = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs = [pool.submit(launch, j) for j in pending]
        for task in as_completed(jobs):
            j, status, error = task.result()
            if status:
                failures.append(j)
                print("job error", j, error, flush=True)
            else:
                print("saved", j, datetime.now(timezone.utc).isoformat(), flush=True)
    assert not failures, failures
    assert versions() == plan["code"] and file_hash(MANIFEST) == digest
    print("complete", len(plan["jobs"]), flush=True)


if __name__ == "__main__":
    main()
