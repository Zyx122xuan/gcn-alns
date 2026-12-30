"""Small development-only F4.2 pilot. Does not call any formal or ablation driver."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from gcnalns.utils.provenance import content_hash, file_hash, json_safe

TARGET = "train_Montage_small_high_r5_tight_draw1_real"
SEARCH = {"v31": "RC-ALNS-v3.1", "v3": "RC-ALNS-v3", "lfsearch": "Longest-First-Search+R1"}
RULES = {"r1": "BA-HEFT+R1", "cheap": "BA-HEFT-Cheap", "after": "BA-HEFT+R1-Cheap",
         "best3": "BA-HEFT-Best-of-Three", "lf": "Longest-First+R1"}
METHODS = {**SEARCH, **RULES}


def dump(path, data):
    body = json.dumps(json_safe(data), indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf8") as f:
        f.write(body + "\n")


def versions():
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in
            [*sorted((ROOT / "src/gcnalns").rglob("*.py")), ROOT / "config/dev/rc_alns_v2.yaml", Path(__file__)]}


def select():
    from gcnalns.config import load_f42_config
    from gcnalns.experiments.budget_panel import panel, RATES
    cases = sorted(panel(), key=lambda c: c["iid"])
    small = [x for x in cases if x["group"] == "small" and x["sla"] == "tight"
             and "_draw1_real" in x["iid"]]
    large = {}
    for x in cases:
        if x["group"] == "medium60" and "_high_tight_" in x["iid"]:
            large.setdefault(x["workflow"], x)
    other = [x for x in cases if x["iid"] in [TARGET.replace("tight", t) for t in ("loose","medium")]]
    assert len(small)==15 and len(large)==5 and len(other)==2 and TARGET in {x["iid"] for x in small}
    assert sorted(Counter(x["workflow"] for x in small).values()) == [3]*5
    inputs = {}
    for row in [*small, *large.values(), *other]:
        obj = json.loads(row["path"].read_bytes())
        assert obj["meta"]["role"] == "train"
        inputs[row["iid"]] = dict(path=row["path"].relative_to(ROOT).as_posix(), sha=row["sha"],
                n=row["n"], family=row["workflow"], sla=row["sla"], size=row["group"],
                load=obj["meta"]["load"], source=obj["meta"]["data_source"])
    jobs = []
    def add(iid, key, seed=970):
        jobs.append(dict(iid=iid, method=key, seed=seed))
    for key in SEARCH:
        for x in large.values():
            add(x["iid"],key)
    for seed in (970,971,972):
        for key in SEARCH:
            add(TARGET,key,seed)
    for x in [*small,*other]:
        if x["iid"] != TARGET:
            for key in SEARCH:
                add(x["iid"],key)
    for iid in [TARGET, *[k for k in inputs if k != TARGET]]:
        add(iid,"rules")
    return dict(inputs=inputs, jobs=jobs, methods=METHODS, rates=RATES, target=TARGET,
                python=platform.python_version(), config_hash=content_hash(load_f42_config().data),
                code=versions(), start=datetime.now(timezone.utc).isoformat())


def deployment(sol):
    return dict(placement=sol.placement, mode=sol.mode, order=sol.order)


def execute(plan, job, key):
    from gcnalns.config import load_f42_config
    from gcnalns.data.instance_builder import load_instance
    from gcnalns.data.links import get_factory
    from gcnalns.experiments.runner import make_scheduler, _schedule_one
    from gcnalns.core.cost import compute_cost
    from gcnalns.core.schedule_eval import compute_schedule
    from gcnalns.core.recovery import verify
    from gcnalns.algorithms.rc_alns_b_v12 import best_at
    name = METHODS[key]
    iid = job["iid"]
    desc = plan["inputs"][iid]
    path = ROOT / desc["path"]
    assert file_hash(path)==desc["sha"]
    cfg = load_f42_config()
    assert content_hash(cfg.data)==plan["config_hash"]
    inst = load_instance(path, cfg)
    assert inst.iid==iid and inst.meta["role"]=="train" and inst.meta["f4"]["revision"]=="4.2"
    assert inst.meta["f4"]["sla"]["tier"]==desc["sla"]
    solver = make_scheduler(name, cfg, seed=job["seed"])
    t = time.process_time()
    sol = _schedule_one(solver, inst)
    cpu = time.process_time()-t
    fac = get_factory(inst, cfg)
    # Complete two-sided reporting is independent of the timed trajectory.
    def audit(s):
        r = verify(inst, s, fac, cfg, feasibility_only=False)
        rec = dict(feasible=r.feasible, cmax=r.c_worst, delay=r.r_max, nominal=r.c_base,
                   backups=sum(s.mode.values()), objects=r.n_faults, events=r.events,
                   layout=content_hash(deployment(s)), cost=None)
        if r.feasible:
            sched = compute_schedule(inst, s, fac, cfg)
            bd = compute_cost(inst, s, sched, fac, cfg)
            rec.update(cost=bd.total, compute=bd.compute, comm=bd.comm, storage=bd.storage)
        return rec
    final = audit(sol)
    ok = bool(getattr(solver,"feasible",sol.meta.get("found_feasible",False)))
    assert final["feasible"] == ok, (iid, key, final, ok)
    row = dict(iid=iid, method=key, seed=job["seed"], name=name, n=inst.workflow.num_tasks,
               sla=inst.meta["f4"]["sla"], input_kind=inst.meta["f4"]["provenance"]["files"],
               final=final, solution=deployment(sol), meta=sol.meta, observed_cpu_s=cpu,
               cpu_s=getattr(solver,"cpu",cpu), wall_s=solver.runtime)
    if hasattr(solver,"clock"):
        row["limit"] = solver.clock.limits[-1]
        assert row["limit"] == desc["n"]*2.
    if key in RULES:
        stamp = sol.meta.get("ba_rules", sol.meta.get("longest_first",{}))
        assert stamp.get("cost")==final["cost"]
        return row
    limit = row["limit"]
    if key == "lfsearch":
        events = [(0,e) for e in solver.events]
    else:
        events = [(i,e) for i,r in enumerate(solver.rounds) for e in r.events]
        seed_event = solver.rounds[0].at(limit)
        if seed_event is not None:
            row["initial"] = audit(seed_event[3])
            assert row["initial"]["cost"] == seed_event[2]
            row["initial_solution"] = deployment(seed_event[3])
        row["iterations"] = sum(x <= limit for x in solver.iterations)
        row["rounds"] = [dict(index=i, mode=r.mode, start=r.start, end=r.end, steps=r.iterations,
                            hits=r.hits, misses=r.misses, records=len(r.events),
                            closed=r.final is not None and r.end<=limit, removed=r.r1_removed)
                         for i,r in enumerate(solver.rounds)]
        if key=="v31":
            assert sol.meta["v31"]["seed_cost"]==row.get("initial",{}).get("cost")
            assert sol.meta["v31"]["cost"]==final["cost"]
    assert all(e[0]<=limit for _,e in events)
    row["log"] = [dict(round=i, cpu=e[0], cost=e[2], step=e[4], backups=sum(e[3].mode.values()),
                   source=e[3].meta.get("v31_source"), layout=content_hash(deployment(e[3]))) for i,e in events]
    row["checkpoints"] = {}
    for rate in (.5,2.):
        cap = rate*desc["n"]
        eligible = [(i,e) for i,e in events if e[0]<=cap]
        if not eligible:
            row["checkpoints"][str(rate)]=None
            assert rate!=2. or not ok
            continue
        i,e = min(eligible,key=lambda pair:pair[1][2])
        report = final if rate==2. else audit(e[3])
        assert report["cost"]==e[2] and report["layout"]==content_hash(deployment(e[3]))
        row["checkpoints"][str(rate)] = dict(cpu=e[0], best_round=i, step=e[4], **report)
    return row


def jobfile(j):
    return HERE / "raw" / f"{j:03d}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--job", type=int)
    args = ap.parse_args()
    manifest = HERE / "manifest.json"
    if args.job is not None:
        plan = json.loads(manifest.read_text(encoding="utf8"))
        job = plan["jobs"][args.job]
        keys = list(RULES) if job["method"]=="rules" else [job["method"]]
        rows = [execute(plan,job,k) for k in keys]
        dump(jobfile(args.job), rows)
        return
    if manifest.exists():
        plan = json.loads(manifest.read_text(encoding="utf8"))
        assert plan["code"]==versions()
    else:
        plan = select()
        plan["workers"] = args.workers
        dump(manifest,plan)
    (HERE / "raw").mkdir(exist_ok=True)
    idx = [j for j in range(len(plan["jobs"])) if not jobfile(j).exists()]
    print("inputs",len(plan["inputs"]),"pending jobs",len(idx),"workers",args.workers,flush=True)
    # Each worker has its own process CPU clock. Alternate rules with short jobs.
    ordered = sorted(idx,key=lambda i: (i if i<24 else (24+2*(i-72) if i>=72 else 25+2*(i-24))))
    def one(j):
        p = subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--job",str(j)],
                           capture_output=True, cwd=ROOT)
        return j,p.returncode,p.stderr.decode(errors="replace")[-1400:]
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(one,j) for j in ordered]):
            j,rc,err = future.result()
            if rc:
                failures.append(j)
                print("error",j,err,flush=True)
            else:
                print("done",j,plan["jobs"][j],flush=True)
    assert not failures, failures
    assert plan["code"]==versions()
    print("complete",len(plan["jobs"]),flush=True)


if __name__ == "__main__":
    main()
