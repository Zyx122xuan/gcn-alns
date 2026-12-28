"""Task R: v2.2 candidates against backup-aware HEFT and the corrected RA-MOMA. Development inputs only.

python -B results/v22_dev/panel_run_v22.py --part main     --output <dir>   # 4,320 jobs
python -B results/v22_dev/panel_run_v22.py --part capacity --output <dir>   # 2,205 jobs
Add --limit 26 for a pilot. Each part writes <part>.jsonl.gz and <part>_execution.json.
"""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from gcnalns.algorithms.alns.pruning import R1Stats, prune_replicas
from gcnalns.algorithms.ra_repair import _ExactTrials, repair_scheduler
from gcnalns.algorithms.rc_alns_v21 import RCALNSV21
from gcnalns.algorithms.rc_alns_v22 import RCALNSV22
from gcnalns.config import load_config
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import RATES, Clock
from gcnalns.reproductions.ra_moma_faithful import RAMOMAFaithful
from results.v2_dev import panel_run as pr

V21, FLOOR, SEEDED, BA = "v2.1", "V2.2-floor", "V2.2-seeded", "BA-HEFT+R1"
F50, F150 = "RA-MOMA-F50", "RA-MOMA-F150"
REPAIRED = ("HEFT+RA+R1", "Reactive-Only+RA+R1")   # existing repaired list schedulers, few backups
OFFSETS = (930, 931, 932)
RHO = (4.0, 2.5, 1.6)
JOBS = dict(main=4320, capacity=2205)
FILES = ("src/gcnalns/algorithms/ba_heft.py", "src/gcnalns/algorithms/rc_alns_v22.py",
         "src/gcnalns/algorithms/rc_alns_v21.py", "src/gcnalns/algorithms/rc_alns_v2.py",
         "src/gcnalns/algorithms/rc_alns_b_v12.py", "src/gcnalns/reproductions/ra_moma_faithful.py",
         "config/dev/rc_alns_v2.yaml", "config/frozen/rc_alns_v12_r3.yaml",
         "results/v2_dev/panel_run.py", "results/v22_dev/panel_run_v22.py",
         "results/v22_dev/analyze_v22.py", "results/v22_dev/RULES_ZH.md",
         "results/v11_search_dev/panel.csv")


def make(method, offset):
    lite, base = pr._v2_config("V2-lite"), load_config(pr.V12_CONFIG)
    if method == V21:
        return RCALNSV21(lite, base, offset)
    if method in (FLOOR, SEEDED, BA):
        return RCALNSV22(lite, base, offset, variant="seeded" if method == SEEDED else "floor",
                         seed_only=method == BA)
    if method in REPAIRED:
        return Repaired(base, method)
    if method in (F50, F150):
        return RAMOMAFaithful(base, offset, **(dict(pop_size=50, intensify_size=5) if method == F50
                                               else dict(pop_size=150, intensify_size=30)))
    raise KeyError(method)


class Repaired:
    """One deterministic list schedule. It has no cutoff and counts at every budget."""

    def __init__(self, cfg, name):
        self.cfg, self.scheduler, self.events = cfg, repair_scheduler(name)(cfg), []

    def schedule(self, inst):
        self.clock = Clock(inst.workflow.num_tasks)
        sol = self.scheduler.schedule(inst)
        self.cpu, _ = self.clock.finish()
        x = pr.independent_exact(inst, sol, self.cfg)
        if x["feasible"]:
            self.events = [(0.0, 0.0, x["cost"], sol, 0)]


def limit_capacity(inst, rho):
    """Give the continuum round(rho * total demand) free cores, split in proportion to the
    original free cores (largest remainder). Every task needs one core. Speeds, links, prices,
    memory and deadlines stay as they are."""
    tasks, nodes = inst.workflow.tasks.values(), inst.continuum.nodes
    if any(t.resource != 1 for t in tasks):
        raise RuntimeError("unit demand expected")
    total, free = round(rho*len(tasks)), {k: n.res_cpu for k, n in nodes.items()}
    share = {k: total*v/sum(free.values()) for k, v in free.items()}
    slots = {k: int(v) for k, v in share.items()}
    for k in sorted(share, key=lambda k: (slots[k]-share[k], k))[:total-sum(slots.values())]:
        slots[k] += 1
    for k, n in nodes.items():
        n.cpu_cap = (slots[k]+1e-7)/(1.0-n.load)
    if sum(slots.values()) != total or any(int(n.res_cpu+1e-6) != slots[k] for k, n in nodes.items()):
        raise RuntimeError("capacity")


def one_job(job):
    cfg = load_config(pr.V12_CONFIG)
    inst = load_instance(ROOT/job["path"], cfg)
    if job["rho"] is not None:
        limit_capacity(inst, job["rho"])
    begin = time.process_time()
    s = make(job["method"], job["offset"])
    s.schedule(inst)
    rounds = getattr(s, "rounds", None)
    events = ([(e, r.k, r.mode) for r in rounds for e in r.events] if rounds is not None
              else [(e, None, None) for e in s.events])
    rows, checked = [], {}
    for c, limit in zip(RATES, s.clock.limits):
        # A method that stops by itself is available at a budget only if it finished within it.
        best = min((x for x in events if x[0][0] <= limit), key=lambda x: x[0][2], default=None)
        row = dict(c=c, budget=limit, cpu=s.clock.times[limit][0], feasible=best is not None, cost=None)
        if best:
            e, k, mode = best
            key = pr.deployment(e[3])
            if key not in checked:
                x = pr.independent_exact(inst, e[3], cfg)
                pr.check(x["feasible"] and abs(x["cost"]-e[2]) <= 1e-9, f"final check {job}")
                checked[key] = x
            x = checked[key]
            row.update(cost=e[2], found_cpu=e[0], round=k, mode=mode, solution=key,
                       active=pr.active_count(e[3]), c_base=x["c_base"], r_max=x["r_max"], r_eff=x["r_eff"])
        rows.append(row)
    out = dict(job=job, n=inst.workflow.num_tasks, rows=rows, cpu=s.cpu,
               history=[dict(k=r.k, mode=r.mode, start=r.start, end=r.end, iterations=r.iterations,
                             r1=[r.r1_calls, r.r1_removed],
                             events=[[e[0], e[2], pr.active_count(e[3])] for e in r.events])
                        for r in rounds or []])
    if job["method"] in (F50, F150):
        out.update(evaluations=s.evaluations, generation=s.generation)
        if s.events:   # R1 on the final incumbent, outside the budget: an advantage for the baseline
            t, e = time.process_time(), s.events[-1]
            sol, cost = prune_replicas(_ExactTrials(cfg), inst, get_factory(inst, cfg), e[3], e[2], R1Stats())
            x = pr.independent_exact(inst, sol, cfg)
            pr.check(x["feasible"] and abs(x["cost"]-cost) <= 1e-9, f"R1 check {job}")
            out.update(r1_cost=cost, r1_cpu=time.process_time()-t, r1_active=pr.active_count(sol))
    out["job_cpu"] = time.process_time()-begin
    return out


def make_jobs(panel, part):
    jobs = []
    if part == "main":
        for r in panel:
            jobs += [dict(r, method=m, offset=o, rho=None) for m in (V21, FLOOR, SEEDED, F50, F150) for o in OFFSETS]
            jobs += [dict(r, method=m, offset=OFFSETS[0], rho=None) for m in (BA, *REPAIRED)]
    else:
        strata = defaultdict(list)
        for r in sorted(panel, key=lambda r: r["iid"]):
            if r["group"] == "small":
                strata[r["workflow"], r["sla"]].append(r)
        rng = random.Random(2026)
        chosen = [r for r in panel if r["group"] == "medium60"]
        for key in sorted(strata):
            chosen += rng.sample(strata[key], 3)
        jobs = [dict(r, method=m, offset=OFFSETS[0], rho=x) for r in chosen for x in RHO
                for m in (V21, FLOOR, SEEDED, F50, BA, *REPAIRED)]
    random.Random(2026).shuffle(jobs)
    return jobs


def git(*a):
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=tuple(JOBS), required=True)
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if git("status", "--porcelain"):
        raise SystemExit("working tree is not clean")
    prov = dict(head=git("rev-parse", "HEAD"), files={p: git("rev-parse", "HEAD:"+p) for p in FILES})
    jobs = make_jobs(pr.read_panel(), a.part)
    if len(jobs) != JOBS[a.part]:
        raise SystemExit(f"job count {len(jobs)}")
    jobs = jobs[:a.limit] if a.limit else jobs
    a.output.mkdir(parents=True, exist_ok=True)
    name = a.part+("_pilot" if a.limit else "")
    start, cpu = time.monotonic(), 0.
    with gzip.open(a.output/(name+".jsonl.gz"), "xt", encoding="utf8", newline="\n", compresslevel=6) as f:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for n, r in enumerate(pool.imap_unordered(one_job, jobs), 1):
                f.write(json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n")
                f.flush()
                cpu += r["job_cpu"]
                if n % 20 == 0 or n == len(jobs):
                    print(n, len(jobs), round(time.monotonic()-start), flush=True)
    info = dict(part=a.part, jobs=len(jobs), workers=a.workers, job_cpu_hours=cpu/3600,
                wall_seconds=time.monotonic()-start, python=platform.python_version(), provenance=prov)
    (a.output/(name+"_execution.json")).write_text(json.dumps(info, indent=1)+"\n", encoding="utf8", newline="\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
