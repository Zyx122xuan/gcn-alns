"""Task T1. Development panel only. Run after preregistration in a clean checkout."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gcnalns.algorithms.alns.pruning import R1Stats, prune_replicas
from gcnalns.algorithms.rc_alns_v22 import RCALNSV22
from gcnalns.algorithms.rc_alns_v3 import RCALNSV3
from gcnalns.config import load_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.recovery import verify
from gcnalns.core.recovery_ct import with_f2
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import RATES, Cutoff
from gcnalns.reproductions.ra_moma_f2 import RAMOMAF2
from gcnalns.utils.provenance import file_hash
from results.v2_dev import panel_run as pr

RA = {"RA-MOMA-F50": (50, 5), "RA-MOMA-F150": (150, 30)}
METHODS = ("V3", "V2.2-floor", *RA, "BA-HEFT")
MODELS = {"main": "f2", "cross": "first_start"}
OFFSETS = (970, 971, 972)
INPUTS = ("src/gcnalns", "results/v3_dev", "results/v2_dev/panel_run.py",
          "results/v23_dev/verify_v23.py", "results/v11_search_dev/panel.csv",
          "config/dev/rc_alns_v2.yaml", "config/frozen/rc_alns_v12_r3.yaml")


def make_jobs(phase):
    methods = METHODS if phase == "main" else METHODS[:2]
    jobs = [dict(row, method=m, offset=o)
            for row in pr.read_panel() for m in methods
            for o in (OFFSETS[:1] if m == "BA-HEFT" else OFFSETS)]
    pr.check(len(jobs) == len({(j["iid"], j["method"], j["offset"]) for j in jobs})
             == {"main": 3120, "cross": 1440}[phase], "job count or duplicate")
    random.Random(2026).shuffle(jobs)
    return jobs


def configs(phase):
    pair = pr._v2_config("V2-lite"), load_config(pr.V12_CONFIG)
    if phase == "main":
        pair = tuple(with_f2(cfg) for cfg in pair)
    for cfg in pair:
        pr.check(cfg.get("recovery.model", "first_start") == MODELS[phase] and
                 cfg.get("verifier_impl") == "v1.1" and cfg.get("alns.r1"), "wrong configuration")
    return pair


def best(events, limit):
    return min((e for e in events if e[0] <= limit), key=lambda e: e[2], default=None)


def trace(events):
    return [[e[0], e[2], pr.deployment(e[3])] for e in events]


def pick(events, c, limit, deployments, *, free=False):
    event = best(events, float("inf") if free else limit)
    row = dict(c=c, budget=limit, feasible=event is not None, cost=None)
    if event is not None:
        cpu, _, price, sol = event[:4]
        pr.check(bool(sol.order), "missing explicit execution order")
        key = pr.deployment(sol)
        deployments[key] = dict(placement=sol.placement, mode=sol.mode, order=sol.order)
        row.update(found_cpu=cpu, cost=price, solution=key, active=pr.active_count(sol))
    return row


class ExactTrials:
    """Isolated post-search R1. No future search state is visible to a branch."""
    def __init__(self, cfg, origin, limit, event):
        self.start = time.process_time()
        self.cfg, self.origin, self.limit = cfg, origin, limit
        self.pool, self.events = OrderedDict(), [event]
        self.verification_hits = self.verification_misses = 0

    def _full_eval(self, inst, sol, fac):
        if self.origin + (time.process_time()-self.start) >= self.limit:
            raise Cutoff
        self.verification_misses += 1
        sched = compute_schedule(inst, sol, fac, self.cfg)
        result = verify(inst, sol, fac, self.cfg, sched, feasibility_only=True, pool=self.pool)
        cost = (compute_cost(inst, sol, sched, fac, self.cfg, recovery_cost=result.recovery_cost).total
                if result.feasible else float("inf"))
        cpu = self.origin + (time.process_time()-self.start)
        if cpu > self.limit:
            raise Cutoff
        if cost < self.events[-1][2]:
            self.events.append((cpu, None, cost, sol.clone()))
        return result, cost


def branch(inst, cfg, events, limit, free):
    cut = limit if free else limit*0.9
    parent = best(events, cut)
    if parent is None:
        return [], dict(cpu=0., trials=0, complete=False)
    t = ExactTrials(cfg, cut, float("inf") if free else limit, parent)
    try:
        prune_replicas(t, inst, get_factory(inst, cfg), parent[3], parent[2], R1Stats())
        complete = True
    except Cutoff:
        complete = False
    return t.events, dict(cpu=time.process_time()-t.start, trials=t.verification_misses,
                          complete=complete)


def one_job(item):
    phase, job = item
    lite, cfg = configs(phase)
    inst = load_instance(ROOT / job["path"], cfg)
    n, m, o = inst.workflow.num_tasks, job["method"], job["offset"]
    pr.check(inst.iid == job["iid"] and n == int(job["n"]), "input identity")
    start = time.process_time()
    if m in RA:
        pop, intensify = RA[m]
        s = RAMOMAF2(cfg, o, pop_size=pop, intensify_size=intensify)
    elif m == "V3":
        s = RCALNSV3(lite, cfg, o)
    else:
        pr.check(m in ("BA-HEFT", "V2.2-floor"), "unknown method")
        s = RCALNSV22(lite, cfg, o, variant="floor", seed_only=m == "BA-HEFT")
    final = s.schedule(inst)
    limits = s.clock.limits
    data = dict(job=job, n=n, model=MODELS[phase], cpu=s.cpu, wall=s.runtime, deployments={})
    store = data["deployments"]
    if m in RA:
        events = s.events
        data.update(evaluations=s.evaluations, generation=s.generation)
    else:
        events = [e for r in s.rounds for e in r.events]
        data["rounds"] = [dict(k=r.k, mode=r.mode, seed=r.seed, start=r.start, end=r.end,
                               events=len(r.events), iterations=r.iterations, hits=r.hits,
                               misses=r.misses, r1=[r.r1_calls, r.r1_removed]) for r in s.rounds]
    data["history"] = trace(events)
    expected = best(events, limits[-1])
    pr.check(s.feasible == (expected is not None) and
             (not s.feasible or pr.deployment(final) == pr.deployment(expected[3])), "final event")
    cuts = list(zip(RATES, limits, strict=True))
    raw = events[:1] if m == "BA-HEFT" else events
    data["rows"] = [pick(raw, c, limit, store) for c, limit in cuts]
    if m == "BA-HEFT":
        data["r1_rows"] = [pick(events, c, limit, store) for c, limit in cuts]
    if m in RA:
        data.update(r1_rows=[], r1_history=[], r1_stats=[])
        for index, (c, limit) in enumerate(cuts+cuts[-1:]):
            free = index == len(cuts)
            branch_events, stats = branch(inst, cfg, events, limit, free)
            data["r1_history"].append(trace(branch_events))
            data["r1_stats"].append(stats)
            row = pick(branch_events, c, limit, store, free=free)
            if free:
                data["bonus_row"] = row
            else:
                data["r1_rows"].append(row)
    data["job_cpu"] = time.process_time()-start
    return data


def git(*args):
    return subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}", *args],
                                   cwd=ROOT, text=True).strip()


def provenance(head="HEAD"):
    if head == "HEAD" and git("status", "--porcelain"):
        raise SystemExit("working tree is not clean")
    sha = git("rev-parse", "--verify", "--end-of-options", head+"^{commit}")
    files = {}
    for line in git("ls-tree", "-r", sha, "--", *INPUTS).splitlines():
        attr, path = line.split("\t")
        if path.endswith((".py", ".md", ".yaml", ".csv", "seen.json")):
            files[path] = attr.split()[-1]
    return dict(head=sha, files=files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=MODELS, required=True)
    p.add_argument("--workers", type=int, default=26)
    p.add_argument("--limit", type=int, choices=(26,))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    prov = provenance()
    jobs = make_jobs(a.phase)[:a.limit]
    if a.output.resolve().is_relative_to(ROOT):
        raise SystemExit("Output must be outside the repository")
    a.output.mkdir(parents=True, exist_ok=True)
    if any(a.output.iterdir()):
        raise SystemExit("Use a new empty directory")
    path = a.output / "panel.jsonl.gz"
    started = datetime.now(timezone.utc).isoformat()
    start, cpu = time.monotonic(), 0.
    print(f"{a.phase} {len(jobs)} jobs on {a.workers} workers, HEAD {prov['head']}", flush=True)
    with gzip.open(path, "xt", encoding="utf8", newline="\n", compresslevel=6) as f:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for n, run in enumerate(pool.imap_unordered(one_job, [(a.phase,j) for j in jobs]), 1):
                f.write(json.dumps(run, separators=(",", ":"), allow_nan=False)+"\n")
                f.flush()
                cpu += run["job_cpu"]
                if n % 40 == 0 or n == len(jobs):
                    print(f"{n}/{len(jobs)}  {cpu/3600:.3f} CPU h  {time.monotonic()-start:.1f} s",
                          flush=True)
    report = dict(jobs=n, workers=a.workers, phase=a.phase, model=MODELS[a.phase],
                  pilot=bool(a.limit), job_cpu_hours=cpu/3600, wall_seconds=time.monotonic()-start,
                  started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                  python=platform.python_version(), panel_sha256=file_hash(path), provenance=prov)
    pr.check(prov == provenance(), "code or protocol changed during execution")
    with (a.output / "execution.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
