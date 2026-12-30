"""Paired V3 component ablation, Task T development panel only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import sys
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]

from gcnalns.algorithms.alns import solver
from gcnalns.algorithms.rc_alns_v3 import RCALNSV3, V3Options, V3Round
from gcnalns.algorithms.rc_alns_v22 import SEED
from gcnalns.data.instance_builder import load_instance
from gcnalns.experiments.budget_panel import RATES
from gcnalns.utils.provenance import file_hash
from results.v2_dev import panel_run as pr
from results.v3_dev import run_t1 as initial
from results.v3_dev.analyze_t1 import inputs

METHODS = ("Full", "no_exact", "no_joint", "no_few", "no_feedback", "no_guide",
           "no_seed", "no_restart", "passive_only", "no_r1")
OFFSETS = (973, 974, 975)
FIELDS = ("quick", "estimated", "pooled", "positive", "penalized", "few", "violated",
          "joint", "promote", "joint_rejections", "inner_restarts", "r1_started",
          "pool_simulations", "steps")
ORIGINAL = "bffccb772f308c0012af482b5e3df1705f815db5"


def provenance(head="HEAD"):
    p = initial.provenance(head)
    original = initial.provenance(ORIGINAL)
    for key, ref in original["files"].items():
        pr.check(p["files"].get(key) == ref, f"changed T1 source {key}")
    return p


def make_jobs():
    allow = inputs()["full"]
    rows = pr.read_panel()
    pr.check(all(allow[r["iid"]] == r for r in rows), "unregistered panel")
    jobs = [dict(r, method=m, offset=o) for r in rows for m in METHODS for o in OFFSETS]
    pr.check(len(jobs) == len({(j["iid"], j["method"], j["offset"]) for j in jobs})
             == 7200, "job count or duplicate")
    random.Random(2026).shuffle(jobs)
    return jobs


def pilot_jobs(jobs):
    # Two per method plus the first six remaining jobs, in the same random order.
    quota = dict.fromkeys(METHODS, 0)
    selected = set()
    for index, j in enumerate(jobs):
        if quota[j["method"]] < 2:
            selected.add(index)
            quota[j["method"]] += 1
    for index in range(len(jobs)):
        if len(selected) == 26:
            break
        selected.add(index)
    pr.check(set(quota.values()) == {2} and len(selected) == 26, "pilot coverage")
    return [jobs[index] for index in sorted(selected)]


def configure(method):
    pr.check(method in METHODS, "unknown ablation")
    lite, cfg = initial.configs("main")
    flags = {}
    if method == "no_r1":
        for c in (cfg, lite):
            c.data["alns"]["r1"] = False
    elif method == "passive_only":
        flags["m_max"] = 1
    elif method != "Full":
        flags[method.removeprefix("no_")] = False
    return lite, cfg, V3Options(**flags)


def switches(cur, mode, options, method):
    search = mode == "search"
    pr.check(search == isinstance(cur, V3Round) and mode in ("search", SEED), "round type")
    o = cur.v3 if search else options
    pr.check(o == options and cur.cfg.get("recovery.model") == "f2"
             and cur.cfg.get("verifier_impl") == "v1.1" and cur.cfg.get("verifier_e1")
             and cur.m_max == o.m_max == cur.cfg.get("alns.m_max")
             and cur.r1_enabled == (method != "no_r1") == cur.cfg.get("alns.r1")
             and cur.restarts == (2 if o.restart else 0), "configuration drift")
    if search:
        pr.check(cur.v2_options.pool and cur.v2_options.k == 5, "pool configuration")
    else:
        pr.check(o.seed and o.m_max == 2, "unexpected fallback")
    return {**asdict(o), "seed": bool(o.seed and o.m_max > 1), "r1": cur.r1_enabled,
            "model": cur.cfg.get("recovery.model"), "inner_limit": cur.restarts}


def observe(cur, mode, options, method):
    """Wrap existing calls on this single round, never replace the algorithm or RNG."""
    flags = switches(cur, mode, options, method)
    c = dict.fromkeys(FIELDS, 0)
    post = cur._postprocess

    def counted_post(inst, sol):
        c["r1_started"] += 1
        return post(inst, sol)

    cur._postprocess = counted_post
    if mode == "search":
        choose, quick, pooled = cur._roulette, cur._quick_eval, cur.pooled
        # Each worker runs exactly one job at a time. Observe the estimator
        # actually invoked by ALNS._quick_eval and restore it on every exit.
        estimate = solver.estimate_rmax
        allowed = (["random", "criticality", "congested"] + ["few"]*options.few
                   + ["violated"]*options.guide,
                   ["insert", "min_cost"] + ["joint"]*options.joint
                   + ["promote"]*options.guide)
        last = [None, None]
        draws = 0

        def counted_choose(names, weights):
            nonlocal draws
            i = draws % 2
            if draws < 2:
                pr.check(names == allowed[i], "operator menu")
            last[i] = selected = choose(names, weights)
            draws += 1
            if selected in c:
                c[selected] += 1
            return selected

        def counted_quick(inst, sol, fac):
            c["quick"] += 1
            return quick(inst, sol, fac)

        def counted_estimate(*args, **kwargs):
            c["estimated"] += 1
            return estimate(*args, **kwargs)

        def counted_pool(inst, sol, sched, reff, fac):
            c["pooled"] += 1
            v, key = pooled(inst, sol, sched, reff, fac)
            if v > 1e-9:
                c["positive"] += 1
                if cur.v3.feedback:
                    c["penalized"] += 1
            return v, key

        cur._roulette, cur._quick_eval, cur.pooled = counted_choose, counted_quick, counted_pool
        solver.estimate_rmax = counted_estimate

    def finish():
        del cur._postprocess
        if mode == "search":
            solver.estimate_rmax = estimate
            del cur._roulette, cur._quick_eval, cur.pooled
            if hasattr(cur, "event_step"):
                c.update(steps=cur.event_step, inner_restarts=cur.inner_restarts,
                         joint_rejections=cur.joint_rejections, pool_simulations=cur.pool_simulations)
                pr.check(c["estimated"] == (0 if cur.v3.exact else c["quick"]), "estimator calls")
                # The observed loop draws both operators before reading its deadline.
                pr.check(draws in (2*c["steps"], 2*c["steps"]+2), "unpaired operator draws")
                if draws > 2*c["steps"]:
                    for name in last:
                        if name in c:
                            c[name] -= 1
        return dict(switches=flags, counters=c)
    return finish


class Observed(RCALNSV3):
    def __init__(self, lite, cfg, seed, options, method):
        super().__init__(lite, cfg, seed, options=options)
        self.method = method

    def _plan(self, instance):
        self.details = []
        for mode, cur in super()._plan(instance):
            finish = observe(cur, mode, self.v3, self.method)
            try:
                yield mode, cur
            finally:
                snapshot = finish()
                # A planned but unstarted round does not appear in the journal.
                if len(self.rounds) > len(self.details):
                    self.details.append(snapshot)


def one_job(job):
    lite, cfg, options = configure(job["method"])
    inst = load_instance(ROOT/job["path"], cfg)
    n = inst.workflow.num_tasks
    pr.check(inst.iid == job["iid"] and int(job["n"]) == n, "input identity")
    start = time.process_time()
    s = Observed(lite, cfg, job["offset"], options, job["method"])
    final = s.schedule(inst)
    pr.check(len(s.rounds) == len(s.details) > 0, "missing round data")
    events = [e for r in s.rounds for e in r.events]
    winner = initial.best(events, s.clock.limits[-1])
    pr.check(s.feasible == (winner is not None) and
             (not s.feasible or pr.deployment(final) == pr.deployment(winner[3])), "final event")
    deployments = {}
    rows = [initial.pick(events, c, limit, deployments)
            for c, limit in zip(RATES, s.clock.limits, strict=True)]
    rounds = [dict(k=r.k, seed=r.seed, mode=r.mode, start=r.start, end=r.end,
                   iterations=r.iterations, hits=r.hits, misses=r.misses, events=len(r.events),
                   r1=[r.r1_calls, r.r1_removed], **detail)
              for r, detail in zip(s.rounds, s.details, strict=True)]
    record = dict(job=job, n=n, model="f2", cpu=s.cpu, wall=s.runtime, history=initial.trace(events),
                  rows=rows, deployments=deployments, rounds=rounds, job_cpu=time.process_time()-start)
    # Reject a wrong switch, timing inconsistency or incomplete journal before
    # adding the job to the archive. Full slow replay follows after the run.
    from results.v3_dev.ablation.audit import controls, journal
    journal(record, controls(job["method"]))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--limit", type=int, choices=(26,))
    args = parser.parse_args()
    prov = provenance()
    jobs = make_jobs()
    if args.limit:
        jobs = pilot_jobs(jobs)
    directory = args.output.resolve()
    if directory.is_relative_to(ROOT) or args.workers <= 0:
        raise SystemExit("Use an empty directory outside the repository and positive workers")
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise SystemExit("Output not empty")
    path = directory/"panel.jsonl.gz"
    started = datetime.now(timezone.utc).isoformat()
    start, cpu = time.monotonic(), 0.
    print(f"{len(jobs)} ablation jobs on {args.workers} workers, HEAD {prov['head']}", flush=True)
    with gzip.open(path, "xt", encoding="utf8", newline="\n", compresslevel=6) as f:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for n, record in enumerate(pool.imap_unordered(one_job, jobs), 1):
                f.write(json.dumps(record, separators=(",", ":"), allow_nan=False)+"\n")
                f.flush()
                cpu += record["job_cpu"]
                if n % 50 == 0 or n == len(jobs):
                    print(f"{n}/{len(jobs)}   {cpu/3600:.3f} CPU h   {time.monotonic()-start:.1f} s",
                          flush=True)
    report = dict(jobs=n, workers=args.workers, model="f2", pilot=bool(args.limit),
                  job_cpu_hours=cpu/3600, wall_seconds=time.monotonic()-start,
                  started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                  python=platform.python_version(), methods=METHODS, offsets=OFFSETS,
                  rates=RATES, panel_sha256=file_hash(path), provenance=prov)
    pr.check(provenance() == prov, "code or protocol changed during run")
    with (directory/"execution.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
