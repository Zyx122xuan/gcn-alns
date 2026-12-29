"""Task S. Run V2.2-floor and V2.3 under the same development protocol."""
import argparse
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

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gcnalns.algorithms.rc_alns_v22 import RCALNSV22
from gcnalns.algorithms.rc_alns_v23 import RCALNSV23, ReviewState, best_at
from gcnalns.config import load_config
from gcnalns.data.instance_builder import load_instance
from gcnalns.experiments.budget_panel import RATES
from gcnalns.utils.provenance import file_hash
from results.v2_dev import panel_run as pr
from results.v23_dev.verify_v23 import verify_final

METHODS = {"V2.2-floor": RCALNSV22, "V2.3": RCALNSV23}
OFFSETS = (960, 961, 962)
INPUTS = ("src/gcnalns", "results/v23_dev", "results/v2_dev/panel_run.py",
          "results/v11_search_dev/panel.csv", "config/dev/rc_alns_v2.yaml",
          "config/frozen/rc_alns_v12_r3.yaml")


def make_jobs():
    jobs = [dict(r, method=m, offset=o, rho=None)
            for r in pr.read_panel() for m in METHODS for o in OFFSETS]
    pr.check(len(jobs) == len({(j["method"], j["iid"], j["offset"]) for j in jobs}) == 1440,
             "job count or duplicate key")
    random.Random(2026).shuffle(jobs)
    return jobs


def record_job(job, inst, cfg, scheduler, begin):
    s = scheduler
    final = s.schedule(inst)
    state = getattr(s, "review", ReviewState())
    rows, checked, deployments = [], {}, {}
    for c, limit in zip(RATES, s.clock.limits, strict=True):
        best = best_at(s.rounds, state.winners, limit)
        row = dict(c=c, budget=limit, cpu=s.clock.times[limit][0], feasible=best is not None, cost=None)
        if best:
            cpu, price, k, mode, sol = best
            key = pr.deployment(sol)
            if key not in checked:
                # Use both the search configuration and the unaccelerated reference.
                metrics = verify_final(inst, sol, cfg)
                x = pr.independent_exact(inst, sol, cfg)
                pr.check(x["feasible"] and all(abs(x[m]-v) <= 1e-9 for m, v in metrics.items()),
                         f"reference discrepancy {job}")
                pr.check(sol.order is not None, "missing node order")
                checked[key] = metrics
                deployments[key] = dict(placement=sol.placement, mode=sol.mode, order=sol.order)
            x = checked[key]
            pr.check(abs(price-x["cost"]) <= 1e-9, f"incumbent price {job}")
            row.update(cost=price, found_cpu=cpu, round=k, mode=mode, solution=key,
                       active=pr.active_count(sol), c_base=x["c_base"], r_max=x["r_max"], r_eff=x["r_eff"])
        rows.append(row)
    pr.check(s.feasible == rows[-1]["feasible"] and
             (not s.feasible or pr.deployment(final) == rows[-1]["solution"]), "returned solution")
    history = [dict(k=r.k, mode=r.mode, seed=r.seed, start=r.start, end=r.end,
                    iterations=r.iterations, r1=[r.r1_calls, r.r1_removed],
                    events=[[e[0], e[2], pr.active_count(e[3])] for e in r.events])
               for r in s.rounds]
    return dict(job=job, n=inst.workflow.num_tasks, rows=rows, cpu=s.cpu, history=history,
                reviews=[detail for detail, _ in state.winners], deployments=deployments,
                diagnostics=state.counters(sum(r.iterations for r in s.rounds)),
                job_cpu=time.process_time()-begin)


def one_job(job):
    cfg = load_config(pr.V12_CONFIG)
    inst = load_instance(ROOT / job["path"], cfg)
    begin = time.process_time()
    scheduler = METHODS[job["method"]](pr._v2_config("V2-lite"), cfg, job["offset"])
    return record_job(job, inst, cfg, scheduler, begin)


def git(*args):
    return subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}", *args],
                                   cwd=ROOT, text=True).strip()


def provenance():
    if git("status", "--porcelain"):
        raise SystemExit("working tree is not clean")
    files = {}
    for line in git("ls-tree", "-r", "HEAD", "--", *INPUTS).splitlines():
        attr, path = line.split("\t")
        if path.endswith((".py", ".md", ".yaml", ".csv")):
            files[path] = attr.split()[-1]
    return dict(head=git("rev-parse", "HEAD"), files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=(26,))
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prov = provenance()
    jobs = make_jobs()[:args.limit]
    name = "pilot" if args.limit else "panel"
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) or args.output.resolve().is_relative_to(ROOT):
        raise SystemExit("Use an empty directory outside the repository")
    path = args.output / (name + ".jsonl.gz")
    started = datetime.now(timezone.utc).isoformat()
    start, cpu = time.monotonic(), 0.0
    print(f"Starting {len(jobs)} jobs on {args.workers} workers, HEAD {prov['head']}", flush=True)
    with gzip.open(path, "xt", encoding="utf8", newline="\n", compresslevel=6) as f:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for n, record in enumerate(pool.imap_unordered(one_job, jobs), 1):
                f.write(json.dumps(record, separators=(",", ":"), allow_nan=False)+"\n")
                f.flush()
                cpu += record["job_cpu"]
                if n % 20 == 0 or n == len(jobs):
                    print(f"{n}/{len(jobs)}  {cpu/3600:.3f} CPU h  {time.monotonic()-start:.1f} s",
                          flush=True)
    execution = dict(jobs=n, workers=args.workers, job_cpu_hours=cpu/3600,
                     wall_seconds=time.monotonic()-start, started_utc=started,
                     finished_utc=datetime.now(timezone.utc).isoformat(),
                     python=platform.python_version(), methods=list(METHODS),
                     offsets=OFFSETS, rates=RATES, panel_sha256=file_hash(path),
                     provenance=prov)
    pr.check(prov == provenance(), "code or protocol changed during execution")
    with (args.output / (name + "_execution.json")).open("x", encoding="utf8", newline="\n") as f:
        json.dump(execution, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
