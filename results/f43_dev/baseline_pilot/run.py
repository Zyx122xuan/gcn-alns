"""Task U development pilot. Without --run, validate the plan without solving."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

THREADS = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for var in THREADS:
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MANIFEST = HERE / "manifest.json"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.algorithms.ba_rules_f42 import BAHeftBestOfThree, BAHeftR1
from gcnalns.algorithms.longest_first import LongestFirst
from gcnalns.algorithms.longest_first_search import LongestFirstSearch
from gcnalns.algorithms.rc_alns_v33 import RCALNSV33, V33Options
from gcnalns.config import load_f43_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.recovery_ct import valid_structure
from gcnalns.core.recovery_f4 import verify_f4
from gcnalns.core.schedule_eval import check_resource_feasibility, compute_schedule
from gcnalns.data.capacity import DEV_INPUTS, DEV_TRACE
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import RATES, panel
from gcnalns.reproductions.ra_moma_f2 import RAMOMAF2
from gcnalns.utils.provenance import config_hash, content_hash, file_hash, json_safe
from results.v3_dev.run_t1 import branch

SEEDS = (1201, 1202)
SHUFFLE = 20261231
RA = {"RA-MOMA-F50": (50, 5), "RA-MOMA-F150": (150, 30)}
SEARCH = ("V3.3", *RA, LongestFirstSearch.name)
CONSTRUCT = {cls.name: cls for cls in (LongestFirst, BAHeftR1, BAHeftBestOfThree)}
FIXED = (*CONSTRUCT, "BA-HEFT", "HEFT")


def select():
    inputs = {}
    seen = set()
    for case in sorted(panel(), key=lambda c: c["iid"]):
        size, family, tier = case["group"], case["workflow"], case["sla"]
        cell = size, family, tier
        iid, path = case["iid"], case["path"]
        meta = json.loads(path.read_bytes())["meta"]
        assert meta["role"] == "train"
        if size == "small":
            if meta["load"] != "medium" or "_draw1_" not in iid:
                continue
            assert cell not in seen
        elif cell in seen:
            continue
        seen.add(cell)
        inputs[iid] = dict(size=size, family=family, n=case["n"], sla=tier,
                           load=meta["load"], sha=case["sha"], path=path.relative_to(ROOT).as_posix())
    assert seen == {(s, f, t) for s in ("small", "medium60")
                    for f in ("CyberShake", "Epigenomics", "LIGO", "Montage", "SIPHT")
                    for t in ("tight", "medium", "loose")}
    rules = (HERE / "RULES_ZH.md").read_text(encoding="utf8")
    assert all(rules.count(i) == 1 for i in inputs)
    return inputs


def versions():
    files = [*sorted((ROOT / "src/gcnalns").rglob("*.py")), ROOT / "config/dev/rc_alns_v2.yaml",
             ROOT / "results/v3_dev/run_t1.py", ROOT / "results/v2_dev/panel_run.py",
             DEV_INPUTS, HERE / "RULES_ZH.md", HERE / "run.py"]
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(
              p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}
    hashes[DEV_TRACE.relative_to(ROOT).as_posix()] = file_hash(DEV_TRACE)
    return hashes


def make_plan():
    cfg = load_f43_config()
    assert cfg.get("f4.external_retry") == "file" and cfg.get("f4.revision") == "4.2"
    assert RATES[-1] == 2.
    inputs = select()
    jobs = [dict(iid=iid, method=method, seed=seed) for iid in inputs
            for method in (*SEARCH, *FIXED) for seed in (SEEDS if method in SEARCH else (None,))]
    random.Random(SHUFFLE).shuffle(jobs)
    assert len(jobs) == 390 and sum(j["method"] in RA for j in jobs) == 120
    tasks = Counter()
    for j in jobs:
        n = inputs[j["iid"]]["n"]
        tasks["search" if j["method"] in SEARCH else "deterministic"] += n
        if j["method"] in RA:
            tasks["r1_branch"] += n
    budgets = {k: v / 5 if k == "r1_branch" else v * 2 for k, v in tasks.items()}
    assert budgets["search"] == 30624 and sum(budgets.values()) < 20 * 3600
    return json_safe(dict(inputs=inputs, jobs=jobs, seeds=SEEDS, shuffle=SHUFFLE,
                          ra=RA, v33=asdict(V33Options()), external_retry="file",
                          config_hash=config_hash(cfg), code=versions(), budgets_cpu_s=budgets,
                          python=platform.python_version(), numpy=np.__version__,
                          threads={v: os.environ[v] for v in THREADS}))


class ObservedRA(RAMOMAF2):
    """Record results of the inherited operators, without extra objective calls."""

    def schedule(self, instance):
        self.eval_log, self.gen_log = [], []
        self.survivors = 0
        return super().schedule(instance)

    def _objectives(self, sol):
        start = time.process_time()
        result = super()._objectives(sol)
        end = time.process_time()
        # A structural/capacity rejection in verify_f4 always sets r_max to inf.
        # A real recovery failure can do so too. Classify it separately.
        invalid = not math.isfinite(result[0][2]) and (
            not valid_structure(self.instance, sol, self.cfg)
            or not check_resource_feasibility(self.instance, sol))
        self.eval_log.append((end - self.clock.start, end - start, int(invalid), int(result[1])))
        return result

    def _environmental_select(self, pop, evals):
        chosen = super()._environmental_select(pop, evals)
        # The driver keeps original evaluation tuples. Count surviving children,
        # even if they have the same cost or genotype as a parent.
        previous = {id(ev) for ev in evals[:self.pop_size]}
        self.survivors = sum(id(ev) not in previous for ev in chosen[1])
        return chosen

    def _pick_incumbent(self, pop, evals, gen, *args, **kwargs):
        chosen = super()._pick_incumbent(pop, evals, gen, *args, **kwargs)
        self.gen_log.append(dict(generation=gen, cpu=time.process_time() - self.clock.start,
                                 evaluations=self.evaluations, feasible=sum(int(e[1]) for e in evals),
                                 new_survivors=self.survivors))
        return chosen

    def stats(self, limit):
        records = [r for r in self.eval_log if r[0] <= limit]
        generations = [g for g in self.gen_log if g["cpu"] <= limit]
        initial = records[:self.pop_size]
        cpu = math.fsum(r[1] for r in records)
        return dict(pop_size=self.pop_size, intensify_size=self.ls,
                    initial_evaluations=len(initial), initial_feasible=any(r[3] for r in initial),
                    initial_complete=len(initial) == self.pop_size,
                    generation=generations[-1]["generation"] if generations else 0,
                    evaluations=len(records), invalid=sum(r[2] for r in records),
                    eval_cpu_s=cpu, eval_mean_cpu_s=cpu / len(records) if records else None,
                    new_survivors=sum(g["new_survivors"] for g in generations))


def deployment(sol):
    if sol is None or not sol.placement:
        return None
    return dict(placement=sol.placement, mode=sol.mode, order=sol.order)


def event(e, **extra):
    cpu, _, price, sol, *step = e
    return dict(cpu=cpu, cost=price, step=step[0] if step else None,
                layout=content_hash(deployment(sol)), backups=sum(sol.mode.values()), **extra)


def result(base, sol, cpu, iterations, cost, log, *, timed_out=False, **extra):
    data = deployment(sol)
    ok = cost is not None and not timed_out
    if ok:
        assert data and math.isfinite(cost) and all(0 <= e["cpu"] <= base["limit"] for e in log)
    return dict(**base, cpu_s=cpu, iterations=iterations, timed_out=timed_out,
                feasible=ok, cost=cost if ok else None, solution=data,
                layout=content_hash(data) if data else None, log=log,
                meta=sol.meta if sol else {}, **extra)


def ra_rows(base, inst, cfg):
    name, limit = base["method"], base["limit"]
    pop, intensify = RA[name]
    solver = ObservedRA(cfg, seed=base["seed"], pop_size=pop, intensify_size=intensify)
    sol = solver.schedule(inst)
    events = solver.events
    assert solver.clock.limits[-1] == limit and len(solver.eval_log) == solver.evaluations
    assert deployment(sol) == (deployment(events[-1][3]) if events else None)
    raw = solver.stats(limit)
    first = result(base, sol, solver.cpu, raw["generation"], events[-1][2] if events else None,
                   [event(e, stage="search") for e in events], ra=raw,
                   eval_log=solver.eval_log, gen_log=solver.gen_log)

    # Task T1's isolated branch, never its uncapped bonus row. It starts from
    # the last eligible incumbent at 90% and has no access to the later state.
    cut = limit * .9
    pruned, stats = branch(inst, cfg, events, limit, False)
    prefix = [e for e in events if e[0] <= cut]
    assert bool(prefix) == bool(pruned) and (not pruned or pruned[0] is prefix[-1])
    log = [event(e, stage="search") for e in prefix] + [event(e, stage="r1") for e in pruned[1:]]
    info = solver.stats(cut)
    second = result(dict(base, method=name + "+R1"), pruned[-1][3] if pruned else None,
                    min(cut, solver.cpu) + stats["cpu"], info["generation"],
                    pruned[-1][2] if pruned else None, log, ra=info, r1_stats=stats,
                    search_limit=cut)
    return [first, second]


def search_row(base, inst, cfg):
    seed = base["seed"]
    if base["method"] == "V3.3":
        solver = RCALNSV33(cfg, seed, options=V33Options())
        sol = solver.schedule(inst)
        info = sol.meta["v33"]
        assert info["policy"] == asdict(V33Options())
        iterations = info["search_iterations"]
        log = [event(e, round=i, stage=e[3].meta.get("v33_source"))
               for i, r in enumerate(solver.rounds) for e in r.events]
    else:
        assert base["method"] == LongestFirstSearch.name
        solver = LongestFirstSearch(cfg, seed)
        sol = solver.schedule(inst)
        info = sol.meta["longest_first_search"]
        iterations = info["layouts"]
        log = [event(e, stage="layout") for e in solver.events]
    assert solver.clock.limits[-1] == base["limit"] and solver.feasible == bool(log)
    return result(base, sol, solver.cpu, iterations, info["cost"], log)


def fixed_row(base, inst, cfg):
    method = base["method"]
    start = time.process_time()
    if method in CONSTRUCT:
        sol = CONSTRUCT[method](cfg).schedule(inst)
        info = sol.meta["longest_first" if method == LongestFirst.name else "ba_rules"]
        price = info["cost"]
        iterations = info["checks"]
    else:
        assert method in ("HEFT", "BA-HEFT")
        sol = ba_heft(inst, cfg, backup=method == "BA-HEFT")
        fac = get_factory(inst, cfg)
        ok = verify_f4(inst, sol, fac, cfg, feasibility_only=True).feasible
        price = compute_cost(inst, sol, compute_schedule(inst, sol, fac, cfg), fac, cfg).total if ok else None
        iterations = 1
        info = dict(backup=method == "BA-HEFT")
    cpu = time.process_time() - start
    late = cpu > base["limit"] or info.get("timed_out", False)
    log = [dict(cpu=cpu, cost=price, stage="return", layout=content_hash(deployment(sol)))]
    return result(base, sol, cpu, iterations, price, log, timed_out=late)


def jobfile(j):
    return HERE / "raw" / f"{j:03d}.json.gz"


def read_job(j, plan, digest):
    item = json.loads(gzip.decompress(jobfile(j).read_bytes()))
    job = plan["jobs"][j]
    assert item["job"] == job and item["plan_sha256"] == digest
    assert len(item["rows"]) == 1 + (job["method"] in RA)
    for k, row in enumerate(item["rows"]):
        assert row["iid"] == job["iid"] and row["seed"] == job["seed"]
        assert row["method"] == job["method"] + ("+R1" if k else "")
        assert row["external_retry"] == "file"
        assert row["layout"] == (content_hash(row["solution"]) if row["solution"] else None)
    return item


def execute(args):
    j, digest = args
    assert file_hash(MANIFEST) == digest and not jobfile(j).exists()
    plan = json.loads(MANIFEST.read_bytes())
    assert versions() == plan["code"]
    job = plan["jobs"][j]
    desc = plan["inputs"][job["iid"]]
    cfg = load_f43_config()
    path = ROOT / desc["path"]
    assert config_hash(cfg) == plan["config_hash"] and file_hash(path) == desc["sha"]
    # Limit the loader to the checked-in development utilization records.
    # Neither this machine's path nor a loader override enters the solver config.
    loader = load_f43_config()
    loader["resources"]["trace_path"] = DEV_TRACE
    inst = load_instance(path, loader)
    assert config_hash(cfg) == plan["config_hash"]
    assert (inst.iid, inst.meta["role"], inst.workflow.num_tasks, inst.meta["f4"]["sla"]["tier"]) == (
        job["iid"], "train", desc["n"], desc["sla"])
    base = dict(**job, size=desc["size"], family=desc["family"], sla=desc["sla"], n=desc["n"],
                external_retry=cfg.get("f4.external_retry"), limit=2. * desc["n"])
    cpu, wall = time.process_time(), time.monotonic()
    if job["method"] in RA:
        rows = ra_rows(base, inst, cfg)
    elif job["method"] in SEARCH:
        rows = [search_row(base, inst, cfg)]
    else:
        rows = [fixed_row(base, inst, cfg)]
    item = dict(job=job, plan_sha256=digest, job_cpu_s=time.process_time() - cpu,
                job_wall_s=time.monotonic() - wall, rows=rows)
    data = json.dumps(json_safe(item), separators=(",", ":"), allow_nan=False).encode("utf8")
    path = jobfile(j)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(data, compresslevel=5, mtime=0))
    assert not path.exists()
    tmp.rename(path)
    return j, item["job_cpu_s"]


def git(*args):
    return subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}", *args],
                                   cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=29, choices=range(1, 30))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    spec = make_plan()
    print(f'{len(spec["inputs"])} inputs, {len(spec["jobs"])} jobs, budgets {spec["budgets_cpu_s"]}',
          flush=True)
    if not args.run:
        return
    if git("status", "--porcelain", "--", *spec["code"]):
        raise SystemExit("Commit the F4.3 inputs, implementation, driver and rules before running.")
    if not MANIFEST.exists():
        assert not (HERE / "raw").exists()
        plan = dict(spec, commit=git("rev-parse", "HEAD"), workers=args.workers,
                    started_utc=datetime.now(timezone.utc).isoformat())
        with MANIFEST.open("x", encoding="utf8", newline="\n") as f:
            json.dump(plan, f, indent=2, allow_nan=False)
            f.write("\n")
    digest = file_hash(MANIFEST)
    plan = json.loads(MANIFEST.read_bytes())
    assert plan["workers"] == args.workers and all(plan[k] == v for k, v in spec.items())
    (HERE / "raw").mkdir(exist_ok=True)
    pending, cpu = [], 0.
    for j in range(len(plan["jobs"])):
        if jobfile(j).exists():
            cpu += read_job(j, plan, digest)["job_cpu_s"]
        else:
            pending.append((j, digest))
    total = len(plan["jobs"])
    print(f"{len(pending)} pending, workers {args.workers}, manifest {digest}", flush=True)
    if pending:
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            for n, (j, used) in enumerate(pool.imap_unordered(execute, pending), total-len(pending)+1):
                cpu += used
                print(f"{n}/{total} saved {j:03d}, {cpu/3600:.3f} CPU h", flush=True)
    assert versions() == plan["code"] and file_hash(MANIFEST) == digest
    print(f"complete {total} jobs, {cpu / 3600:.3f} CPU h", flush=True)


if __name__ == "__main__":
    main()
