"""Task W. Plan only by default. No formal job without a committed registration."""
from __future__ import annotations

import argparse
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
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

# This module sets all seven numerical thread counts before importing numpy.
from results.f43_dev.baseline_pilot import run as u
from results.f43_formal.ablations import METHODS, scheduler
from gcnalns.algorithms.longest_first import _Trials
from gcnalns.utils.provenance import config_hash, content_hash, file_hash, json_safe

SEARCH = (*u.SEARCH, *METHODS[1:])
RATES = (.1, .25, .5, 1., 2.)
SEEDS = {"dry": [1901], "formal": [2101, 2102, 2103]}
SHUFFLE = 20270101
PREREG = "234d74015232ca5e454204002222ea4e18538d5ef9ea6f93c31afb826e4492e7"


def folder(panel):
    return {"dry": HERE / "dry", "formal": HERE}[panel]


def manifest(panel):
    return folder(panel) / ("manifest.json" if panel == "dry" else "PREREGISTERED.json")


def jobfile(panel, j):
    return folder(panel) / "raw" / f"{j:04d}.json.gz"


def versions(panel):
    files = [*sorted((ROOT / "src/gcnalns").rglob("*.py")), ROOT / "config/dev/rc_alns_v2.yaml",
             ROOT / "results/v3_dev/run_t1.py", ROOT / "results/v2_dev/panel_run.py", Path(u.__file__)]
    frozen = json.loads((ROOT / "results/f43_dev/ramoma_fast/manifest.json").read_bytes())["code"]
    files += [HERE / "run.py", HERE / "ablations.py"]
    if panel == "formal":
        files += [HERE / f for f in ("offline_audit.py", "analyze.py", "inputs.py",
                                      "fetch_graphs.py", "check_ablations.py")]
    code = {p.relative_to(ROOT).as_posix(): hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}
    for name, sha in code.items():
        if not name.startswith("results/f43_formal/"):
            assert frozen[name] == sha, name
    return code


def specification(panel):
    lock = folder(panel) / "lock.json"
    data = json.loads(lock.read_bytes())
    cfg = u.load_f43_config()
    assert cfg.get("f4.external_retry") == "file" and data["config_hash"] == config_hash(cfg)
    assert file_hash(HERE / "PREREG_ZH.md") == PREREG and data["kind"] == panel
    cases = {x["iid"]: x for x in data["cases"]}
    size, tasks, count = (15, 1161, 210) if panel == "dry" else (198, 25596, 6336)
    assert len(cases) == len(data["cases"]) == size
    assert sum(x["n"] for x in cases.values()) == tasks
    for iid, desc in cases.items():
        path = folder(panel) / "instances" / (iid + ".json")
        assert path == ROOT / desc["path"] and file_hash(path) == desc["sha"]
        assert desc["role"] == "f43" + panel and desc["external_retry"] == "file"
    seeds = SEEDS[panel]
    jobs = [dict(iid=iid, method=m, seed=s) for iid in cases for m in (*SEARCH, *u.FIXED)
            for s in (seeds if m in SEARCH else [None])]
    random.Random(SHUFFLE).shuffle(jobs)
    assert len(jobs) == count
    return json_safe(dict(panel=panel, inputs=cases, seeds=seeds, jobs=jobs, shuffle=SHUFFLE,
                          order_sha256=content_hash(jobs), prereg_sha256=PREREG,
                          lock_sha256=file_hash(lock), config_hash=config_hash(cfg),
                          code=versions(panel), ra=u.RA, threads={k: os.environ[k] for k in u.THREADS},
                          python=platform.python_version(), numpy=u.np.__version__, rates=RATES,
                          budgets_cpu_s=dict(search=2*tasks*len(SEARCH)*len(seeds),
                                             r1_tail=tasks*len(u.RA)*len(seeds)/5,
                                             deterministic=2*tasks*len(u.FIXED))))


def committed(panel):
    if panel == "formal":
        path = manifest(panel).relative_to(ROOT).as_posix()
        if not manifest(panel).is_file() or u.git("rev-parse", "HEAD:" + path) != u.git("hash-object", path):
            raise SystemExit("Formal execution requires a committed PREREGISTERED.json.")


def checked_plan(panel):
    committed(panel)
    plan = json.loads(manifest(panel).read_bytes())
    assert all(plan[k] == v for k, v in specification(panel).items())
    return plan, file_hash(manifest(panel))


def record(e, **extra):
    return u.event(e, wall=e[1], solution=u.deployment(e[3]), **extra)


def ra_rows(base, inst, cfg):
    name, limit = base["method"], base["limit"]
    pop, intensify = u.RA[name]
    solver = u.ObservedRA(cfg, seed=base["seed"], pop_size=pop, intensify_size=intensify)
    sol = solver.schedule(inst)
    events = solver.events
    assert solver.clock.limits[-1] == limit and len(solver.eval_log) == solver.evaluations
    assert u.deployment(sol) == (u.deployment(events[-1][3]) if events else None)
    raw = solver.stats(limit)
    first = u.result(base, sol, solver.cpu, raw["generation"], events[-1][2] if events else None,
                     [record(e, stage="search") for e in events], ra=raw,
                     eval_log=solver.eval_log, gen_log=solver.gen_log)
    cut = .9 * limit
    prefix = [e for e in events if e[0] <= cut]
    tail, stats = u.branch(inst, cfg, prefix, limit, False)
    assert bool(prefix) == bool(tail) and (not tail or tail[0] is prefix[-1])
    log = [record(e, stage="search") for e in prefix] + [record(e, stage="r1") for e in tail[1:]]
    info = solver.stats(cut)
    second = u.result(dict(base, method=name + "+R1"), tail[-1][3] if tail else None,
                      min(cut, solver.cpu) + stats["cpu"], info["generation"],
                      tail[-1][2] if tail else None, log, ra=info, r1_stats=stats, search_limit=cut)
    return [first, second]


def search_row(base, inst, cfg):
    method, seed = base["method"], base["seed"]
    extra = {}
    if method in METHODS:
        solver = scheduler(method, cfg, seed)
        sol = solver.schedule(inst)
        info = sol.meta["v33"]
        extra = dict(v3=asdict(solver.v3), policy=asdict(solver.policy))
        iterations = info["search_iterations"]
        log = [record(e, round=i, stage=e[3].meta.get("v33_source"))
               for i, r in enumerate(solver.rounds) for e in r.events]
    else:
        assert method == u.LongestFirstSearch.name
        solver = u.LongestFirstSearch(cfg, seed)
        sol = solver.schedule(inst)
        info = sol.meta["longest_first_search"]
        iterations = info["layouts"]
        log = [record(e, stage="layout") for e in solver.events]
    assert solver.clock.limits[-1] == base["limit"] and solver.feasible == bool(log)
    return u.result(base, sol, solver.cpu, iterations, info["cost"], log, **extra)


def fixed_row(base, inst, cfg):
    # Record internal verified improvements too. Only the returned deterministic
    # output is scored, exactly as in Task U. Each worker runs just one job.
    checks = []
    original = _Trials.check

    def observe(self, instance, sol, factory):
        value = original(self, instance, sol, factory)
        price = value[2]
        if price is not None and (not checks or price < checks[-1][2]):
            checks.append((time.process_time() - start, None, price, sol.clone(), self.verification_misses))
        return value

    with patch.object(_Trials, "check", observe):
        start = time.process_time()
        row = u.fixed_row(base, inst, cfg)
    row["internal"] = [record(e, stage="trial") for e in checks]
    return row


def save(panel, j, item):
    data = json.dumps(json_safe(item), separators=(",", ":"), allow_nan=False).encode("utf8")
    path = jobfile(panel, j)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(data, compresslevel=5, mtime=0))
    assert not path.exists()
    tmp.rename(path)


def read_job(j, plan, digest):
    item = json.loads(gzip.decompress(jobfile(plan["panel"], j).read_bytes()))
    job = plan["jobs"][j]
    assert item["job"] == job and item["plan_sha256"] == digest
    assert len(item["rows"]) == 1 + (job["method"] in u.RA)
    for k, row in enumerate(item["rows"]):
        assert row["iid"] == job["iid"] and row["seed"] == job["seed"]
        assert row["method"] == job["method"] + ("+R1" if k else "")
        assert row["external_retry"] == "file"
        assert row["layout"] == (content_hash(row["solution"]) if row["solution"] else None)
    return item


def base_row(plan, j):
    job = plan["jobs"][j]
    desc = plan["inputs"][job["iid"]]
    return dict(**job, size=desc["size"], family=desc["family"], sla=desc["sla"], n=desc["n"],
                external_retry="file", limit=2. * desc["n"])


def execute(panel, j, digest):
    committed(panel)
    assert not jobfile(panel, j).exists() and file_hash(manifest(panel)) == digest
    plan = json.loads(manifest(panel).read_bytes())
    assert plan["panel"] == panel and plan["code"] == versions(panel)
    assert file_hash(HERE / "PREREG_ZH.md") == plan["prereg_sha256"] == PREREG
    job, base, cfg = plan["jobs"][j], base_row(plan, j), u.load_f43_config()
    desc = plan["inputs"][job["iid"]]
    path = ROOT / desc["path"]
    assert file_hash(path) == desc["sha"] and config_hash(cfg) == plan["config_hash"]
    inst = u.load_instance(path, cfg)
    assert (inst.iid, inst.meta["role"], inst.workflow.num_tasks, inst.meta["f4"]["sla"]["tier"]) == (
        job["iid"], "f43" + panel, desc["n"], desc["sla"])
    cpu, wall = time.process_time(), time.monotonic()
    if job["method"] in u.RA:
        rows = ra_rows(base, inst, cfg)
    elif job["method"] in SEARCH:
        rows = [search_row(base, inst, cfg)]
    else:
        rows = [fixed_row(base, inst, cfg)]
    save(panel, j, dict(job=job, plan_sha256=digest, job_cpu_s=time.process_time()-cpu,
                        job_wall_s=time.monotonic()-wall, rows=rows))


def supervise(plan, j, digest):
    panel = plan["panel"]
    path = folder(panel) / "crashes"
    argv = [sys.executable, "-B", str(HERE / "run.py"), "--panel", panel, "--job", str(j),
            "--digest", digest]
    for trial in (1, 2):
        error = path / f"{j:04d}-{trial}.txt"
        if error.exists():
            continue
        proc = subprocess.run(argv, cwd=ROOT, capture_output=True, env=dict(os.environ, PYTHONHASHSEED="0"))
        if jobfile(panel, j).exists():
            read_job(j, plan, digest)
            return
        path.mkdir(exist_ok=True)
        error.write_bytes(f"exit {proc.returncode}\n".encode() + proc.stderr + proc.stdout)
        print(f"Crash {j:04d}, attempt {trial}", flush=True)
    # A broken registration is a batch error, never a score for an algorithm.
    assert file_hash(manifest(panel)) == digest and versions(panel) == plan["code"]
    base = base_row(plan, j)
    rows = [u.result(dict(base, method=base["method"]+suffix), None, None, None, None, [],
                     crashed=True) for suffix in (("", "+R1") if base["method"] in u.RA else ("",))]
    save(panel, j, dict(job=plan["jobs"][j], plan_sha256=digest, rows=rows,
                        job_cpu_s=None, job_wall_s=None, crashed=True))


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=SEEDS)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--job", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--digest", help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=29, choices=range(1, 30))
    args = parser.parse_args()
    panel = args.panel
    if not __debug__:
        parser.error("Run without -O")
    if args.job is not None:
        return execute(panel, args.job, args.digest)
    if args.run:
        committed(panel)
    spec = specification(panel)
    total = len(spec["jobs"])
    print(f'{total} jobs, CPU seconds {spec["budgets_cpu_s"]}', flush=True)
    if not args.run:
        return
    raw = folder(panel) / "raw"
    if panel == "dry" and not manifest(panel).exists():
        assert not raw.exists()
        with manifest(panel).open("x", encoding="utf8", newline="\n") as f:
            json.dump(dict(spec, workers=args.workers, started_utc=utc()), f, indent=2)
            f.write("\n")
    plan, digest = checked_plan(panel)
    assert plan["workers"] == args.workers
    pending = []
    for j in range(total):
        if jobfile(panel, j).exists():
            read_job(j, plan, digest)
        else:
            pending.append(j)
    if not pending:
        return
    if raw.exists():
        with (folder(panel) / "DEVIATIONS.md").open("a", encoding="utf8", newline="\n") as f:
            f.write(f"- {utc()} resumed {len(pending)} missing jobs, retained {total-len(pending)}.\n")
    raw.mkdir(exist_ok=True)
    print(f"{len(pending)} pending, workers {args.workers}, manifest {digest}", flush=True)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(supervise, plan, j, digest): j for j in pending}
        for n, done in enumerate(as_completed(jobs), total-len(pending)+1):
            done.result()
            print(f"{n}/{total} saved {jobs[done]:04d}", flush=True)
    assert checked_plan(panel)[1] == digest
    timing = dict(complete_utc=utc(), jobs_this_session=len(pending), wall_s=time.monotonic()-start)
    (folder(panel) / "timing.json").write_text(json.dumps(timing) + "\n", encoding="utf8", newline="\n")
    print(f"complete {total} jobs, wall {timing['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
