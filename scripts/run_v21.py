"""Panel runner for the v2.1 study. Accepts only a committed lock.

python -B scripts/run_v21.py results/v21_dry/lock.json    --output <empty dir outside the repo>
python -B scripts/run_v21.py results/v21_formal/lock.json --output <empty dir outside the repo>
Methods, ablations and baselines share one shuffled batch, 26 processes, one thread each.
Budgets, clocks, baselines, final verification and crash handling come from run_formal.py.
"""
import argparse
import gzip
import json
import shutil
import socket
import sys
import time
from bisect import bisect_right
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from scripts import run_formal as f
from gcnalns.ablations import v21
from gcnalns.algorithms import rc_alns_v21
from gcnalns.config import Config, load_config

CONF = Path("config/frozen/rc_alns_v21.yaml")
IDENTITY = Path("results/v21_formal/identity.json")
TUNING = Path("results/v21_formal/tuning.json")
LOCKS = {"development": Path("results/v21_dry/lock.json"), "formal": Path("results/v21_formal/lock.json")}
SUBJECT = {"development": "Lock v2.1 dry panel:", "formal": "Lock v2.1 formal panel:"}
METHOD, V12, EXACT, TUNED = "RC-ALNS-v2.1", f.vc.RC, f.vc.EXACT, "RA-MOMA-exact-tuned"
ABLATIONS = tuple("v2.1:"+n for n in v21.NAMES)
ORIGINAL = dict(pop_size=50, generations=60, intensify_size=20)
UNLIMITED = 1_000_000  # generations of the tuned baseline: only the CPU budget stops it
require = f.require


def tuning():
    t = json.loads(TUNING.read_bytes())
    require(set(t["selected"]) == set(ORIGINAL) and t["selected"]["generations"] == UNLIMITED, "tuning record")
    return t["selected"]


def searches():
    return (METHOD, V12, EXACT, TUNED, *f.ra_repair.EVOLUTIONARY, *ABLATIONS)


def source_files():
    out = f.git("ls-files", "src/gcnalns", "config/frozen/rc_alns_v12_r3.yaml", CONF.as_posix(),
                "config/default.yaml", "scripts/run_formal.py", "scripts/run_v21.py",
                "scripts/assemble_v21.py", "scripts/analyze_v21_formal.py", "scripts/tune_moma.py",
                "results/large_probe_dev/probe.py", TUNING.as_posix(),
                "results/v21_formal/PREREG_ZH.md", "data/wfinstances").decode().splitlines()
    return sorted(p for p in out if not p.endswith((".pyc", ".md")) or p.endswith("PREREG_ZH.md"))


def fingerprint():
    files = {p: f.sha(f.git("cat-file", "blob", "HEAD:"+p)) for p in source_files()}
    return dict(files=files, total=f.sha(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()))


def provenance(*, formal=True):
    """Short record for every row. The full file list is committed once in identity.json."""
    status = f.git("status", "--porcelain").decode().splitlines()
    require(not status, "working tree is not clean", status[:5])
    now, frozen = fingerprint(), json.loads(IDENTITY.read_bytes())
    require(now == frozen, "source identity", [k for k in now["files"] if frozen["files"].get(k) != now["files"][k]][:5])
    return dict(head=f.git("rev-parse", "HEAD").decode().strip(), clean=True, identity=now["total"])


def deployment(sol):
    return f.content_hash({k: getattr(sol, k) for k in ("placement", "mode", "order")})


def rc(inst, cfg, offset, finals, name):
    """One v2.1 trajectory. The rows follow run_formal.rc_v12."""
    solver = v21.make(cfg, offset, name)
    calls = finals.calls
    original, times = calls.wrap(f.alns.verify), []
    def observed(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            times.append(time.process_time())
    with patch.object(f.alns, "verify", observed):
        solver.schedule(inst)
    start, limits = solver.clock.start, solver.clock.limits
    times = [t-start for t in times]
    require(len(times) == len(calls.log), "verification log")
    rounds = [dict(k=r.k, seed=r.seed, mode=r.mode, start=r.start, end=r.end, iterations=r.iterations,
                   hits=r.hits, misses=r.misses, completed=r.final is not None, r1_calls=r.r1_calls,
                   r1_removed=r.r1_removed, over_backup_excluded=r.over_backup_excluded,
                   events=[dict(cpu=e[0], cost=e[2], step=e[4], solution=deployment(e[3]),
                                active=sum(e[3].is_active(i) for i in inst.workflow.tasks))
                           for e in r.events]) for r in solver.rounds]
    rows = []
    for c, limit in zip(f.RATES, limits):
        k, event = f.best_at_v12(solver.rounds, limit)
        cpu, wall = solver.clock.times[limit]
        result = finals(inst, event[3], cfg) if event else f.vb.evaluate(inst, cfg, None)
        if event:
            require(result["feasible"] and float(result["cost"]).hex() == float(event[2]).hex(), "final check")
        part = [r for r in solver.rounds if r.start < limit]
        done = calls.log[:bisect_right(times, limit)]
        rows.append(dict(result, c=c, budget=limit, cpu=cpu, wall=wall, best_round=k, rounds=len(part),
                         iterations=bisect_right(solver.iterations, limit),
                         cache_hits=sum(r.hits for r in part),
                         full_verifications=sum(not e for _, e, _ in done), early_rejections=sum(e for _, e, _ in done),
                         full_cpu=sum(t for t, e, _ in done if not e), early_cpu=sum(t for t, e, _ in done if e),
                         full_scenarios=sum(s for _, e, s in done if not e),
                         r1_calls=sum(r.r1_calls for r in part), r1_removed=sum(r.r1_removed for r in part),
                         method_version="v2.1", round_modes=[r.mode for r in part], return_round=k,
                         return_mode=next((r.mode for r in part if r.k == k), None),
                         over_backup_excluded=sum(r.over_backup_excluded for r in part)))
    events = []
    for r in rounds:
        for e in r["events"]:
            if not events or e["cost"] < events[-1]["cost"]:
                events.append(dict(e, round=r["k"]))
    f.curve(rows, events, "verified_incumbent")
    modes = {r["mode"] for r in rounds}
    if name == "passive_only":
        require(all(e["active"] == 0 for r in rounds for e in r["events"]) and modes <= {"find", "passive"}, name)
    if name == "no_verify":
        # At most one complete check per round, plus the R1 trials after it.
        require(all(len(r["events"]) <= 1+r["r1_calls"] for r in rounds), name)
    if name == "no_improve":
        require(modes == {"hybrid"}, name)
    if name == "single":
        require(len(rounds) <= 2, name)
    return rows, dict(rounds=rounds, switch_cpu=getattr(solver, "switch_cpu", None),
                      pool_simulations=solver.pool_simulations, pool_cpu_seconds=solver.pool_cpu_seconds)


def moma(inst, cfg, offset, finals, parameters):
    """RA-MOMA-exact as in the first formal test, with population, generation limit and intensification size given."""
    data = deepcopy(cfg.data)
    data["reproductions"]["ra_moma"].update(parameters)
    cfg = Config(data)
    seen = []
    def check(ok, *why):
        if why and why[0] == "original parameters":
            seen.append(True)
        elif not ok:
            raise RuntimeError(*why)
    init = f.probe.CountedExact.__init__
    sizes = []
    def observed(self, *args, **kwargs):
        init(self, *args, **kwargs)
        sizes.append(dict(pop_size=self.pop_size, generations=self.generations, intensify_size=self.ls))
    with patch.object(f.probe, "check", check), patch.object(f.vc.CountedExact, "__init__", observed):
        rows, hist = f.exact_moma(inst, cfg, offset, finals)
    require(seen and sizes == [dict(parameters)], "RA-MOMA parameters", sizes)
    for row in rows:
        row["initial_evals"] = min(parameters["pop_size"], row["initial_evals"])
    return rows, hist


def labels(job):
    base = job["base"]
    if base in f.CONSTRUCT or base in f.ra_repair.EVOLUTIONARY:
        return [base, base+"+RA", base+"+RA+R1"]
    return [base]


original_trajectory, original_child = f.trajectory, f.child


def trajectory(job):
    base = job["base"]
    if base != METHOD and base != TUNED and base != EXACT and base not in ABLATIONS:
        return original_trajectory(job)
    f.pair_factors.cache_clear()
    case = job["case"]
    require(all(f.os.environ[x] == "1" for x in f.THREADS), "threads")
    cfg = load_config(CONF)
    raw = Path(case["path"]).read_bytes()
    require(f.sha(raw) == case["sha"], "input drift")
    inst = f.instance_from_dict(json.loads(raw))
    f.compute_structural(inst.workflow, inst.continuum, cfg, f.get_factory(inst, cfg))
    finals = f.Finals()
    start = time.process_time()
    if base in (EXACT, TUNED):
        rows, hist = moma(inst, cfg, job["offset"], finals, ORIGINAL if base == EXACT else tuning())
    else:
        rows, hist = rc(inst, cfg, job["offset"], finals, None if base == METHOD else base.split(":")[1])
        finals.attach(rows)
    for row in rows:
        row["method"] = base
    hist["verify_cpu_early_scenarios"] = finals.calls.log
    return dict(method_cpu=time.process_time()-start, rows=f.decorate(job, rows), history=hist,
                deployments=finals.deployments)


def child(job, attempt, path, run_provenance=None):
    with patch.object(f, "trajectory", trajectory), patch.object(f, "labels", labels):
        original_child(job, attempt, path, run_provenance)


def locked(path):
    kind = next((k for k, p in LOCKS.items() if p == path), None)
    require(Path.cwd() == ROOT and kind, "unknown lock")
    commit = f.git("log", "-1", "--format=%H", "--", path.as_posix()).decode().strip()
    require(len(commit) == 40 and f.git("log", "-1", "--format=%s", commit).decode().startswith(SUBJECT[kind]),
            "lock commit")
    lock = json.loads(path.read_bytes())
    require(lock["kind"] == kind and lock["schema"] == 2 and f.content_hash(lock["cases"]) == lock["cases_sha256"], "lock")
    require(lock["identity"] == json.loads(IDENTITY.read_bytes())["total"], "lock identity")
    cal = json.loads(f.vc.CAL.read_bytes())
    require(cal["workers"] == f.WORKERS and cal["machine"] ==
            f.content_hash([socket.gethostname(), f.vb.physical_cores()]), "uncalibrated host")
    if kind == "formal":
        marker = json.loads(Path("results/v21_formal/PREREGISTERED.json").read_bytes())
        require(marker["identity"] == lock["identity"], "preregistration")
        require(len(lock["cases"]) == 207, "panel size")
    for r in lock["cases"]:
        require(f.sha(Path(r["path"]).read_bytes()) == r["sha"], "input", r["iid"])
    return lock["cases"], dict(kind=kind, lock=f.sha(path.read_bytes()), commit=commit, identity=lock["identity"])


def dispatch(cases):
    jobs = [dict(case=r, base=b, offset=o) for r in sorted(cases, key=lambda x: x["iid"])
            for b in searches()+f.CONSTRUCT for o in (f.OFFSETS if b in searches() else (None,))]
    f.random.Random(2026).shuffle(jobs)
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lock", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    out = a.output.resolve()
    require(ROOT not in out.parents and out != ROOT, "write outside the repository")
    cases, identity = locked(a.lock)
    provenance()
    jobs = dispatch(cases)
    require(len(jobs) == len(cases)*(3*len(searches())+len(f.CONSTRUCT)), "job count")
    print(len(cases), "instances", len(jobs), "jobs", flush=True)
    with patch.object(f, "child", child), patch.object(f, "labels", labels), \
         patch.object(f, "require_provenance", provenance):
        f.execute(jobs, out, identity)
    with (out/"rows.jsonl").open("rb") as src, gzip.open(out/"rows.jsonl.gz", "xb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst)
    print("rows.jsonl.gz", f.file_hash(out/"rows.jsonl.gz"), flush=True)


if __name__ == "__main__":
    main()
