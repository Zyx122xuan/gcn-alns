"""Task V. Reuse only the RA-MOMA jobs of the locked Task U development pilot."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import inspect
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

# Import the original driver first so the numerical libraries stay single-threaded.
from results.f43_dev.baseline_pilot import run as task_u
from gcnalns.config import load_f43_config
from gcnalns.data.capacity import DEV_TRACE
from gcnalns.data.instance_builder import load_instance
from gcnalns.utils.provenance import config_hash, content_hash, file_hash, json_safe

MANIFEST = HERE / "manifest.json"
TASK_U_MANIFEST_SHA256 = "804fbf7179e198b0fb8368c402cb356793712e2b55d1255579e8fb0a495ff4f1"
TASK_U_AUDIT_SHA256 = "07af13d35a02e7da2f30794d0f06f73fe3557422a90b8b2e463a0f0b77e14f00"
RA, SEEDS = task_u.RA, task_u.SEEDS


def versions(*, prefix_only=False):
    hashes = task_u.versions()
    paths = [HERE / "run.py", HERE / "prefix.py", HERE / "RULES_ZH.md"]
    if not prefix_only:
        paths.extend(folder / name for folder in (HERE, task_u.HERE)
                     for name in ("offline_audit.py", "analyze.py"))
    for path in paths:
        hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return hashes


def task_u_plan():
    assert file_hash(task_u.MANIFEST) == TASK_U_MANIFEST_SHA256
    assert file_hash(task_u.HERE / "audit.json") == TASK_U_AUDIT_SHA256
    return json.loads(task_u.MANIFEST.read_bytes())


def make_plan(*, prefix_only=False):
    prior = task_u_plan()
    rebuilt = task_u.make_plan()
    keys = ("inputs", "seeds", "ra", "shuffle", "config_hash", "external_retry", "threads")
    assert all(prior[k] == rebuilt[k] for k in (*keys, "jobs"))
    evaluator = "src/gcnalns/reproductions/ra_moma_f2.py"
    assert rebuilt["code"].keys() == prior["code"].keys()
    assert {k for k, sha in prior["code"].items() if sha != rebuilt["code"][k]} == {evaluator}
    assert inspect.signature(task_u.ObservedRA).parameters["fast"].default is True
    indices = [j for j, job in enumerate(prior["jobs"]) if job["method"] in RA]
    jobs = [prior["jobs"][j] for j in indices]
    assert len(jobs) == 120 and {(j["iid"], j["method"], j["seed"]) for j in jobs} == {
        (iid, m, seed) for iid in prior["inputs"] for m in RA for seed in SEEDS}
    total = sum(2 * prior["inputs"][j["iid"]]["n"] for j in jobs)
    assert total == 15312
    return dict({k: rebuilt[k] for k in (*keys, "python", "numpy")}, jobs=jobs,
                task_u_indices=indices, task_u_manifest_sha256=TASK_U_MANIFEST_SHA256,
                task_u_audit_sha256=TASK_U_AUDIT_SHA256, fast=True, code=versions(prefix_only=prefix_only),
                budgets_cpu_s=dict(search=total, r1_branch=total / 10))


def load_case(plan, job):
    desc = plan["inputs"][job["iid"]]
    path = ROOT / desc["path"]
    cfg, loader = load_f43_config(), load_f43_config()
    loader["resources"]["trace_path"] = DEV_TRACE
    assert config_hash(cfg) == plan["config_hash"] and file_hash(path) == desc["sha"]
    inst = load_instance(path, loader)
    assert (inst.iid, inst.meta["role"], inst.workflow.num_tasks, inst.meta["f4"]["sla"]["tier"]) == (
        job["iid"], "train", desc["n"], desc["sla"])
    base = dict(**job, size=desc["size"], family=desc["family"], sla=desc["sla"], n=desc["n"],
                external_retry=cfg.get("f4.external_retry"), limit=2. * desc["n"], fast=True)
    return base, inst, cfg


def jobfile(j):
    return HERE / "raw" / f"{j:03d}.json.gz"


def read_job(j, plan, digest):
    item = json.loads(gzip.decompress(jobfile(j).read_bytes()))
    job = plan["jobs"][j]
    assert item["job"] == job and item["plan_sha256"] == digest
    assert item["task_u_index"] == plan["task_u_indices"][j] and len(item["rows"]) == 2
    for k, row in enumerate(item["rows"]):
        assert row["iid"] == job["iid"] and row["seed"] == job["seed"]
        assert row["method"] == job["method"] + ("+R1" if k else "")
        assert row["external_retry"] == "file" and row["fast"] is True
        assert row["layout"] == (content_hash(row["solution"]) if row["solution"] else None)
    return item


def execute(args):
    j, digest = args
    path = jobfile(j)
    assert file_hash(MANIFEST) == digest and not path.exists()
    plan = json.loads(MANIFEST.read_bytes())
    assert versions() == plan["code"] and plan["fast"] is True
    job = plan["jobs"][j]
    assert job["method"] in RA and job == task_u_plan()["jobs"][plan["task_u_indices"][j]]
    base, inst, cfg = load_case(plan, job)
    cpu, wall = time.process_time(), time.monotonic()
    # Exactly Task U's observer, budget accounting, timing cut and independent R1.
    rows = task_u.ra_rows(base, inst, cfg)
    item = dict(job=job, plan_sha256=digest, task_u_index=plan["task_u_indices"][j],
                job_cpu_s=time.process_time() - cpu, job_wall_s=time.monotonic() - wall, rows=rows)
    data = json.dumps(json_safe(item), separators=(",", ":"), allow_nan=False).encode("utf8")
    temporary = path.with_suffix(".part")
    temporary.write_bytes(gzip.compress(data, compresslevel=5, mtime=0))
    assert not path.exists()
    temporary.rename(path)
    return j, item["job_cpu_s"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute after committing the code and rules")
    parser.add_argument("--workers", type=int, default=29, choices=range(1, 30))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    spec = make_plan()
    print(f'{len(spec["inputs"])} inputs, {len(spec["jobs"])} jobs, budgets {spec["budgets_cpu_s"]}',
          flush=True)
    if not args.run:
        return
    if task_u.git("status", "--porcelain", "--", *spec["code"]):
        raise SystemExit("Commit the evaluator, driver and rules before running.")
    if not MANIFEST.exists():
        assert not (HERE / "raw").exists()
        plan = dict(spec, commit=task_u.git("rev-parse", "HEAD"), workers=args.workers,
                    started_utc=datetime.now(timezone.utc).isoformat())
        with MANIFEST.open("x", encoding="utf8", newline="\n") as f:
            json.dump(plan, f, indent=2, allow_nan=False)
            f.write("\n")
    digest = file_hash(MANIFEST)
    plan = json.loads(MANIFEST.read_bytes())
    assert plan["workers"] == args.workers and all(plan[k] == v for k, v in spec.items())
    (HERE / "raw").mkdir(exist_ok=True)
    pending, cpu = [], 0.
    total = len(plan["jobs"])
    for j in range(total):
        if jobfile(j).exists():
            cpu += read_job(j, plan, digest)["job_cpu_s"]
        else:
            pending.append((j, digest))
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
