"""Task X planning. One isolated process per W search, including both RA rows."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from results.f43_formal import run as w
from gcnalns.utils.provenance import file_hash, config_hash, content_hash, json_safe

u = w.u
NAMES = ("V3.3", "RA-MOMA-F150", "RA-MOMA-F50", "Longest-First-Search+R1", "BA-HEFT-Best-of-Three")
SCORED = tuple(m + "+R1" if m in u.RA else m for m in NAMES)
SEEDS = {"dry": [1901], "formal": [2101, 2102]}
SHUFFLE = 20270103
PREREG = "327665ce3f2730528bfd97ed2b84c817bcc53f1e20e23c7530f6450e9c6b8ab5"
W_DIGESTS = {
    "dry": ("6f076cd8e14b330500561b2070c07f0170fc78a372de5aa1f1aaffa54781a614",
            "8e130f84a31b08e30ee21cb1e68c513dd9e879e8052d3335256858494799dea3"),
    "formal": ("afcc52fe8031b911f5024245a773dd8d1c5df62936af7948b107a282c9716604",
               "cf5eb22fcdb983bdf89e7c6677b93330700927552cc730d2101587e84ff5a57d"),
}


def folder(panel):
    return {"dry": HERE / "dry", "formal": HERE}[panel]


def manifest(panel):
    return folder(panel) / ("planning.json" if panel == "dry" else "PREREGISTERED.json")


def jobfile(panel, j):
    return folder(panel) / "raw" / f"{j:04d}.json.gz"


def save(path, obj):
    data = json.dumps(json_safe(obj), ensure_ascii=False, allow_nan=False,
                      indent=None if path.suffix == ".gz" else 2, separators=(",", ":"))
    blob = (data + "\n").encode()
    if path.suffix == ".gz":
        blob = gzip.compress(blob, compresslevel=5, mtime=0)
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f"Refusing to overwrite {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(blob)
    tmp.rename(path)


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def frozen(panel):
    assert file_hash(HERE / "PREREG_ZH.md") == PREREG
    plan, sha = w.checked_plan(panel)
    assert sha == W_DIGESTS[panel][0]
    return plan


def ordered(jobs):
    sequence = list(jobs)
    random.Random(SHUFFLE).shuffle(sequence)
    return dict(original_sha256=content_hash(jobs), order_sha256=content_hash(sequence),
                shuffle=SHUFFLE, jobs=sequence)


def specification(panel):
    prior = frozen(panel)
    regular = list(prior["inputs"].values())
    small_path = folder(panel) / "small/lock.json"
    small = read(small_path)["cases"]
    assert len(small) == (6 if panel == "dry" else 156)
    inputs = {}
    jobs = []
    for kind, cases, margins, seeds in (
        ("robust", regular, [20] if panel == "dry" else [10, 20], SEEDS[panel]),
        ("small", small, [0], w.SEEDS[panel]),
    ):
        for i, desc in enumerate(cases):
            iid = desc["iid"]
            path = ROOT / desc["path"]
            assert iid not in inputs and file_hash(path) == desc["sha"]
            if kind == "small":
                assert path.resolve().is_relative_to((folder(panel) / "small").resolve())
            inputs[iid] = dict(kind=kind, i=i, **{k: desc[k] for k in
                ("iid", "size", "family", "sla", "n", "sha", "path", "D", "W")})
            for m in margins:
                for name in NAMES:
                    for seed in seeds if name in w.SEARCH else [None]:
                        jobs.append(dict(iid=iid, m=m, method=name, seed=seed))
    assert len(jobs) == (105 if panel == "dry" else 5592)
    return dict(panel=panel, inputs=inputs, **ordered(jobs), methods=NAMES,
                prereg_sha256=PREREG, w_plan_sha256=W_DIGESTS[panel][0],
                w_code_sha256=content_hash(prior["code"]), config_hash=prior["config_hash"],
                small_lock_sha256=file_hash(small_path), driver_sha256=file_hash(Path(__file__)),
                threads={k: os.environ[k] for k in u.THREADS})


def committed(panel):
    if panel == "formal":
        key = manifest(panel).relative_to(ROOT).as_posix()
        if not manifest(panel).is_file() or u.git("rev-parse", "HEAD:" + key) != u.git("hash-object", key):
            raise SystemExit("Formal planning needs the committed Task X registration")


def checked(panel):
    committed(panel)
    record = read(manifest(panel))
    spec = record["planning"]
    assert spec == json_safe(specification(panel))
    return spec, file_hash(manifest(panel))


def load(desc, cfg, m):
    """Load a new instance every time. Retain W's scheduling attributes and SLA metadata."""
    assert m in (0, 10, 20)
    path = ROOT / desc["path"]
    assert file_hash(path) == desc["sha"]
    inst = u.load_instance(path, cfg)
    assert (inst.iid, inst.deadline, inst.recovery_window, inst.workflow.num_tasks) == (
        desc["iid"], desc["D"], desc["W"], desc["n"])
    inst.deadline /= 1 + m / 100
    inst.recovery_window /= 1 + m / 100
    return inst


def produce(base, inst, cfg):
    if base["method"] in u.RA:
        return w.ra_rows(base, inst, cfg)
    if base["method"] in w.SEARCH:
        return [w.search_row(base, inst, cfg)]
    assert base["method"] == NAMES[-1]
    return [w.fixed_row(base, inst, cfg)]


def execute(panel, j, digest):
    committed(panel)
    assert file_hash(manifest(panel)) == digest and not jobfile(panel, j).exists()
    plan = read(manifest(panel))["planning"]
    assert plan["panel"] == panel and plan["driver_sha256"] == file_hash(Path(__file__))
    assert content_hash(w.versions(panel)) == plan["w_code_sha256"]
    assert file_hash(HERE / "PREREG_ZH.md") == plan["prereg_sha256"] == PREREG
    cfg = u.load_f43_config()
    assert plan["config_hash"] == config_hash(cfg)
    job, base = plan["jobs"][j], w.base_row(plan, j)
    desc = plan["inputs"][job["iid"]]
    inst = load(desc, cfg, job["m"])
    if desc["kind"] == "robust":
        assert inst.meta["role"] == "f43" + panel and job["m"] in (10, 20)
    else:
        assert job["m"] == 0 and (ROOT / desc["path"]).resolve().is_relative_to(
            (folder(panel) / "small").resolve())
    cpu, wall = time.process_time(), time.monotonic()
    rows = produce(base, inst, cfg)
    save(jobfile(panel, j), dict(job=job, plan_sha256=digest, D=inst.deadline, W=inst.recovery_window,
         job_cpu_s=time.process_time()-cpu, job_wall_s=time.monotonic()-wall, rows=rows))


def read_job(j, plan, digest):
    item = read(jobfile(plan["panel"], j))
    job = plan["jobs"][j]
    desc = plan["inputs"][job["iid"]]
    assert item["job"] == job and item["plan_sha256"] == digest
    assert len(item["rows"]) == 1 + (job["method"] in u.RA)
    for k, row in enumerate(item["rows"]):
        base = w.base_row(plan, j)
        base["method"] += "+R1" if k else ""
        assert all(row[f] == v for f, v in base.items())
        assert row["layout"] == (content_hash(row["solution"]) if row["solution"] else None)
    if not item.get("crashed"):
        assert all(item[f] == desc[f] / (1 + job["m"] / 100) for f in ("D", "W"))
    return item

def supervise(plan, j, digest):
    panel = plan["panel"]
    argv = [sys.executable, "-B", str(HERE / "planning.py"), panel, "--job", str(j), "--digest", digest]
    for trial in (1, 2):
        error = folder(panel) / "crashes" / f"{j:04d}-{trial}.txt"
        if error.exists():
            continue
        proc = subprocess.run(argv, cwd=ROOT, capture_output=True, env=dict(os.environ, PYTHONHASHSEED="0"))
        if jobfile(panel, j).exists():
            read_job(j, plan, digest)
            return
        error.parent.mkdir(exist_ok=True)
        error.write_bytes(f"exit {proc.returncode}\n".encode() + proc.stderr + proc.stdout)
        print(f"Crash {j:04d}, attempt {trial}", flush=True)
        if b"Traceback" not in proc.stderr:
            raise RuntimeError(f"Inspect possible interruption in job {j}")
    assert file_hash(manifest(panel)) == digest and file_hash(Path(__file__)) == plan["driver_sha256"]
    assert content_hash(w.versions(panel)) == plan["w_code_sha256"]
    base = w.base_row(plan, j)
    rows = [u.result(dict(base, method=base["method"]+suffix), None, None, None, None, [],
                     crashed=True) for suffix in (("", "+R1") if base["method"] in u.RA else ("",))]
    save(jobfile(panel, j), dict(job=plan["jobs"][j], plan_sha256=digest, rows=rows,
                                 job_cpu_s=None, job_wall_s=None, crashed=True))


def launch(panel, workers):
    if panel == "dry" and not manifest(panel).exists():
        save(manifest(panel), dict(planning=specification(panel)))
    plan, digest = checked(panel)
    remaining = []
    for j in range(len(plan["jobs"])):
        if jobfile(panel, j).exists():
            read_job(j, plan, digest)
        else:
            remaining.append(j)
    total = len(plan["jobs"])
    print(f"Planning {len(remaining)} missing of {total}", flush=True)
    if not remaining:
        return
    start = time.monotonic()
    stamp = datetime.now(timezone.utc)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(supervise, plan, j, digest) for j in remaining]
        for i, future in enumerate(as_completed(pending), total - len(remaining) + 1):
            future.result()
            if i % 5 == 0 or i == total:
                print(f"{i}/{total} jobs, {time.monotonic()-start:.1f}s", flush=True)
    assert checked(panel)[1] == digest
    save(folder(panel) / "timings" / stamp.strftime("planning_%Y%m%dT%H%M%S.json"),
         dict(start_utc=stamp.isoformat(), workers=workers, missing=remaining,
              plan_sha256=digest, elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", choices=SEEDS)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, choices=range(1, 30), default=29)
    ap.add_argument("--job", type=int)
    ap.add_argument("--digest")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Use Python without -O")
    if args.job is not None:
        execute(args.panel, args.job, args.digest)
    elif args.run:
        launch(args.panel, args.workers)
    else:
        print("Planning jobs", len(specification(args.panel)["jobs"]))
