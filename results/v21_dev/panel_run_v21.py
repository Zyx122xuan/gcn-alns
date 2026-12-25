"""Task O: v1.2, V2-lite and v2.1 on the 240 development instances with new offsets.

python -B results/v21_dev/panel_run_v21.py            # full panel, 2,160 jobs
python -B results/v21_dev/panel_run_v21.py --limit 12 --output results/v21_dev/pilot.jsonl.gz
Reuses the Task N job function, budgets, clocks and independent verification.
"""
import argparse
import gzip
import json
import multiprocessing as mp
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from gcnalns.algorithms.rc_alns_v21 import RCALNSV21
from gcnalns.config import load_config
from results.v2_dev import panel_run as pr

METHODS = ("v1.2", "V2-lite", "V2.1")
OFFSETS = (900, 901, 902)
OUT = ROOT/"results/v21_dev"
FILES = ("src/gcnalns/algorithms/rc_alns_v21.py", "src/gcnalns/algorithms/rc_alns_v2.py",
         "src/gcnalns/algorithms/rc_alns_b_v12.py", "config/dev/rc_alns_v2.yaml",
         "config/frozen/rc_alns_v12_r3.yaml", "results/v2_dev/panel_run.py",
         "results/v21_dev/panel_run_v21.py", "results/v21_dev/analyze_v21.py",
         "results/v21_dev/RULES_ZH.md", "results/v11_search_dev/panel.csv")
_make, _config = pr.make_scheduler, pr._v2_config


def make_scheduler(method, offset):
    if method == "V2.1":
        return RCALNSV21(_config("V2-lite"), load_config(pr.V12_CONFIG), offset)
    return _make(method, offset)


def one_job(job):
    pr.make_scheduler = make_scheduler
    pr._v2_config = lambda m: _config("V2-lite" if m == "V2.1" else m)
    out = pr.one_job(job)
    for h in out["history"]:
        for e in h["events"]:
            e.pop("wall", None)
    return out


def git(*a):
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--output", type=Path, default=OUT/"panel.jsonl.gz")
    a = ap.parse_args()
    if git("status", "--porcelain"):
        raise SystemExit("working tree is not clean")
    prov = dict(head=git("rev-parse", "HEAD"), files={p: git("rev-parse", "HEAD:"+p) for p in FILES})
    jobs = pr.make_jobs(pr.read_panel(), METHODS, OFFSETS)
    if len(jobs) != 2160:
        raise SystemExit(f"job count {len(jobs)}")
    jobs = jobs[:a.limit] if a.limit else jobs
    a.output.parent.mkdir(parents=True, exist_ok=True)
    start, cpu = time.monotonic(), 0.
    with gzip.open(a.output, "xt", encoding="utf8", newline="\n", compresslevel=6) as f:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for n, r in enumerate(pool.imap_unordered(one_job, jobs), 1):
                f.write(json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n")
                cpu += r["job_cpu"]
                if n % 20 == 0 or n == len(jobs):
                    print(n, len(jobs), round(time.monotonic()-start), flush=True)
    info = dict(jobs=len(jobs), workers=a.workers, job_cpu_hours=cpu/3600,
                wall_seconds=time.monotonic()-start, python=platform.python_version(),
                methods=METHODS, offsets=OFFSETS, provenance=prov)
    Path(str(a.output).replace(".jsonl.gz", "_execution.json")).write_text(
        json.dumps(info, indent=1)+"\n", encoding="utf8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
