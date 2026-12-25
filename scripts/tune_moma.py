"""Tune RA-MOMA-exact on the 240 development instances, before the new test is preregistered.

python -B scripts/tune_moma.py run    --output <empty dir outside the repo>
python -B scripts/tune_moma.py select <rows.jsonl.gz>
Every setting searches until the CPU budget ends (the published limit of 60 generations is lifted).
Rule, fixed in advance: highest feasibility at c=2.0 (240 instances x 3 offsets, equal weights).
Settings within 0.5 points of the best are compared at c=0.5. Remaining ties keep the earlier
entry of GRID, whose first entry has the published sizes.
"""
import argparse
import csv
import gzip
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from scripts import run_v21 as run
from scripts import run_formal as f
from gcnalns.config import load_config

GRID = ((50, 20), (50, 5), (30, 10), (20, 5))
OFFSETS = (910, 911, 912)
PANEL = Path("results/v11_search_dev/panel.csv")


def job(a):
    row, (pop, ls), offset = a
    f.pair_factors.cache_clear()
    cfg, raw = load_config(run.CONF), Path(row["path"]).read_bytes()
    f.require(f.sha(raw) == row["sha"], "input")
    inst = f.instance_from_dict(json.loads(raw))
    f.require(inst.meta["role"] == "train", "development input")
    f.compute_structural(inst.workflow, inst.continuum, cfg, f.get_factory(inst, cfg))
    t = time.process_time()
    rows, _ = run.moma(inst, cfg, offset, f.Finals(), dict(pop_size=pop, generations=run.UNLIMITED, intensify_size=ls))
    return dict(iid=row["iid"], group=row["group"], sla=row["sla"], pop=pop, ls=ls, offset=offset,
                cpu=time.process_time()-t, rows=[{k: r[k] for k in ("c", "feasible", "cost", "generation", "iterations")} for r in rows])


def select(path):
    rate, n, gens = {}, {}, {}
    with gzip.open(path, "rt", encoding="utf8") as h:
        for r in map(json.loads, h):
            for x in r["rows"]:
                k = (r["pop"], r["ls"]), x["c"]
                rate[k] = rate.get(k, 0)+bool(x["feasible"])
                n[k] = n.get(k, 0)+1
                gens.setdefault(k, []).append(x["generation"])
    f.require(set(n.values()) == {720} and len(n) == 3*len(GRID), "coverage", n)
    p = {k: 100*v/720 for k, v in rate.items()}
    left = list(GRID)
    for c in (2.0, 0.5):
        top = max(p[g, c] for g in left)
        left = [g for g in left if p[g, c] >= top-0.5]
    pop, ls = left[0]
    out = dict(selected=dict(pop_size=pop, generations=run.UNLIMITED, intensify_size=ls), rule=__doc__.split("Rule, ")[1].strip(),
               offsets=OFFSETS, rows_sha256=f.file_hash(Path(path)),
               feasible={f"{a}/{b}": {str(c): p[(a, b), c] for c in f.RATES} for a, b in GRID},
               median_generation={f"{a}/{b}": {str(c): sorted(gens[(a, b), c])[360] for c in f.RATES} for a, b in GRID})
    with run.TUNING.open("x", encoding="utf8", newline="\n") as h:
        json.dump(out, h, indent=1)
        h.write("\n")
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "select"))
    ap.add_argument("rows", nargs="?")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.mode == "select":
        return select(a.rows)
    f.require(not f.git("status", "--porcelain").strip(), "working tree is not clean")
    out = a.output.resolve()
    f.require(ROOT not in out.parents, "write outside the repository")
    out.mkdir(parents=True, exist_ok=False)
    panel = list(csv.DictReader(PANEL.open(encoding="utf8")))
    f.require(len(panel) == 240, "panel")
    jobs = [(r, g, o) for r in panel for g in GRID for o in OFFSETS]
    f.random.Random(2026).shuffle(jobs)
    jobs, start, cpu = jobs[:a.limit], time.monotonic(), 0.
    with gzip.open(out/"rows.jsonl.gz", "xt", encoding="utf8", newline="\n") as h, \
            mp.get_context("spawn").Pool(f.WORKERS) as pool:
        for n, r in enumerate(pool.imap_unordered(job, jobs), 1):
            h.write(json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n")
            cpu += r["cpu"]
            if n % 50 == 0 or n == len(jobs):
                print(n, len(jobs), round(time.monotonic()-start), flush=True)
    print(json.dumps(dict(jobs=len(jobs), cpu_hours=cpu/3600, wall=time.monotonic()-start,
                          head=f.git("rev-parse", "HEAD").decode().strip())))


if __name__ == "__main__":
    main()
