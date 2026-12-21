"""Run the four v1.2 development-panel methods at offsets 500--502."""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import platform
import random
import socket
import time
from pathlib import Path
from unittest.mock import patch

from gcnalns.algorithms import rc_alns_b as v11
from gcnalns.algorithms import rc_alns_b_v12 as v12
from gcnalns.ablations import v11 as ablations
from gcnalns.config import load_config
from gcnalns.core.model import Solution
from gcnalns.data.instance_builder import load_instance
from gcnalns.experiments.budget_panel import RATES
from gcnalns.utils.provenance import content_hash, file_hash


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/v11_search_dev/panel.csv"
OUT = ROOT / "results/v12_dev"
METHODS = ("v1.1", "v1.2a", "v1.2b", "A7")
OFFSETS = (500, 501, 502)
CONFIGS = {
    "v1.1": ROOT / "config/frozen/rc_alns_v11.yaml",
    "v1.2a": ROOT / "config/dev/rc_alns_v12a.yaml",
    "v1.2b": ROOT / "config/dev/rc_alns_v12b.yaml",
    "A7": ROOT / "config/frozen/ablations_v11/A7.yaml",
}


def check(value, message):
    if not value:
        raise RuntimeError(message)


def read_panel():
    rows = list(csv.DictReader(SOURCE.open(encoding="utf-8")))
    check(len(rows) == 240, f"panel size {len(rows)}")
    check({r["group"] for r in rows} == {"small", "medium60", "real_medium"}, "panel groups")
    for r in rows:
        path = ROOT / r["path"]
        check(path.is_file(), r["iid"])
        check(file_hash(path) == r["sha"], f"input hash {r['iid']}")
        obj = json.loads(path.read_bytes())
        check(obj["iid"] == r["iid"] and obj["meta"]["role"] == "train", r["iid"])
        check(not any(x in r["path"].lower() for x in ("test", "archive", "sealed")), r["iid"])
    return rows


def deployment(sol: Solution | None):
    if sol is None:
        return None
    return content_hash({"placement": sol.placement, "mode": sol.mode, "order": sol.order})


def active_count(sol: Solution | None):
    return None if sol is None else sum(bool(sol.mode.get(i)) for i in sol.placement)


def round_history(s):
    out = []
    for r in getattr(s, "rounds", []):
        events = [{"cpu": float(e[0]), "wall": float(e[1]), "cost": float(e[2]),
                   "step": int(e[4]), "solution": deployment(e[3]),
                   "active_tasks": active_count(e[3])} for e in r.events]
        out.append({"round": r.k, "seed": r.seed,
                    "mode": getattr(r, "mode", "hybrid"),
                    "start": float(r.start), "end": float(r.end),
                    "iterations": int(r.iterations), "events": events,
                    "best_verified_cost": (None if not events else events[-1]["cost"]),
                    "over_backup_excluded": int(getattr(r, "over_backup_excluded", 0))})
    return out


def scheduler(method, cfg, seed):
    if method == "v1.1":
        return v11.RCALNSBudget(cfg, seed)
    if method == "v1.2a":
        return v12.RCALNSBv12(cfg, seed, variant="a")
    if method == "v1.2b":
        return v12.RCALNSBv12(cfg, seed, variant="b")
    # A7 uses the frozen adapter's exact ALNS path with m_max=1.
    return None


def one_job(job):
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    method = job["method"]
    cfg = load_config(CONFIGS[method])
    inst = load_instance(ROOT / job["path"], cfg)
    start_cpu = time.process_time()
    if method == "A7":
        with patch.object(v11, "_Start", ablations.Start):
            s = v11.RCALNSBudget(cfg, int(job["offset"]))
            final = s.schedule(inst)
    else:
        s = scheduler(method, cfg, int(job["offset"]))
        final = s.schedule(inst)
    cpu = time.process_time() - start_cpu
    rows = []
    history = round_history(s)
    for c, limit in zip(RATES, s.clock.limits):
        events = [e for r in getattr(s, "rounds", []) for e in r.events if e[0] <= limit]
        best = min(events, key=lambda e: e[2], default=None)
        chosen = best[3] if best else None
        if best is None:
            # A complete natural run can still return an infeasible fallback.
            chosen = final if final is not None and s.cpu <= limit else None
        round_no = None
        mode = None
        if best is not None:
            for r in s.rounds:
                if best in r.events:
                    round_no, mode = r.k, getattr(r, "mode", "hybrid")
                    break
        if chosen is not None and best is not None:
            feasible, cost = True, float(best[2])
        else:
            feasible, cost = False, None
        rows.append(dict(c=float(c), budget=float(limit), cpu=float(s.clock.times[limit][0]),
                         wall=float(s.clock.times[limit][1]), iterations=sum(
                             1 for x in getattr(s, "iterations", []) if x <= limit),
                         feasible=feasible, cost=cost, solution=deployment(chosen),
                         active_tasks=active_count(chosen), best_round=round_no,
                         best_mode=mode, return_round=(final.meta.get("v12_return_round")
                                    if final is not None and method.startswith("v1.2") else
                                    (s.best_round if getattr(s, "best_round", None) else None)),
                         return_mode=(final.meta.get("v12_return_mode")
                                    if final is not None and method.startswith("v1.2") else
                                    ("passive" if method == "A7" else "hybrid")),
                         r1_calls=int(getattr(getattr(s, "r1_stats", None), "attempts", 0)),
                         r1_removed=int(getattr(getattr(s, "r1_stats", None), "deleted", 0)),
                         over_backup_excluded=sum(int(x["over_backup_excluded"]) for x in history
                                                  if x["end"] <= limit)))
    return dict(job=job, rows=rows, history=history, job_cpu=cpu,
                total_cpu=float(s.cpu), total_wall=float(s.runtime),
                rounds=len(getattr(s, "rounds", [])))


def jobs():
    panel = read_panel()
    tasks = []
    for row in panel:
        for method in METHODS:
            for rep, offset in enumerate(OFFSETS):
                tasks.append(dict(row, method=method, rep=rep, offset=offset))
    random.Random(2026).shuffle(tasks)
    return panel, tasks


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel, tasks = jobs()
    write_csv(OUT / "panel.csv", panel)
    write_csv(OUT / "dispatch.csv", tasks)
    records=[]; started=time.monotonic()
    with (OUT / "panel.jsonl").open("x", encoding="utf-8", newline="\n") as f, mp.Pool(26) as pool:
        for n, result in enumerate(pool.imap_unordered(one_job, tasks), 1):
            f.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
            f.flush()
            for row in result["rows"]:
                records.append(dict(result["job"], **row))
            if n % 100 == 0 or n == 1:
                print(n, round(time.monotonic() - started, 1), flush=True)
    check(len(records) == 8640, f"coverage {len(records)}")
    write_csv(OUT / "runs.csv", records)
    info=dict(jobs=len(tasks), workers=26, threads=1, seed=2026,
              wall=time.monotonic()-started, python=platform.python_version(),
              configs={k:file_hash(v) for k,v in CONFIGS.items()})
    (OUT / "panel_execution.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
