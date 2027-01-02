"""Dry-only check of 20 pairs of searches and their independently recomputed bills."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path.cwd()
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "src")]
from gcnalns.config import load_f43_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.recovery_f4 import verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from small_opt_reference import small_instance, SmallDrawError, solve

DRY = ROOT / "results/f43_formal/dry"
CPU = 10.


def check(slot):
    j, row, n, tier = slot
    path = (ROOT / row["path"]).resolve()
    if (path.parent != (DRY / "instances").resolve() or row["role"] != "f43dry"
            or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha"]):
        raise ValueError("Expected a pinned W dry case")
    cfg = load_f43_config()
    attempts = []
    for retry in range(1):
        seed = 138000000 + j%20 + 1000*(j//20)
        record = dict(seed=seed)
        attempts.append(record)
        try:
            x = small_instance(path, n, 2, tier, seed, cfg)
        except SmallDrawError as e:
            record.update(draw_error=str(e))
            continue
        fac = get_factory(x, cfg)
        record.update(tasks=x.meta["sample"]["task_indices"], nodes=x.meta["sample"]["node_indices"])
        for label, use_bounds in (("strong", True), ("weak", False)):
            cost, sol, done, stats = solve(x, cfg, cpu_limit=CPU, strong=use_bounds)
            record[label] = dict(stats=stats, price=cost if sol is not None else None)
            if sol is not None:
                v = verify_f4(x, sol, fac, cfg, fast=False, feasibility_only=False)
                price = compute_cost(x, sol, compute_schedule(x, sol, fac, cfg), fac, cfg).total
                assert v.feasible and price == cost
                record[label]["slow_check"] = True
            else:
                assert cost == math.inf
            if not done:
                break
        else:
            assert record["strong"]["price"] == record["weak"]["price"], record
            assert record["strong"]["stats"]["status"] == record["weak"]["stats"]["status"]
            return dict(slot=j, source=row["iid"], n=n, sla=tier, attempts=attempts)
    return dict(slot=j, source=row["iid"], n=n, sla=tier, attempts=attempts)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    lock = json.loads((DRY/"lock.json").read_bytes())
    rows = [r for r in lock["cases"] if r["sla"]=="tight"]
    assert lock["kind"]=="dry" and len(rows)==5
    # Fixed 20-slot batches. Continue in seed order until there are at least
    # 20 completed comparisons, not 20 successes. Keep all timeouts and ties.
    results = []
    with ProcessPoolExecutor(max_workers=20) as pool:
        for batch in range(21):
            slots = [(20*batch+4*i+2*(n-4)+r, row, n, ("medium","loose")[r])
                     for i, row in enumerate(rows) for n in (4,5) for r in (0,1)]
            more = list(pool.map(check,slots))
            results.extend(more)
            def completed(item):
                rec = item["attempts"][0]
                return "weak" in rec and rec["weak"]["stats"]["status"] != "timeout"
            verified = [row for row in results if completed(row)]
            print("Completed pairs",len(verified),"out of",len(results),file=sys.stderr,flush=True)
            if len(verified)>=20 and all(any(r["n"]==n for r in verified) for n in (4,5)):
                break
    print(json.dumps(dict(pairs=len(verified), cpu_limit_per_mode=CPU, results=results),
                     indent=2, allow_nan=False))
    if len(verified)<20:
        raise RuntimeError("Not enough completed comparisons")
