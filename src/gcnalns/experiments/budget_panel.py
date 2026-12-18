"""Allowlisted inputs, CPU deadlines and serial journal for the v2 development run."""
from __future__ import annotations

import csv
import json
import time
import traceback
from collections import Counter
from pathlib import Path

from ..config import FROZEN_CONFIG_PATH, REPO_ROOT, load_config
from ..core.cost import compute_cost
from ..core.recovery import verify
from ..core.schedule_eval import compute_schedule
from ..data.instance_builder import load_instance
from ..data.links import get_factory
from ..utils.provenance import content_hash, file_hash, json_safe

OUT = REPO_ROOT / "results/budget_v2_dev"
PANEL = REPO_ROOT / "results/frozen_v1/runs.csv"
CONFIG_SHA = "334a74a6c31819d71f889eb124bb5ab4c7c60ff981532d69c70dd244e4ef9376"
PANEL_SHA = "460043d04d7c553c4f73bfbaa1aa4a3bb89c71c70588000c7b9424dc9096d2ae"
ROOTS = {"small": REPO_ROOT / "data/protocols/real_v1_gcn3/train",
         "medium60": REPO_ROOT / "results/real_v1/v5/medium60/instances"}
RATES = (0.1, 0.5, 2.0)
STEP = 0.1


def check(ok, *context):
    if not ok:
        raise RuntimeError(*context)


def panel():
    check(file_hash(FROZEN_CONFIG_PATH) == CONFIG_SHA and file_hash(PANEL) == PANEL_SHA,
          "frozen identity")
    cases = {}
    with PANEL.open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            rep = int(r["rep"])
            if rep >= 3:
                continue
            iid, group = r["iid"], r["group"]
            directory = ROOTS[group]
            path = (directory / (iid + ".json")).resolve()
            check(path.parent == directory.resolve() and iid.startswith(
                "train_" if group == "small" else "v5_") and not any(
                    word in iid.lower() for word in ("sealed", "test2")), iid)
            if iid not in cases:
                check(file_hash(path) == r["sha"], iid)
                obj = json.loads(path.read_bytes())
                meta = obj["meta"]
                check(obj["iid"] == iid and meta["role"] == "train", iid)
                cases[iid] = dict(iid=iid, group=group, sha=r["sha"], path=path,
                                  sla=meta["sla_scenario"], workflow=meta["workflow_type"],
                                  n=len(obj["tasks"]), reference={})
            case = cases[iid]
            check(case["sha"] == r["sha"] and rep not in case["reference"]
                  and int(r["offset"]) == rep + (100 if group == "medium60" else 0), iid)
            case["reference"][rep] = r
    check(Counter(e["group"] for e in cases.values()) == {"small": 135, "medium60": 60}
          and all(set(e["reference"]) == {0, 1, 2} for e in cases.values()), "panel coverage")
    # Interleave sizes so the first observations cover both scales.
    return sorted(cases.values(), key=lambda e: content_hash(e["iid"]))


def fresh(case):
    check(file_hash(case["path"]) == case["sha"], case["iid"])
    return load_instance(case["path"], load_config(FROZEN_CONFIG_PATH))


def exact(inst, sol, cfg):
    start, wall = time.process_time(), time.perf_counter()
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    result = verify(inst, sol, fac, cfg, base)
    price = compute_cost(inst, sol, base, fac, cfg, recovery_cost=result.recovery_cost).total
    return dict(final_cpu=time.process_time()-start, final_wall=time.perf_counter()-wall,
                feasible=bool(result.feasible), cost=price, r_max=result.r_max, c_base=base.cmax,
                extra=sum(len(v)-1 for v in sol.placement.values()),
                solution=content_hash({k: getattr(sol, k) for k in ("placement", "mode", "order")}))


class Cutoff(Exception):
    """End a trajectory at the next observation boundary."""


class Clock:
    def __init__(self, n):
        self.limits = [round(c*n, 9) for c in RATES]
        self.times = {}
        self.start = time.process_time()
        self.wall = time.perf_counter()

    def read(self, *, stop=True):
        cpu = time.process_time() - self.start
        wall = time.perf_counter() - self.wall
        for limit in self.limits:
            if cpu >= limit:
                self.times.setdefault(limit, (cpu, wall))
        if stop and cpu >= self.limits[-1]:
            raise Cutoff
        return cpu, wall

    def finish(self):
        end = self.read(stop=False)
        for limit in self.limits:
            self.times.setdefault(limit, end)
        return end


def journal(stage, run_case, out=OUT):
    """Append one completed instance at a time. Never overwrite prior measurements."""
    out.mkdir(parents=True, exist_ok=True)
    stop = out / "STOP.json"
    check(not stop.exists(), "a previous verification stopped")
    start = time.perf_counter()
    iid = None
    try:
        cases = panel()
        cfg = load_config(FROZEN_CONFIG_PATH)
        with (out / (stage + ".jsonl")).open("x", encoding="utf8", newline="\n") as f:
            for idx, case in enumerate(cases, 1):
                iid = case["iid"]
                data = {k: v for k, v in case.items() if k not in ("path", "reference")}
                data.update(run_case(case, cfg))
                f.write(json.dumps(json_safe(data), allow_nan=False, separators=(",", ":")) + "\n")
                f.flush()
                print(stage, idx, iid, round(time.perf_counter()-start, 1), flush=True)
    except FileExistsError:
        raise
    except BaseException:
        with stop.open("x", encoding="utf8") as f:
            json.dump(dict(iid=iid, stage=stage, error=traceback.format_exc()), f, indent=2)
        raise
