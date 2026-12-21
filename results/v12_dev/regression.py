"""Development-only v1.2 round regression on the K2 15-instance lock table."""
from __future__ import annotations

import json
import time
from pathlib import Path

from gcnalns.algorithms import rc_alns_b as v11
from gcnalns.algorithms import rc_alns_b_v12 as v12
from gcnalns.ablations import v11 as ablations
from gcnalns.config import load_config
from gcnalns.data.instance_builder import load_instance
from gcnalns.utils.provenance import content_hash, file_hash


ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "results/k2_dev/lock.json"
OUT = ROOT / "results/v12_dev"
OFFSETS = (200, 201, 202)


class InfiniteClock:
    def __init__(self, n):
        self.limits = [1.0e30] * 3
        self.times = {}
        self.start = time.process_time()
        self.wall = time.perf_counter()

    def read(self, *, stop=True):
        return time.process_time() - self.start, time.perf_counter() - self.wall

    def finish(self):
        return self.read(stop=False)


def deployment(solution):
    if solution is None:
        return None
    return (tuple((int(i), tuple(int(k) for k in solution.placement[i]),
                   bool(solution.mode.get(i, False)))
                  for i in sorted(solution.placement)),
            tuple((int(k), tuple(int(i) for i in tasks))
                  for k, tasks in sorted(solution.order.items())))


def event(event):
    return dict(step=int(event[4]), cost=float(event[2]).hex(),
                deployment=deployment(event[3]))


def _start(kind, cfg, seed, *, mode=None, empty_fix=False):
    if kind == "v11":
        return v11._Start(cfg, seed)
    if kind == "a7":
        return ablations.Start(cfg, seed)
    data = dict(cfg.data)
    data["alns"] = dict(data["alns"], m_max=1 if mode == "passive" else 2)
    from gcnalns.config import Config
    return v12._Start(Config(data), seed, empty_fix=empty_fix)


def run_four(instance, cfg, seed, kind, *, empty_fix=False):
    shared = None
    records = []
    clock = InfiniteClock(instance.workflow.num_tasks)
    for k in range(1, 5):
        mode = "passive" if k % 2 == 0 else "hybrid"
        current_cfg = cfg
        if kind == "v12":
            current_cfg = cfg
        current = _start(kind, current_cfg,
                         v12.round_seed(instance.iid, seed, k),
                         mode=mode, empty_fix=empty_fix)
        current.clock, current.events, current.shared = clock, [], shared
        try:
            final = current.schedule(instance)
        except v11.Cutoff:
            final = None
        shared = current.shared
        stats = getattr(current, "r1_stats", None)
        records.append(dict(round=k, mode=mode if kind == "v12" else
                            ("passive" if kind == "a7" else "hybrid"),
                            seed=current.seed, events=[event(e) for e in current.events],
                            final_deployment=deployment(final),
                            r1_calls=0 if stats is None else stats.attempts,
                            r1_removed=0 if stats is None else stats.deleted,
                            iterations=len(current.iterations),
                            over_backup_excluded=getattr(current, "over_backup_excluded", 0),
                            best_verified_cost=(None if not current.events else
                                                float(current.events[-1][2]).hex())))
    return records


def load_cases():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    cases = [c for c in lock["cases"]
             if c["group"] in {"small", "medium60", "real_medium"}]
    if len(cases) != 15:
        raise RuntimeError(f"expected 15 K2 development cases, got {len(cases)}")
    for c in cases:
        path = ROOT / c["path"]
        if file_hash(path) != c["sha"] or c.get("role") != "train":
            raise RuntimeError(f"input identity mismatch: {c['iid']}")
    return cases


def compare(a, b, label):
    fields = ("events", "final_deployment", "r1_calls", "r1_removed")
    for ra, rb in zip(a, b):
        for field in fields:
            if ra[field] != rb[field]:
                raise RuntimeError(f"{label} mismatch round {ra['round']} field {field}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg_v11 = load_config(ROOT / "config/frozen/rc_alns_v11.yaml")
    cfg_a7 = load_config(ROOT / "config/frozen/ablations_v11/A7.yaml")
    cfg_a = load_config(ROOT / "config/dev/rc_alns_v12a.yaml")
    cfg_b = load_config(ROOT / "config/dev/rc_alns_v12b.yaml")
    rows = []
    start = time.perf_counter()
    for c in load_cases():
        path = ROOT / c["path"]
        inst = load_instance(path, cfg_v11)
        for offset in OFFSETS:
            baseline = run_four(inst, cfg_v11, offset, "v11")
            a7 = run_four(inst, cfg_a7, offset, "a7")
            a = run_four(inst, cfg_a, offset, "v12")
            b = run_four(inst, cfg_b, offset, "v12", empty_fix=True)
            compare(a[0:1], baseline[0:1], f"{c['iid']} {offset} v12a/v11 r1")
            compare(a[2:3], baseline[2:3], f"{c['iid']} {offset} v12a/v11 r3")
            compare(a[1:2], a7[1:2], f"{c['iid']} {offset} v12a/A7 r2")
            compare(a[3:4], a7[3:4], f"{c['iid']} {offset} v12a/A7 r4")
            rows.append(dict(iid=c["iid"], group=c["group"], offset=offset,
                             v11=baseline, a7=a7, v12a=a, v12b=b))
        print(c["iid"], flush=True)
    summary = dict(cases=len(load_cases()), offsets=len(OFFSETS), trajectories=len(rows),
                   comparisons=4 * len(rows), elapsed_wall=time.perf_counter() - start,
                   v11_frozen_counts={"replays": 975, "trajectories": 360,
                                      "items": 493984},
                   v12a_exact=True,
                   v12b_unit=True)
    (OUT / "regression.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "regression_records.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
