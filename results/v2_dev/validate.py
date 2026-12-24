"""Task N preflight checks on development inputs only.

The checks are intentionally independent of the panel runner.  They exercise
the full verifier again, compare exact node/task fault values with the direct
pool simulator, replay a fixed number of iterations twice, and compare the
trajectory digests of each v2 ablation with V2.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gcnalns.algorithms import rc_alns_b_v12 as v12
from gcnalns.algorithms.rc_alns_v2 import RCALNSV2, independent_exact
from gcnalns.config import Config, load_config
from gcnalns.core.fault_set import build_fault_set
from gcnalns.core.recovery import simulate_fault, verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.core.verify_v11 import indexed
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import content_hash


PANEL = ROOT / "results/v11_search_dev/panel.csv"
V2_CONFIG = ROOT / "config/dev/rc_alns_v2.yaml"
V12_CONFIG = ROOT / "config/frozen/rc_alns_v12_r3.yaml"
OUT = ROOT / "results/v2_dev"
VARIANTS = ("V2", "V2-lite", "V2-pool", "V2-op")


def deployment(sol):
    return content_hash({k: getattr(sol, k) for k in ("placement", "mode", "order")})


def variant_cfg(method, max_iter=90):
    if method == "v1.2":
        base = load_config(V12_CONFIG)
    else:
        base = load_config(V2_CONFIG)
    data = copy.deepcopy(base.data)
    data["alns"].update(max_iter=max_iter, no_improve_stop=max_iter + 20, restarts=0, r1=False)
    if method != "v1.2":
        values = {
            "V2": (True, True, False, True),
            "V2-lite": (True, True, True, True),
            "V2-pool": (True, False, False, True),
            "V2-op": (True, True, False, False),
        }[method]
        data["v2"].update(
            pool=values[0], guide=values[1], lite=values[2], k=5,
            objective_feedback=values[3],
        )
    return Config(data)


def scheduler(method, cfg, seed=800):
    if method == "v1.2":
        return v12.RCALNSBv12(cfg, seed)
    return RCALNSV2(cfg, seed)


def digest(s):
    return [
        (int(e[4]), float(e[2]).hex(), deployment(e[3]))
        for r in s.rounds
        for e in r.events
    ]


def run(row, method, max_iter=90, seed=800):
    cfg = variant_cfg(method, max_iter)
    inst = load_instance(ROOT / row["path"], cfg)
    s = scheduler(method, cfg, seed)
    final = s.schedule(inst, max_rounds=1)
    return cfg, inst, s, final


def main():
    rows = list(csv.DictReader(PANEL.open(encoding="utf-8")))
    # Five fixed development instances span the three panel groups.
    chosen = []
    for group in ("small", "medium60", "real_medium"):
        chosen.extend([r for r in rows if r["group"] == group][:2])
    chosen = chosen[:5]
    if len(chosen) != 5:
        raise RuntimeError("development sample is incomplete")

    trajectories = {}
    for row in chosen:
        for method in VARIANTS:
            cfg, inst, s, final = run(row, method)
            first = digest(s)
            _, _, s2, _ = run(row, method)
            second = digest(s2)
            if first != second:
                raise RuntimeError(f"fixed-step nondeterminism {row['iid']} {method}")
            if any(r.mode != "hybrid" for r in s.rounds):
                raise RuntimeError(f"non-hybrid round {row['iid']} {method}")
            trajectories[row["iid"], method] = first

    differences = {
        method: sum(
            trajectories[row["iid"], method] != trajectories[row["iid"], "V2"]
            for row in chosen
        )
        for method in VARIANTS
        if method != "V2"
    }

    # Gather full-verified V2 event deployments.  Duplicates are removed before
    # independent re-verification, so the count is a count of deployments.
    candidates = {}
    stale = 0
    for row in chosen:
        cfg, inst, s, final = run(row, "V2", max_iter=180, seed=800)
        stale += int(getattr(s, "pool_cache_stale", 0))
        for event in (e for r in s.rounds for e in r.events):
            candidates.setdefault((row["iid"], deployment(event[3])), (row, cfg, inst, event[3], event[2]))
    selected = list(candidates.values())[:200]
    if len(selected) < 200:
        # The audit is a minimum sample.  Continue over deterministic offsets
        # on the same development inputs until 200 deployments are available.
        for offset in (801, 802):
            for row in chosen:
                cfg, inst, s, final = run(row, "V2", max_iter=180, seed=offset)
                stale += int(getattr(s, "pool_cache_stale", 0))
                for event in (e for r in s.rounds for e in r.events):
                    candidates.setdefault((row["iid"], deployment(event[3])), (row, cfg, inst, event[3], event[2]))
                    if len(candidates) >= 200:
                        break
                if len(candidates) >= 200:
                    break
            if len(candidates) >= 200:
                break
        selected = list(candidates.values())[:200]
    if len(selected) < 200:
        raise RuntimeError(f"only {len(selected)} unique V2 deployments for audit")

    checked = 0
    exact_cost_checks = 0
    pool_fault_checks = 0
    for row, cfg, inst, sol, event_cost in selected:
        exact = independent_exact(inst, sol, cfg)
        if not exact["feasible"] or abs(exact["cost"] - event_cost) > 1e-9:
            raise RuntimeError(f"independent cost mismatch {row['iid']}")
        exact_cost_checks += 1
        fac = get_factory(inst, cfg)
        base = compute_schedule(inst, sol, fac, cfg)
        result = verify(inst, sol, fac, cfg, base)
        view = indexed(inst)
        order = list(result.per_fault)
        # Compare up to five node/task scenarios per deployment, matching the
        # v2 pool limit and avoiding link-only failures in this feedback test.
        faults = [f for f in build_fault_set(inst, sol, base) if f.kind in ("node", "task")][:5]
        for fault in faults:
            label = fault.label()
            simulated = simulate_fault(view, sol, base, fault, fac, cfg,
                                       order=None)
            verified = result.per_fault[label]
            simulated_r = max(0.0, simulated - base.cmax)
            if simulated_r.hex() != verified.hex():
                raise RuntimeError(f"pool value mismatch {row['iid']} {label}")
            pool_fault_checks += 1
        checked += 1

    output = {
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "sample_instances": [r["iid"] for r in chosen],
        "fixed_step": {"instances": 5, "variants": list(VARIANTS), "passed": True},
        "variant_differences_vs_v2": differences,
        "independent_deployments": checked,
        "independent_cost_checks": exact_cost_checks,
        "pool_fault_value_checks": pool_fault_checks,
        "pool_cache_stale_count": stale,
    }
    (OUT / "validation.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

