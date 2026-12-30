"""Predeclared selection from complete, audited jobs. No solver calls."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from statistics import mean, median

import numpy as np

from run import HERE, MANIFEST, METHODS, SEEDS, file_hash, read_job, select, write_manifest

CANDIDATES = ("v33", "v33_noearly")
DRAWS, RNG_SEED = 100_000, 20261231


def save_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def interval(values):
    """Two-sided 97.5% percentile interval. Recreate the same indices for both arms."""
    assert len(values) == 15
    indices = np.random.Generator(np.random.PCG64(RNG_SEED)).integers(0, 15, (DRAWS, 15))
    bootstrap = np.array(values, dtype=np.float64)[indices].mean(axis=1)
    return np.quantile(bootstrap, [.0125, .9875], method="linear").tolist()


def case_stats(plan, costs):
    rows = []
    for iid, d in sorted(plan["inputs"].items()):
        seeds = SEEDS[d["size"]]
        values = {k: {s: costs[iid, s, k] for s in seeds if costs[iid, s, k] is not None}
                  for k in METHODS}
        row = dict(iid=iid, size=d["size"], family=d["family"], load=d["load"], n=d["n"],
                   window=d["window"], seeds=len(seeds))
        for k in METHODS:
            row[k + "_success"] = len(values[k])
            row[k + "_mean"] = mean(values[k].values()) if values[k] else None
        for k in CANDIDATES:
            paired = sorted(values["v32"].keys() & values[k].keys())
            x = mean(values["v32"][s] for s in paired) if paired else None
            y = mean(values[k][s] for s in paired) if paired else None
            row[k + "_pairs"] = len(paired)
            row[k + "_paired_base"] = x
            row[k + "_paired_cost"] = y
            row[k + "_change_pct"] = 100 * (y - x) / x if paired else None
        common = sorted(set(seeds).intersection(*(set(v) for v in values.values())))
        row["three_paired"] = len(common)
        for k in METHODS:
            row[k + "_common"] = mean(values[k][s] for s in common) if common else None
        rows.append(row)
    return rows


def complete_average(xs):
    return mean(xs) if xs and None not in xs else None


def compare(rows, k):
    groups = {g: [r for r in rows if r["size"] == g] for g in SEEDS}
    assert len(groups["medium60"]) == 15 and len(groups["small"]) == 12
    changes = {g: [r[k + "_change_pct"] for r in panel] for g, panel in groups.items()}
    rates = {g: {m: dict(instances=sum(r[m + "_success"] > 0 for r in group),
                          successes=sum(r[m + "_success"] for r in group))
                 for m in (k, "v32")} for g, group in groups.items()}
    primary = changes["medium60"]
    effect = complete_average(primary)
    ci = interval(primary) if effect is not None else None
    family = defaultdict(list)
    for r in groups["medium60"]:
        family[r["family"]].append(r[k + "_change_pct"])
    assert len(family) == 5 and all(len(v) == 3 for v in family.values())
    family_effects = {f: complete_average(values) for f, values in family.items()}
    guard = complete_average(changes["small"])
    gates = dict(
        lower_cost_and_interval=ci is not None and effect < 0 and ci[1] < 0,
        every_family=all(v is not None and v <= 5 for v in family_effects.values()),
        small_guard=guard is not None and guard <= .5,
        feasible_instances=all(r[k]["instances"] >= r["v32"]["instances"] for r in rates.values()))
    return dict(medium60_pct=effect, interval_97_5_pct=ci, family_pct=family_effects,
                small_pct=guard, rates=rates,
                unpaired=[r["iid"] for r in rows if not r[k + "_pairs"]],
                paired_seeds={g: sum(r[k + "_pairs"] for r in group) for g, group in groups.items()},
                median_pct={g: median(vals) if None not in vals else None for g, vals in changes.items()},
                signs={g: dict(cheaper=sum(v is not None and v < 0 for v in vals),
                               equal=vals.count(0.), costlier=sum(v is not None and v > 0 for v in vals),
                               unavailable=vals.count(None)) for g, vals in changes.items()},
                gates=gates, passed=all(gates.values()))


def decide(rows):
    results = {k: compare(rows, k) for k in CANDIDATES}
    passed = [k for k in CANDIDATES if results[k]["passed"]]
    prices = {k: complete_average([r[k + "_common"] for r in rows if r["size"] == "medium60"])
              for k in METHODS}
    if len(passed) == 2:
        if None in prices.values() or prices["v33"] == prices["v33_noearly"]:
            selected = None
        else:
            selected = min(passed, key=prices.get)
    else:
        selected = passed[0] if passed else "v32"
    return dict(comparisons=results, medium60_common_means=prices, passed=passed, selected=selected,
                bootstrap_draws=DRAWS, bootstrap_seed=RNG_SEED)


def main():
    if not __debug__:
        raise RuntimeError("Do not use -O")
    plan = json.loads(MANIFEST.read_bytes())
    assert all(plan[k] == v for k, v in select().items())
    audit_path = HERE / "audit.json"
    audit = json.loads(audit_path.read_bytes())
    assert audit["manifest_sha256"] == file_hash(MANIFEST) and audit["summary"]["jobs"] == 630
    runs, costs = [], {}
    for j, job in enumerate(plan["jobs"]):
        path = HERE / "raw" / f"{j:03d}.json.gz"
        assert file_hash(path) == audit["raw_sha256"][path.name]
        rec = read_job(j, plan)
        iid, s, k = job["iid"], job["seed"], job["method"]
        d, result = plan["inputs"][iid], rec["final"]
        price = result["cost"]
        assert (price is not None) == result["feasible"] == rec["meta"]["found_feasible"]
        assert price is None or (math.isfinite(price) and price > 0)
        assert (iid, s, k) not in costs
        costs[iid, s, k] = price
        info = rec["meta"]["v32" if k == "v32" else "v33"]
        rounds = info["rounds"]
        runs.append(dict(index=j, **job, size=d["size"], family=d["family"], load=d["load"],
                         n=d["n"], budget=rec["limit"], cpu=rec["cpu_s"], wall=rec["wall_s"],
                         iterations=rec["iterations"], feasible=result["feasible"], cost=price,
                         backups=result.get("backups"), delay=result.get("delay"), worst=result.get("cmax"),
                         start_cost=info["seed_cost"], winning_round=info["winning_round"],
                         first_feasible_round=info["first_feasible_round"],
                         resets=sum(r.get("resets", 0) for r in rounds),
                         refresh_calls=sum(r.get("refresh_calls", 0) for r in rounds),
                         early_r1_calls=sum(r.get("early_r1_calls", 0) for r in rounds),
                         early_r1_deleted=sum(r.get("early_r1_deleted", 0) for r in rounds),
                         early_r1_cpu_s=sum(r.get("early_r1_cpu_s", 0.) for r in rounds)))
    assert len(costs) == 630 and sum(r["budget"] for r in runs) == 99720
    assert not any(r["refresh_calls"] or (r["method"] != "v33" and r["early_r1_calls"]) for r in runs)
    rows = case_stats(plan, costs)
    decision = decide(rows)
    decision.update(manifest_sha256=file_hash(MANIFEST), audit_sha256=file_hash(audit_path))
    save_csv("runs.csv", runs)
    save_csv("instances.csv", rows)
    write_manifest(decision, HERE / "decision.json")
    print(json.dumps(decision, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
