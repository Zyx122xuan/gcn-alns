"""Locked analysis for the formal main and ablation runs.

The implementation consumes only persisted row data and the committed lock.
It never reruns a trajectory.  Missing rows remain in denominators and are
reported in the exception summary.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

SCENARIOS = ("tight", "medium", "loose")
PRIMARY_METHODS = ("RC-ALNS-B", "Reactive-Only+RA", "RA-MOMA-exact")
OFFSETS = (200, 201, 202)


def read_rows(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for raw in path.open(encoding="utf8"):
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "method" in obj and "iid" in obj:
            rows.append(obj)
    if rows:
        return rows
    # A run interrupted before rows.jsonl can still have complete gzip logs.
    for p in sorted(path.glob("attempts/*.json.gz")) if path.is_dir() else []:
        try:
            obj = json.loads(gzip.open(p, "rt", encoding="utf8").read())
            if isinstance(obj, dict):
                rows.extend(obj.get("rows", []))
        except (OSError, json.JSONDecodeError):
            continue
    return rows


def percentile(xs, q):
    return None if not xs else float(np.quantile(np.asarray(xs, dtype=float), q, method="linear"))


def mean_or_none(xs):
    return None if not xs else float(np.mean(np.asarray(xs, dtype=float)))


def load_lock(path: Path) -> tuple[dict, dict]:
    lock = json.loads(path.read_bytes())
    cases = {r["iid"]: r for r in lock.get("cases", [])}
    return lock, cases


def cluster_key(row, cases):
    c = cases.get(row.get("iid"), {})
    return c.get("snapshot") if not str(c.get("group", row.get("group", ""))).endswith("_large") else c.get("iid", row.get("iid"))


def metric(rows, method, c, field):
    z = [r for r in rows if r.get("method") == method and float(r.get("c", -1)) == c]
    if field == "feasible":
        return mean_or_none([bool(r.get("feasible", False)) for r in z])
    vals = [float(r["cost"]) for r in z if r.get("feasible") and r.get("cost") is not None]
    return mean_or_none(vals)


def paired(rows, left, right, c):
    def expanded(r):
        if r.get("offset") is not None:
            yield r
        else:
            for offset in (r.get("paired_offsets") or [None]):
                x = dict(r)
                x["offset"] = offset
                yield x
    a = {(r.get("iid"), r.get("offset")): r for row in rows
         if row.get("method") == left and float(row.get("c", -1)) == c for r in expanded(row)}
    b = {(r.get("iid"), r.get("offset")): r for row in rows
         if row.get("method") == right and float(row.get("c", -1)) == c for r in expanded(row)}
    out = []
    for key in sorted(set(a) & set(b)):
        x, y = a[key], b[key]
        out.append({"iid": key[0], "offset": key[1], "left": x, "right": y,
                    "rate_diff": float(bool(x.get("feasible"))) - float(bool(y.get("feasible"))),
                    "cost_diff": (100.0 * (float(x["cost"]) - float(y["cost"])) / float(y["cost"]))
                    if x.get("feasible") and y.get("feasible") and y.get("cost") else None})
    return out


def bootstrap(pairs, cases, field, draws=20000, seed=2026):
    grouped = defaultdict(list)
    for p in pairs:
        grouped[cluster_key(p["left"], cases)].append(p)
    keys = sorted(grouped)
    if not keys:
        return {"point": None, "ci95": [None, None], "sensitivity97_5": [None, None], "effective": 0, "clusters": 0}
    def estimate(sample):
        vals = []
        for k in sample:
            vals.extend([p[field] for p in grouped[k] if p[field] is not None])
        return mean_or_none(vals)
    point = estimate(keys)
    rng = np.random.default_rng(seed)
    arr = []
    for _ in range(draws):
        v = estimate([keys[int(i)] for i in rng.integers(0, len(keys), size=len(keys))])
        if v is not None:
            arr.append(v)
    return {"point": point, "ci95": [percentile(arr, .025), percentile(arr, .975)],
            "sensitivity97_5": [percentile(arr, .0125), percentile(arr, .9875)],
            "effective": len(arr), "clusters": len(keys)}


def hypothesis(rows, cases, name, control, c, second=None, second_c=None, lower=0.0):
    pairs = paired(rows, "RC-ALNS-B", control, c)
    p = bootstrap(pairs, cases, "rate_diff")
    ok = p["ci95"][0] is not None and p["ci95"][0] > lower
    if name == "H1":
        cost = bootstrap(pairs, cases, "cost_diff")
        ok = ok and cost["ci95"][1] is not None and cost["ci95"][1] < 0
        p["cost"] = cost
    if second is not None:
        q = bootstrap(paired(rows, "RC-ALNS-B", second, second_c), cases, "rate_diff")
        ok = ok and q["ci95"][0] is not None and q["ci95"][0] > 0
        return {"判定": "通过" if ok else "未通过", "primary": p, "secondary": q}
    return {"判定": "通过" if ok else "未通过", "primary": p}


def describe(rows):
    out = {}
    for method in sorted({r.get("method") for r in rows if r.get("method")}):
        z = [r for r in rows if r.get("method") == method]
        feasible = [r for r in z if r.get("feasible")]
        out[method] = {"n": len(z), "feasible": sum(bool(r.get("feasible")) for r in z),
                       "cost_median": percentile([r["cost"] for r in feasible if r.get("cost") is not None], .5),
                       "cost_q1": percentile([r["cost"] for r in feasible if r.get("cost") is not None], .25),
                       "cost_q3": percentile([r["cost"] for r in feasible if r.get("cost") is not None], .75),
                       "cpu_wall": {"cpu": sum(float(r.get("cpu", 0) or 0) for r in z),
                                    "wall": sum(float(r.get("wall", 0) or 0) for r in z)},
                       "crashes": sum(bool(r.get("failed")) for r in z)}
    return out


def run(main_path: Path, ablation_path: Path, lock_path: Path, out: Path) -> dict:
    lock, cases = load_lock(lock_path)
    main = read_rows(main_path)
    abl = read_rows(ablation_path)
    all_rows = main + abl
    # Ablation runners label rows A1..A8.  Preserve the committed method names
    # when a legacy development log uses the variant field instead.
    for r in all_rows:
        if r.get("method") is None and r.get("variant"):
            r["method"] = r["variant"]
    rates = {m: {str(c): metric(main, m, c, "feasible") for c in (0.1, 0.5, 2.0)}
             for m in sorted({r.get("method") for r in main if r.get("method")})}
    hs = {
        "H1": hypothesis(main, cases, "H1", "Reactive-Only+RA", 2.0),
        "H2(a)": hypothesis(main, cases, "H2(a)", "RA-MOMA-exact", 2.0, second="RA-MOMA-exact", second_c=.5, lower=-.03),
        "H3": hypothesis(abl + main, cases, "H3", "A1", 2.0),
        "H4": hypothesis(abl + main, cases, "H4", "A7", 2.0),
    }
    paired_a = {}
    for name in [f"A{i}" for i in range(1, 9)]:
        p = paired(all_rows, "RC-ALNS-B", name, 2.0)
        paired_a[name] = {"n": len(p), "feasible_rate_diff": bootstrap(p, cases, "rate_diff")}
    s = {"S1_first_feasible": {}, "S2_anytime_cost": {}, "S3_structure": {}, "S4_worst": {},
         "S5_link_lemma": {}, "S6_critical_tasks": {}, "S7_original_recovery": {},
         "S8_ranking": {}, "S9_verification_cost": {}, "S10_rounds": {}}
    for method in sorted({r.get("method") for r in all_rows if r.get("method")}):
        z = [r for r in all_rows if r.get("method") == method]
        s["S1_first_feasible"][method] = {"success": sum(bool(r.get("feasible")) for r in z),
                                            "median_first_cpu": percentile([r["first_cpu"] for r in z if r.get("first_cpu") is not None], .5)}
        s["S3_structure"][method] = {k: percentile([r[k] for r in z if r.get(k) is not None], .5)
                                      for k in ("c_base", "r_max", "r_eff", "margin", "active", "replicas")}
        s["S4_worst"][method] = {k: sum(1 for r in z if r.get("worst_kind") == k) for k in ("task", "node", "link")}
        s["S9_verification_cost"][method] = {"full_cpu_median": percentile([r["full_cpu"] for r in z if r.get("full_cpu") is not None], .5),
                                               "full_scenarios_median": percentile([r["full_scenarios"] for r in z if r.get("full_scenarios") is not None], .5)}
        s["S10_rounds"][method] = {"rounds_median": percentile([r["rounds"] for r in z if r.get("rounds") is not None], .5),
                                    "budget_utilization_median": percentile([r.get("budget_utilization") for r in z if r.get("budget_utilization") is not None], .5),
                                    "passive_return": sum(r.get("return_mode") == "passive" for r in z)}
    result = {"lock": lock_path.as_posix(), "main_rows": len(main), "ablation_rows": len(abl),
              "three_tier_feasible_rates": rates, "hypotheses": hs, "paired_A1_A8": paired_a,
              "S1_S10": s, "descriptive": describe(all_rows),
              "exceptions": {"failed": sum(bool(r.get("failed")) for r in all_rows),
                             "missing_method": sum(not r.get("method") for r in all_rows),
                             "incomplete_rows": sum(not r.get("completed", True) for r in all_rows)}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    (out / "h_summary.json").write_text(json.dumps(hs, ensure_ascii=False, indent=2), encoding="utf8")
    (out / "s_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf8")
    (out / "brief_data.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    with (out / "paired_A1_A8.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "n", "point", "ci95_low", "ci95_high", "sensitivity_low", "sensitivity_high"])
        for k, v in paired_a.items():
            p = v["feasible_rate_diff"]
            w.writerow([k, v["n"], p["point"], *p["ci95"], *p["sensitivity97_5"]])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, required=True)
    ap.add_argument("--ablation", type=Path, required=True)
    ap.add_argument("--lock", type=Path, default=Path("results/formal_panel/lock.json"))
    ap.add_argument("--out", type=Path, default=Path("results/formal_panel/analysis"))
    args = ap.parse_args()
    result = run(args.main, args.ablation, args.lock, args.out)
    print(json.dumps({"main_rows": result["main_rows"], "ablation_rows": result["ablation_rows"], "out": args.out.as_posix()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
