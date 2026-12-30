"""Summarize matched, timed F4.2 pilot runs. Uses saved deployments and journals only."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
METHODS = ("v32", "v33", "v33_refresh")
COMPARISONS = (("v33", "v32"), ("v33_refresh", "v32"), ("v33_refresh", "v33"))
TOL = 1e-8


def csv_out(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_pct(old, new):
    if old is not None and old > 0 and new is not None:
        return 100 * (old - new) / old
    return None


def wins(pairs):
    return dict(win=sum(base - alt > TOL for alt, base in pairs),
                tie=sum(abs(alt - base) <= TOL for alt, base in pairs),
                loss=sum(alt - base > TOL for alt, base in pairs))


def comparison(rows, alt, base):
    # Restrict both means to exactly the same successful seed pairs.
    by_instance = defaultdict(list)
    for r in rows:
        if r[alt] is not None and r[base] is not None:
            by_instance[r["iid"]].append((r[alt], r[base]))
    matched = [p for pairs in by_instance.values() for p in pairs]
    by_case = [(mean(x for x, _ in pairs), mean(y for _, y in pairs))
               for pairs in by_instance.values()]
    pct = [save_pct(y, x) for x, y in by_case]
    return dict(total_pairs=len(rows), paired=len(matched), instances=len(by_case),
                mean_pct=mean(pct) if pct else None, median_pct=median(pct) if pct else None,
                min_pair_pct=min((save_pct(y, x) for x, y in matched), default=None),
                max_pair_pct=max((save_pct(y, x) for x, y in matched), default=None),
                by_instance=wins(by_case), by_pair=wins(matched))


def summarize_run(index, row, desc):
    tag = "v32" if row["method"] == "v32" else "v33"
    meta = row["meta"][tag]
    rounds = meta["rounds"]
    limit = row["limit"]
    assert len(rounds) == len(row["rounds"])
    assert row["final"]["cost"] == meta["cost"]
    assert all(0 <= e["cpu"] <= limit for e in row["log"])
    points = row["checkpoints"]["0.5"]
    out = dict(index=index, iid=row["iid"], family=desc["family"], load=desc["load"],
               n=row["n"], seed=row["seed"], method=row["method"], limit=limit,
               cpu=row["cpu_s"], wall=row["wall_s"], iterations=row["iterations"],
               start_cost=meta["seed_cost"], quarter_cost=None if not points else points["cost"],
               **row["final"], winning_round=meta["winning_round"])
    for kind in ("independent", "warm", "regression"):
        selected = [(r, t) for r, t in zip(rounds, row["rounds"])
                    if ("regression" if r.get("regression") else r["start"]) == kind]
        out[kind + "_cpu_s"] = sum(min(t["end"], limit) - t["start"] for r, t in selected)
        out[kind + "_rounds"] = len(selected)
        out[kind + "_improved"] = sum(r["improved"] for r, t in selected)
        # Restrict proposal counts to complete rounds so the denominator is exact.
        complete = [r for r, t in selected if r["completed"]]
        out[kind + "_full_steps"] = sum(r["iterations"] for r in complete)
        out[kind + "_bad_steps"] = (sum(r["infeasible_steps"] for r in complete)
                                    if tag == "v33" else None)
    for k in ("early_r1_calls", "early_r1_deleted", "early_r1_cpu_s", "early_r1_savings",
              "resets", "refresh_calls", "refresh_completed", "refresh_cpu_s", "refresh_events",
              "refresh_increased", "refresh_before_s", "refresh_after_s"):
        values = [float(r.get(k, 0)) for r in rounds]
        out[k] = sum(values) if all(map(math.isfinite, values)) else None
    assert out["early_r1_deleted"] == sum(e["source"] == "early_r1" for e in row["log"])
    return out


def metrics(rows):
    def total(k):
        if all(r[k] is not None for r in rows):
            return sum(r[k] for r in rows)
    fields = ("limit", "iterations", "independent_cpu_s", "warm_cpu_s", "regression_cpu_s",
              "independent_improved", "warm_improved", "regression_improved",
              "early_r1_calls", "early_r1_deleted", "early_r1_cpu_s", "early_r1_savings",
              "resets", "refresh_calls", "refresh_completed", "refresh_cpu_s", "refresh_events",
              "refresh_increased", "refresh_before_s", "refresh_after_s")
    out = dict(runs=len(rows), feasible=sum(r["feasible"] for r in rows),
               runs_with_refresh=sum(r["refresh_calls"] > 0 for r in rows),
               runs_with_early_delete=sum(r["early_r1_deleted"] > 0 for r in rows),
               **{k: total(k) for k in fields})
    for kind in ("independent", "warm", "regression"):
        steps, bad = total(kind + "_full_steps"), total(kind + "_bad_steps")
        out[kind + "_full_infeasible_pct"] = 100 * bad / steps if steps and bad is not None else None
    return out


def main():
    plan = json.loads((HERE / "manifest.json").read_bytes())
    cases, runs, prefixes = {}, [], {}
    for j, job in enumerate(plan["jobs"]):
        raw, = json.loads((HERE / "raw" / f"{j:03d}.json").read_bytes())
        assert all(raw[k] == v for k, v in job.items())
        iid = job["iid"]
        desc = plan["inputs"][iid]
        run = summarize_run(j, raw, desc)
        runs.append(run)
        # All three solvers completed the common prefix for these 22 pairs.
        # Compare decisions without requiring an identical CPU clock reading.
        assert raw["rounds"][2]["closed"]
        prefix = [(e["round"], e["step"], e["source"], e["cost"], e["layout"])
                  for e in raw["log"] if e["round"] <= 2]
        assert prefixes.setdefault((iid, job["seed"]), prefix) == prefix
        pair = cases.setdefault((iid, job["seed"]), dict(
            iid=iid, family=desc["family"], load=desc["load"], n=desc["n"],
            seed=job["seed"], start_cost=run["start_cost"]))
        assert job["method"] not in pair and pair["start_cost"] == run["start_cost"]
        pair[job["method"]] = run["cost"]
        pair[job["method"] + "_backups"] = run["backups"]
        pair[job["method"] + "_quarter"] = run["quarter_cost"]
    pairs = list(cases.values())
    assert len(pairs) == 22 and len(runs) == 66
    for p in pairs:
        for alt, base in COMPARISONS:
            p[f"{alt}_over_{base}_saving_pct"] = save_pct(p[base], p[alt])
        ref = plan["prior_v32_cost_970"][p["iid"]] if p["seed"] == 970 else None
        p["prior_v32_970"] = ref
        p["v32_saving_vs_prior_pct"] = save_pct(ref, p["v32"])
    panels = dict(large=lambda r: r["n"] == 100, small=lambda r: r["n"] < 100,
                  large970=lambda r: r["n"] == 100 and r["seed"] == 970,
                  large973=lambda r: r["n"] == 100 and r["seed"] == 973,
                  large_except_ligo=lambda r: r["n"] == 100 and r["family"] != "LIGO",
                  small_except_ligo=lambda r: r["n"] < 100 and r["family"] != "LIGO")
    summary = {"matching_journal_prefixes_through_round_2": len(prefixes)}
    for name, keep in panels.items():
        selected = [r for r in pairs if keep(r)]
        summary[name] = dict(
            comparisons={f"{a}_over_{b}": comparison(selected, a, b) for a, b in COMPARISONS},
            methods={k: metrics([r for r in runs if keep(r) and r["method"] == k])
                     for k in METHODS})
        print(name, {k: round(v["mean_pct"], 4) if v["mean_pct"] is not None else None
                     for k, v in summary[name]["comparisons"].items()})
    csv_out("runs.csv", runs)
    csv_out("paired.csv", pairs)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
