"""Summarize only complete budget-v2 development journals, without re-solving."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from ..algorithms.ra_repair import CONSTRUCTIVE, EVOLUTIONARY
from ..utils.provenance import json_safe
from .budget_panel import OUT, RATES, STEP, check, panel
from .run_budget_v2 import EXTRA_RA_CPU

RC = "RC-ALNS"
BASE = CONSTRUCTIVE + EVOLUTIONARY
METHODS = [RC, "RA-MOMA-exact"] + [m+s for s in ("", "+RA", "+RA+R1") for m in BASE]
BOOT = 20_000


def entries(out, stage):
    paths = [out / (stage+".jsonl")]
    if stage == "exact" and (out/"exact_parallel.jsonl").exists():
        paths = [p for p in paths if p.exists()] + [out/"exact_parallel.jsonl"]
    for path in paths:
        with path.open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)


def records(out):
    cases = {e["iid"]: e for e in panel()}
    rows, curves = [], []
    for stage in ("rc", "constructive", "search", "exact"):
        seen = set()
        for entry in entries(out, stage):
            iid = entry["iid"]
            info = {k: entry[k] for k in ("iid", "sha", "group", "sla", "workflow", "n")}
            check(iid not in seen and all(cases[iid][k] == v for k, v in info.items()), stage, iid)
            seen.add(iid)
            if stage == "rc":
                check(sorted(x["rep"] for x in entry["curves"]) == [0, 1, 2], iid)
                curves.extend(dict(info, **x) for x in entry["curves"])
            for row in entry["rows"]:
                if row["rep"] is not None:
                    check(row["offset"] == int(cases[iid]["reference"][row["rep"]]["offset"])
                          and row["budget"] == round(row["c"]*entry["n"], 9), iid)
                rows.append(dict(info, workers=entry.get("workers", 1), **row))
        check(seen == cases.keys(), stage, len(seen))
    index = {(x["iid"], x["method"], x["rep"], x["c"]): x for x in rows}
    expected = {(iid, m, r, c) for iid in cases for m in METHODS
                for r, c in ([(None, None)] if m.split("+")[0] in CONSTRUCTIVE
                             else [(rep, rate) for rep in range(3) for rate in RATES])}
    check(len(index) == len(rows) and index.keys() == expected, "missing or duplicate runs")
    return rows, index, curves, cases


def at(curve, t):
    return next((e[2] for e in reversed(curve["events"]) if e[0] <= t), None)


def write_curves(path, curves, index):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["iid", "rep", "cpu", "feasible", "best_cost"])
        for x in curves:
            iid, rep = x["iid"], x["rep"]
            events = x["events"]
            check(all(a[0] <= b[0] and a[2] > b[2] for a, b in zip(events, events[1:])), iid)
            for c in RATES:
                row = index[iid, RC, rep, c]
                check(at(x, row["budget"]) == (row["cost"] if row["feasible"] else None),
                      iid, rep, c, "anytime endpoint")
            pos, best = 0, None
            for tick in range(round(RATES[-1]*x["n"]/STEP)+1):
                t = round(tick*STEP, 9)
                while pos < len(events) and events[pos][0] <= t:
                    best = events[pos][2]
                    pos += 1
                writer.writerow([iid, rep, t, int(best is not None), best])


def weights(n):
    draws = np.random.default_rng(2026).integers(0, n, size=(BOOT, n))
    counts = np.zeros((BOOT, n), dtype=float)
    np.add.at(counts, (np.arange(BOOT)[:, None], draws), 1.)
    return counts


def paired(a, b, w):
    """Rows are in (sorted instance, rep) order. b is the cost denominator."""
    pct, diff, feas_delta = [], [], []
    both = 0
    for i in range(0, len(a), 3):
        pairs = list(zip(a[i:i+3], b[i:i+3]))
        common = [(x["cost"], y["cost"]) for x, y in pairs if x["feasible"] and y["feasible"]]
        both += len(common)
        pct.append(mean(100*(x-y)/y for x, y in common) if common else np.nan)
        diff.append(mean(x-y for x, y in common) if common else np.nan)
        feas_delta.append(100*mean(int(x["feasible"])-int(y["feasible"]) for x, y in pairs))
    good = np.isfinite(pct)
    use = int(good.sum())
    values = np.nan_to_num(np.column_stack((pct, diff, feas_delta)))
    # As in v5, avoid loading another threaded BLAS runtime during pytest.
    draws = np.einsum("ij,jk->ik", w, values, optimize=False)
    denom = w[:, good].sum(axis=1)
    ok = denom > 0
    summary = dict(both=both, used=use, valid_draws=int(ok.sum()))
    for j, label in enumerate(("pct", "absolute", "feasibility_pp")):
        if j == 2:
            means = draws[:, j] / len(good)
            point = mean(feas_delta)
        elif use:
            means = draws[ok, j] / denom[ok]
            point = float(values[good, j].mean())
        else:
            summary[label] = summary[label+"_lo"] = summary[label+"_hi"] = None
            continue
        summary[label] = point
        summary[label+"_lo"], summary[label+"_hi"] = map(float, np.percentile(means, [2.5, 97.5]))
    return summary


def metrics(rows):
    good = [r for r in rows if r["feasible"]]
    out = dict(n=len(rows), feasible=len(good), rate=100*len(good)/len(rows))
    for key in ("cpu", "wall", "final_cpu", "final_wall", "search_cpu", "search_overrun",
                "extra", "r_max", "ra_cpu", "ra_wall", "ra_calls", "ra_accepted",
                "ra_overrun", "extra_ra_cpu", "extra_ra_wall", "r1_cpu", "r1_wall", "r1_removed"):
        vals = [float(x[key]) for x in rows if x.get(key) is not None]
        if vals:
            out[key] = mean(vals)
            out[key+"_sum"] = sum(vals)
            out[key+"_max"] = max(vals)
    for key in ("cost", "r_max", "extra"):
        vals = [x[key] for x in good]
        out[key+"_feasible"] = mean(vals) if vals else None
    out["returned"] = sum(x["solution"] is not None for x in rows)
    if "ra_reason" in rows[0]:
        out["stops"] = dict(Counter(r["ra_reason"] for r in rows))
        out["extra_grants"] = sum(x["extra_granted"] for x in rows)
    return out


def calibration(curves):
    valid = [x for x in curves if x["events"]]
    first = [x["events"][0][0]/x["n"] for x in valid]
    last = [x["events"][-1][0]/x["n"] for x in valid]
    data = dict(runs=len(curves), successes=len(valid), by_c={})
    data["first_cpu_median"] = float(np.median([x["events"][0][0] for x in valid])) if valid else None
    data["first_by_0.01"] = sum(v <= .01 for v in first)
    for label, series in (("first_per_task", first), ("last_per_task", last)):
        data[label] = [float(v) for v in np.percentile(series, [10, 50, 90])] if series else []
    for c in RATES:
        data["by_c"][c] = dict(first=sum(x <= c for x in first),
                               last=sum(x <= c for x in last),
                               finished=sum(x["completed"] and x["end"] <= round(c*x["n"], 9)
                                            for x in curves))
    return data


def strata(cases):
    for group in ("all", "small", "medium60"):
        subset = sorted(i for i, e in cases.items() if group == "all" or e["group"] == group)
        yield group, subset
        for dim in ("sla", "workflow"):
            for value in sorted({cases[i][dim] for i in subset}):
                yield f"{group}/{dim}/{value}", [i for i in subset if cases[i][dim] == value]


def summarize(index, cases):
    groups = {}
    for label, ids in strata(cases):
        w = weights(len(ids))
        groups[label] = {}
        for c in RATES:
            table, comparison = {}, {}
            rc = [index[i, RC, rep, c] for i in ids for rep in range(3)]
            table[RC] = metrics(rc)
            for m in METHODS[1:]:
                single = m.split("+")[0] in CONSTRUCTIVE
                raw = ([index[i, m, None, None] for i in ids] if single else
                       [index[i, m, rep, c] for i in ids for rep in range(3)])
                table[m] = metrics(raw)
                paired_rows = [r for r in raw for _ in range(3)] if single else raw
                comparison[m] = paired(rc, paired_rows, w)
            strongest = min((m+"+RA" for m in BASE), key=lambda m: (
                -table[m]["rate"], table[m]["cost_feasible"] or math.inf, m))
            groups[label][c] = dict(methods=table, rc_minus_baseline=comparison,
                                    strongest_ra=strongest)
    return groups


def main(out):
    check(not (out/"STOP.json").exists(), "stopped")
    rows, index, curves, cases = records(out)
    summary = dict(samples=len(rows), step_cpu=STEP, rates=RATES, extra_ra_cap=EXTRA_RA_CPU,
                   bootstrap=BOOT, seed=2026, calibration={}, groups=summarize(index, cases))
    summary["exact_batches"] = {
        w: {c: metrics([r for r in rows if r["method"] == "RA-MOMA-exact"
                        and r["workers"] == w and r["c"] == c]) for c in RATES}
        for w in sorted({r["workers"] for r in rows if r["method"] == "RA-MOMA-exact"})}
    # Only RA-MOMA-exact switched concurrency. Contrast methods on identical
    # cases within each batch, never as an unpaired serial/parallel speedup.
    for workers, batch in summary["exact_batches"].items():
        ids = sorted(i for i in cases if index[i, "RA-MOMA-exact", 0, RATES[0]]["workers"] == workers)
        w = weights(len(ids))
        for c in RATES:
            same = {name: [index[i, name, r, c] for i in ids for r in range(3)]
                    for name in (RC, "RA-MOMA", "RA-MOMA+RA", "RA-MOMA-exact")}
            batch[c]["same_cases"] = {name: metrics(values) for name, values in same.items()}
            batch[c]["rc_minus_exact"] = paired(same[RC], same["RA-MOMA-exact"], w)
            batch[c]["incomplete_initial"] = sum(x["generation"] == -1 for x in same["RA-MOMA-exact"])
    for g in ("all", "small", "medium60"):
        summary["calibration"][g] = calibration(
            [x for x in curves if g == "all" or x["group"] == g])
    with (out/"runs.csv").open("x", encoding="utf8", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_curves(out/"anytime.csv", curves, index)
    with (out/"summary.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2, allow_nan=False)
    with (out/"groups.csv").open("x", encoding="utf8", newline="") as f:
        fields = ["stratum", "c", "method", "n", "feasible", "rate", "cost_feasible",
                  "r_max_feasible", "extra_feasible", "cpu", "wall", "final_cpu", "final_wall",
                  "extra_ra_cpu", "already_feasible", "repaired", "deadline", "no_candidate",
                  "budget", "both", "used", "pct", "pct_lo", "pct_hi", "feasibility_pp"]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for group, rates in summary["groups"].items():
            for c, data in rates.items():
                for method, stats in data["methods"].items():
                    row = dict(stats, stratum=group, c=c, method=method)
                    if "stops" in stats:
                        for key in ("already_feasible", "deadline", "no_candidate", "budget"):
                            row[key] = stats["stops"].get(key, 0)
                        row["repaired"] = stats["stops"].get("feasible", 0)
                    row.update(data["rc_minus_baseline"].get(method, {}))
                    writer.writerow(row)
    print(summary["calibration"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    main(parser.parse_args().out)
