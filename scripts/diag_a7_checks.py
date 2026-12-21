"""Additional K3 checks on existing logs and the 11-cluster bootstrap."""
from diag_a7 import K, OUT, RC, checked, logs
from diag_a7_tables import table
import csv
import gzip
import json
import math
from itertools import combinations_with_replacement
import numpy as np


def distribution():
    with (OUT/"pairs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["c"] == "2.0" and r["active"] == "0"]
    groups = sorted({r["cluster"] for r in rows})
    values = [[float(r["gap_pct"]) for r in rows if r["cluster"] == k] for k in groups]
    assert len(values) == 11 and all(len(x) == 3 for x in values)
    # Every multiset has probability proportional to its number of orderings.
    n = len(values)
    picks = np.array(list(combinations_with_replacement(range(n), n)), dtype=np.int16)
    prices = np.mean(values, axis=1)[picks].mean(axis=1)
    denom = np.ones(len(picks), dtype=np.int64)
    factorials = np.array([math.factorial(i) for i in range(n+1)])
    for i in range(n):
        denom *= factorials[(picks == i).sum(axis=1)]
    weights = math.factorial(n)//denom
    assert weights.sum() == n**n
    order = prices.argsort()
    cdf = np.cumsum(weights[order])/n**n
    low, high = prices[order[np.searchsorted(cdf, [.025, .975])]]
    return dict(n=n, multisets=len(picks), sequences=n**n, low_pct=low, high_pct=high,
                nonnegative_mass=weights[prices >= 0].sum()/n**n)


def evidence():
    pairs, jobs = logs()
    r1, runs = [], []
    for j in jobs:
        iid, off, m = j["case"]["iid"], j["off"], j["method"]
        runs.append(json.loads(gzip.decompress((OUT/"fixed"/f"{iid}_{off}_{m}.json.gz").read_bytes())))
    for i, j in enumerate(json.loads(checked(K/"run/dispatch.json"))["jobs"]):
        key = (j["case"]["iid"], j["offset"], 2.)
        if j["base"] != RC or key not in pairs:
            continue
        r, a = pairs[key]
        if not (r["active"] and r["feasible"] and a["feasible"]):
            continue
        h = json.loads(gzip.decompress(checked(K/f"run/attempts/{i:05d}-1.json.gz")))["history"]
        rd = h["rounds"][r["best_round"]-1]
        span, = [s for s in h["r1_spans"] if s["seed"] == rd["seed"]]
        assert rd["events"][-1]["cost"] == r["cost"] and span["end"] <= r["budget"]
        r1.append(dict(iid=r["iid"], offset=r["offset"], best_round=r["best_round"],
                       active_ids=[i for i,b in r["dep"]["mode"].items() if b],
                       RC=r["cost"], A7=a["cost"], calls=span["calls"], removed=span["removed"]))
    table("D2_winning_round", r1)
    return dict(cpu_on_with_final=sum(x["cpu"] for x in runs),
                cpu_off_with_final=sum(x.get("control", {}).get("cpu", 0) for x in runs),
                cpu_on_total=sum(x["total_cpu"] for x in runs),
                rejected_checked=sum(len(x["rejected"]) for x in runs),
                checks=sum(x["checks"] for x in runs), events=sum(len(x["events"]) for x in runs),
                k2_first_seconds=sum(j["ref"]["end"] for j in jobs))


if __name__ == "__main__":
    with (OUT/"checks.json").open("x") as f:
        json.dump(dict(audit=evidence(), exact_bootstrap=distribution()), f, indent=2)
