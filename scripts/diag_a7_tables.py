"""Summary tables, no scheduler calls. Run after diag_a7.py supplement."""
from diag_a7 import OUT, RATES, RC, encode, logs
from collections import Counter, defaultdict
import csv
import gzip
from itertools import product
import json
from statistics import mean, median
import numpy as np

PARTS = ("primary", "backup", "comm", "reserve", "recovery")
SLAS = ["all", "tight", "medium", "loose"]
SIZES = ["all", "small", "medium", "real_medium", "medium60"]


def table(name, rows):
    with (OUT/(name+".csv")).open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def intervals(rows, unit):
    if not rows:
        return [None]*4
    blocks = defaultdict(list)
    for x in rows:
        blocks[x[unit]].append(x["gap_pct"])
    # Order by first member in the iid/offset-sorted sample. All eligible
    # repetitions of a sampled block move together. Padding never gets a vote.
    n = len(blocks)
    data = np.full((n, max(map(len, blocks.values()))), np.nan)
    for i, block in enumerate(blocks.values()):
        data[i, :len(block)] = block
    draw = np.random.default_rng(2026).integers(n, size=(20000, n))
    v = data[draw].reshape(20000, -1)
    return [*np.percentile(np.nanmean(v, axis=1), [2.5, 97.5]),
            *np.percentile(np.nanmedian(v, axis=1), [2.5, 97.5])]


def describe(group, **keys):
    x = [d["gap_pct"] for d in group]
    row = dict(**keys, pairs=len(group), instances=len({d["iid"] for d in group}),
               clusters=len({d["cluster"] for d in group}), identical=sum(d["identical"] for d in group),
               canonical_equal=sum(d["canonical_equal"] for d in group),
               mean_pct=mean(x) if x else None, median_pct=median(x) if x else None)
    for unit in ["cluster", "iid"]:
        for k, v in zip(["mean_low", "mean_high", "median_low", "median_high"], intervals(group, unit)):
            row[unit+"_"+k] = v
    return row


def cost(pairs, fixed):
    common = []
    for (iid, off, c), (r, a) in sorted(pairs.items()):
        if not (r["feasible"] and a["feasible"]):
            continue
        u, v = (fixed[iid, off, m]["init"] for m in [RC, "A7"])
        row = dict(c=c, iid=iid, offset=off, cluster=r["cluster"], group=r["group"], sla=r["sla"],
                   scale="small" if r["group"] == "small" else "medium", active=r["active"],
                   same_init=u["ordered"] == v["ordered"], same_source=u["source"] == v["source"],
                   identical=encode(r["dep"]) == encode(a["dep"]), canonical_equal=r["solution"] == a["solution"],
                   RC=r["cost"], A7=a["cost"], gap=a["cost"]-r["cost"])
        for k in PARTS:
            row[k] = a[k]-r[k]
        assert abs(sum(row[k] for k in PARTS)-row["gap"]) < 1e-8
        for k in ("gap", *PARTS):
            row[k+"_pct"] = row[k]/r["cost"]*100
        row.update(c0_d=a["c_base"]/a["deadline"]-r["c_base"]/r["deadline"],
                   margin=a["margin"]-r["margin"])
        common.append(row)
    table("pairs", common)
    d1, d2, init = [], [], []
    for c in RATES:
        rows = [r for r in common if r["c"] == c]
        for key, value in product(["same_init", "same_source"], [True, False]):
            init.append(describe([x for x in rows if x[key] == value], c=c, comparison=key, same=value))
        for category in ["all", "0", "1+"]:
            g = [x for x in rows if category == "all" or bool(x["active"]) == (category == "1+")]
            for sla, size in product(SLAS, SIZES):
                sub = [x for x in g if sla in ("all", x["sla"]) and size in ("all", x["scale"], x["group"])]
                d1.append(describe(sub, c=c, active=category, sla=sla, size=size))
            res = dict(c=c, active=category, pairs=len(g))
            for key in ["gap", *PARTS, "c0_d", "margin", *[k+"_pct" for k in ("gap", *PARTS)]]:
                res[key] = mean(x[key] for x in g) if g else None
            d2.append(res)
    table("D1", d1)
    table("D2", d2)
    table("D4_groups", init)


def timed(pairs):
    summary, curves = [], []
    for c in RATES:
        rows = [v for k, v in sorted(pairs.items()) if k[-1] == c]
        for subset in ("all", "common"):
            group = [x for x in rows if subset == "all" or all(r["feasible"] for r in x)]
            for i, m in enumerate([RC, "A7"]):
                v = [x[i] for x in group]
                res = dict(c=c, sample=subset, method=m, runs=len(v), feasible=sum(x["feasible"] for x in v))
                for key, values in dict(rounds=[x["rounds"] for x in v], iterations=[x["iterations"] for x in v],
                                        first_cpu=[x["first_confirmed_cpu"] for x in v if x["feasible"]],
                                        events=[len(x["improvements"]) for x in v],
                                        last_cpu=[x["improvements"][-1]["cpu"] for x in v if x["feasible"]],
                                        r1_calls=[x["r1_calls"] for x in v],
                                        r1_removed=[x["r1_removed"] for x in v]).items():
                    res[key+"_mean"], res[key+"_median"] = mean(values), median(values)
                summary.append(res)
        for frac in [.1, .25, .5, 1.]:
            pts = []
            for group in rows:
                ab = [next((e["cost"] for e in reversed(r["improvements"])
                            if e["cpu"] <= frac*r["budget"]), None) for r in group]
                if None not in ab:
                    pts.append(ab)
            res = dict(c=c, frac=frac, pairs=len(pts))
            for name, v in zip(["RC", "A7", "gap_pct"], [*zip(*pts), [(a-r)/r*100 for r,a in pts]]):
                res[name+"_mean"], res[name+"_median"] = mean(v), median(v)
            curves.append(res)
    table("D3", summary)
    table("D3_anytime", curves)


def discord(pairs, fixed):
    rows = []
    for (iid, off, c), (r, a) in sorted(pairs.items(), key=lambda x: x[0][::-1]):
        if r["feasible"] == a["feasible"]:
            continue
        f = fixed[iid, off, "A7"]
        limit = a["full_verifications"]+a["early_rejections"]
        # The K2 counts index ordered cache misses. The first round was
        # checked call by call. No inference on keys beyond that prefix.
        take = [x for x in f["rejected"] if x[0] <= limit]
        assert len(f["rejected"]) == f["early"] and len(take) == min(a["early_rejections"], f["early"])
        cnt = Counter(x[1] for x in take)
        ids = [int(k) for k, mode in r["dep"]["mode"].items() if mode] if r["dep"] else None
        rows.append(dict(c=c, iid=iid, offset=off, group=r["group"], n=r["n"], sla=r["sla"],
                         feasible="RC" if r["feasible"] else "A7", active=r["active"], task_ids=ids,
                         worst=r["worst_kind"], margin=r["margin"], full=a["full_verifications"],
                         early=a["early_rejections"], covered=len(take), unknown=a["early_rejections"]-len(take),
                         task=cnt["task"], node=cnt["node"], link=cnt["link"],
                         covered_min_excess=min((x[2] for x in take), default=None)))
    table("D5", rows)


def fixed_stats(fixed):
    runs, init, operators, totals, controls = [], [], [], [], []
    for (iid, off, m), f in sorted(fixed.items()):
        key = dict(iid=iid, offset=off, method=m)
        init.append(dict(**key, **f["init"], hybrid_active=f["candidates"][0]["active"]))
        assert f["init"] == fixed[iid, 200, m]["init"]
        if "control" in f:
            controls.append(dict(**key, off_cpu=f["control"]["cpu"], on_cpu=f["cpu"],
                                 disabled=f["control"]["signature"], enabled=f["signature"]))
        events, steps = f["events"], f["steps"]
        changes = [b for a, b in zip(events, events[1:]) if a["active"] and not b["active"]]
        runs.append(dict(**key, steps=len(steps), accepted=sum(x["accept"] for x in steps),
                         accepted_active=sum(x["accept"] and x["after_move"] > 0 for x in steps),
                         first_step=events[0]["step"] if events else None,
                         first_active=events[0]["active"] if events else None,
                         search_switches=sum(not e["r1"] for e in changes),
                         r1_switches=sum(e["r1"] for e in changes), r1_calls=f["r1"][0],
                         deleted=f["r1"][1], last_active=events[-1]["active"] if events else None,
                         search_cpu_with_final=f["cpu"], total_cpu=f["total_cpu"]))
        groups = defaultdict(list)
        for s in steps:
            related = s["destroy"] == "over_backup" or s["repair"] in ("active_enhance", "passive_downgrade")
            for name in ("all", s["destroy"], s["repair"], "related" if related else "other"):
                groups[name].append(s)
        for name, rows in groups.items():
            operators.append(dict(**key, op=name, selected=len(rows), accepted=sum(s["accept"] for s in rows),
                                  objective=sum(s["objective"] for s in rows),
                                  exact=sum(s["exact"] for s in rows), first=sum(s["first"] for s in rows),
                                  empty_destroy=sum(not s["removed"] for s in rows)))
    for m in [RC, "A7"]:
        for op in sorted({x["op"] for x in operators}):
            subset = [x for x in operators if x["method"] == m and x["op"] == op]
            totals.append(dict(method=m, op=op, **{k: sum(x[k] for x in subset) for k in
                               ["selected", "accepted", "objective", "exact", "first", "empty_destroy"]}))
    table("controls", controls)
    table("D4", init)
    table("D6_runs", runs)
    table("D6_ops", operators)
    table("D6", totals)


if __name__ == "__main__":
    pairs, jobs = logs()
    fixed = {}
    for j in jobs:
        iid, off, m = j["case"]["iid"], j["off"], j["method"]
        p = OUT/"fixed"/f"{iid}_{off}_{m}.json.gz"
        f = json.loads(gzip.decompress(p.read_bytes()))
        assert (iid, off, m) == (f["iid"], f["offset"], f["method"])
        fixed[iid, off, m] = f
    fixed_stats(fixed)
    timed(pairs)
    discord(pairs, fixed)
    cost(pairs, fixed)
