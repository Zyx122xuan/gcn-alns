"""Task X analysis. Only accepts the caller's verified rows, never runs a solver."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from html import escape
import io
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

V33 = "V3.3"
F150, F50 = "RA-MOMA-F150+R1", "RA-MOMA-F50+R1"
BA = "BA-HEFT-Best-of-Three"
BASELINES = (F150, F50, "Longest-First-Search+R1", BA)
METHODS = (V33, *BASELINES)
BEST = "Cheapest-baseline"
TIERS = ("tight", "medium", "loose")
MARGINS = {"dry": (0, 20), "formal": (0, 10, 20)}
SCENARIOS = {
    (0, 0): "cpu_1.05", (0, 1): "cpu_1.10", (0, 2): "cpu_1.20",
    (1, 0): "uniform_10", (2, 0): "uniform_20", (3, 0): "lognormal",
    (4, 0): "bandwidth_0.8", (4, 1): "bandwidth_0.5", (5, 0): "recovery_2",
}
MAIN = (2, 0)
COUNTS = {k: 10 if k[0] in (1, 2, 3) else 1 for k in SCENARIOS}
DRAW_KEYS = {(s, b, d) for (s, b), count in COUNTS.items() for d in range(count)}
BINS = ("neither", "d_only", "w_only", "both")
HYPOTHESES = {"R1": (20, 20, BEST), "R2": (20, 0, BA), "R3": (20, 20, F50)}
REPS = 20_000
RNG = 2026


def require(ok, *where):
    if not ok:
        raise ValueError(*where)


def mean(values):
    observed = [x for x in values if x is not None]
    return fmean(observed) if observed else None


def pct(num, den):
    return 100 * num / den if den else None


def seeds(panel, method, *, small=False):
    if method == BA:
        return (None,)
    if panel == "dry":
        return (1901,)
    return (2101, 2102, 2103) if small else (2101, 2102)


def check_score(row, small=False):
    price = row["cost"]
    valid = (price is not None and math.isfinite(price) and (price >= 0 if small else price > 0))
    require(type(row["feasible"]) is bool and (valid if row["feasible"] else price is None),
            "score", row["iid"], row["method"], row["seed"])


def replay_counts(record):
    """Only planned runs have replay outcomes. Failed plans contribute implicit zero rates."""
    draws = record["draws"]
    expected = DRAW_KEYS if record["feasible"] else set()
    require(len(draws) == len(expected) and {(r["s"], r["b"], r["d"]) for r in draws} == expected,
            "scenario coverage", record["iid"], record["method"], record["seed"])
    counts = {k: Counter() for k in SCENARIOS}
    for r in draws:
        d, w = r["d_exceeded"], r["w_exceeded"]
        normal, guaranteed = r["normal"], r["guaranteed"]
        require(all(type(v) is bool for v in (d, w, normal, guaranteed)) and
                guaranteed == (not d and not w) and (normal or d), "execution flags", record["iid"])
        require(0 <= r["c_base"] <= r["c_worst"] and r["r_max"] >= 0 and r["overrun"] >= 0
                and math.isinf(r["c_worst"]) == math.isinf(r["overrun"])
                and (not math.isinf(r["c_worst"]) or d) and (not math.isinf(r["r_max"]) or w),
                "execution measurements", record["iid"])
        c = counts[r["s"], r["b"]]
        c["normal"] += normal
        c[BINS[int(d) + 2 * int(w)]] += 1
        c["overrun"] += r["overrun"]
        c["infinite"] += math.isinf(r["overrun"])
    return counts


def robust_panel(rows, panel):
    meta, by_run, identities = {}, {}, {}
    margins = MARGINS[panel]
    for r in rows:
        i, m, method, seed = r["i"], r["m"], r["method"], r["seed"]
        key = i, m, method, seed
        require(method in METHODS and m in margins and seed in seeds(panel, method)
                and key not in by_run, "unexpected or duplicate run", key)
        desc = {k: r[k] for k in ("iid", "i", "w", "g", "graph", "family", "sla", "n")}
        require(desc["sla"] in TIERS and meta.setdefault(i, desc) == desc
                and identities.setdefault(r["graph"], (r["w"], r["g"], r["family"], r["n"]))
                == (r["w"], r["g"], r["family"], r["n"]), "metadata", key)
        check_score(r)
        by_run[key] = r["cost"], replay_counts(r)
    n, graphs, families = (15, 5, 4) if panel == "dry" else (198, 22, 13)
    require(set(meta) == set(range(n)) and len({x["iid"] for x in meta.values()}) == n
            and len(identities) == graphs and len({x["family"] for x in meta.values()}) == families,
            "panel coverage")
    multiplicity = 1 if panel == "dry" else 3
    require(Counter((x["graph"], x["sla"]) for x in meta.values()) ==
            {(g, t): multiplicity for g in identities for t in TIERS}, "graph/SLA coverage")
    cells = {}
    for i in range(n):
        for m in margins:
            for method in METHODS:
                prices, totals = {}, {k: Counter() for k in SCENARIOS}
                for s in seeds(panel, method):
                    key = i, m, method, s
                    require(key in by_run, "missing run", key)
                    price, counts = by_run[key]
                    if price is not None:
                        prices[s] = price
                        for k in SCENARIOS:
                            totals[k].update(counts[k])
                cells[i, m, method] = dict(seeds=seeds(panel, method), prices=prices,
                                           cost=mean(prices.values()), totals=totals)
    return dict(sorted(meta.items())), cells


def strata(meta):
    yield "all", "all", list(meta)
    for field, levels in (("sla", TIERS), ("size", ("<75", ">=75")),
                          ("family", sorted({x["family"] for x in meta.values()}))):
        for level in levels:
            def group(x):
                return ("<75" if x["n"] < 75 else ">=75") if field == "size" else x[field]
            yield field, level, [i for i, x in meta.items() if group(x) == level]


def method_stats(cases):
    """Mean ratios use equal instances. The four outcome counts use actual replays."""
    attempted = sum(len(c["seeds"]) for c in cases)
    planned = sum(len(c["prices"]) for c in cases)
    covered = sum(bool(c["prices"]) for c in cases)
    common = dict(instances=len(cases), attempts=attempted, planned=planned,
                  planning_failures=attempted - planned, priced_instances=covered,
                  plan_pct=pct(planned, attempted), nominal_cost=mean(c["cost"] for c in cases))
    for k, label in SCENARIOS.items():
        pooled = Counter()
        overrun = []
        for c in cases:
            outcomes = c["totals"][k]
            pooled.update(outcomes)
            if c["prices"]:
                overrun.append(outcomes["overrun"] / (len(c["prices"]) * COUNTS[k]))
        actual = planned * COUNTS[k]
        slots = attempted * COUNTS[k]
        require(sum(pooled[x] for x in BINS) == actual, "outcome partition", label)
        row = dict(**common, s=k[0], b=k[1], scenario=label, draws_per_run=COUNTS[k],
                   rate_denominator=slots, replays=actual, normal=pooled["normal"],
                   normal_pct=pct(pooled["normal"], slots), guaranteed=pooled["neither"],
                   guarantee_pct=pct(pooled["neither"], slots), overrun_instances=len(overrun),
                   mean_overrun=mean(overrun), infinite_overruns=pooled["infinite"])
        for flag in BINS:
            row[flag] = pooled[flag]
            row[flag + "_pct_of_replays"] = pct(pooled[flag], actual)
        yield row


def winner(cells, i, m):
    eligible = [method for method in BASELINES if cells[i, m, method]["prices"]]
    return min(eligible, key=lambda method: cells[i, m, method]["cost"], default=None)


def pair(left, right):
    """A deterministic control is reused once per V3.3 seed. Never impute a price."""
    n = len(left["seeds"])
    shared = []
    if right:
        for s, price in left["prices"].items():
            control = right["prices"].get(None if right["seeds"] == (None,) else s)
            if control is not None:
                shared.append((s, price, control))
    v = mean(x[1] for x in shared)
    b = mean(x[2] for x in shared)
    factor = n // len(right["seeds"]) if right else 0
    out = dict(seeds=n, pairs=len(shared), unpaired=n - len(shared),
               paired_seeds=" ".join(str(x[0]) for x in shared), v33_cost=v, control_cost=b,
               cost_pct=100 * (v - b) / b if shared else None,
               plan_gap=len(left["prices"]) - (factor * len(right["prices"]) if right else 0))
    for k, name in SCENARIOS.items():
        for field, metric in (("neither", "guarantee"), ("normal", "normal")):
            out[f"{name}_{metric}_gap"] = left["totals"][k][field] - (
                factor * right["totals"][k][field] if right else 0)
    return out


def design(margins):
    for m in margins:
        for method in (*BASELINES, BEST):
            yield m, m, method
        if m:
            yield m, 0, BA
            yield m, 0, V33


def paired_records(meta, cells, contrast):
    m, base_m, method = contrast
    rows = {}
    for i, x in meta.items():
        actual = winner(cells, i, base_m) if method == BEST else method
        right = cells.get((i, base_m, actual))
        rows[i] = dict(**x, v33_m=m, control_m=base_m, control=method, selected=actual,
                       selected_all_success_cost=right["cost"] if right else None,
                       **pair(cells[i, m, V33], right))
    return rows


def effect(rows):
    possible = sum(r["seeds"] for r in rows)
    matched = sum(r["pairs"] for r in rows)
    covered = sum(bool(r["pairs"]) for r in rows)
    out = dict(instances=len(rows), matched_instances=covered, unmatched_instances=len(rows)-covered,
               pairs=matched, unpaired=possible-matched, cost_pct=mean(r["cost_pct"] for r in rows),
               plan_pp=pct(sum(r["plan_gap"] for r in rows), possible))
    for k, name in SCENARIOS.items():
        for metric in ("guarantee", "normal"):
            field = f"{name}_{metric}"
            out[field + "_pp"] = pct(sum(r[field + "_gap"] for r in rows), possible * COUNTS[k])
    return out


def transitions(meta, cells, margins, stratum, level):
    summary, losses = [], []
    for m in margins[1:]:
        for method in METHODS:
            counts, cases = Counter(), set()
            for i, x in meta.items():
                old, new = cells[i, 0, method], cells[i, m, method]
                for seed in old["seeds"]:
                    a, b = seed in old["prices"], seed in new["prices"]
                    counts[a, b] += 1
                    if a and not b:
                        cases.add(i)
                        if stratum == "all":
                            losses.append(dict(kind="loss", method=method, m=m, seed=seed, **x))
            summary.append(dict(stratum=stratum, level=level, method=method, m=m,
                                instances=len(meta), attempts=sum(counts.values()),
                                kept=counts[True, True], lost=counts[True, False],
                                gained=counts[False, True], failed_both=counts[False, False],
                                loss_instances=len(cases)))
    coverage = [dict(kind="coverage", method=r["method"], m=r["m"], loss_instances=r["loss_instances"],
                     lost=r["lost"]) for r in summary if stratum == "all"]
    return summary, coverage + losses


def cluster_draws(meta, cluster):
    """W's generator, label ordering and cluster multiplicities, shared by all contrasts."""
    keys = sorted({x[cluster] for x in meta.values()}, key=str)
    indices = np.random.default_rng(RNG).integers(len(keys), size=(REPS, len(keys)))
    return keys, np.column_stack([(indices == j).sum(axis=1) for j in range(len(keys))])


def interval(rows, cluster, keys, weights):
    # Keep integral gaps to avoid rounding a strict percentage-point threshold.
    totals = defaultdict(lambda: [0, 0, 0, 0., 0])
    for r in sorted(rows, key=lambda x: x["iid"]):
        v = totals[r[cluster]]
        v[0] += r["seeds"]
        v[1] += r["plan_gap"]
        v[2] += r["uniform_20_guarantee_gap"]
        if r["cost_pct"] is not None:
            v[3] += r["cost_pct"]
            v[4] += 1
    sample = weights @ np.array([totals[k] for k in keys])
    valid = sample[:, 4] > 0
    metrics = dict(plan=100 * sample[:, 1] / sample[:, 0],
                   guarantee=100 * sample[:, 2] / (sample[:, 0] * COUNTS[MAIN]),
                   cost=sample[valid, 3] / sample[valid, 4])
    out = dict(cluster=cluster, clusters=len(keys), draws=len(weights), seed=RNG, confidence=.95,
               cost_valid_draws=len(metrics["cost"]), cost_undefined_draws=len(weights) - len(metrics["cost"]))
    p = (1 - out["confidence"]) / 2
    for metric, values in metrics.items():
        unit = "pct" if metric == "cost" else "pp"
        low, high = np.quantile(values, (p, 1-p), method="linear").tolist() if len(values) else (None, None)
        out[f"{metric}_low_{unit}"] = low
        out[f"{metric}_high_{unit}"] = high
    return out


def gate(h, ci):
    metric = {"R1": None, "R2": "guarantee", "R3": "plan"}[h]
    price = ci["cost_high_pct"]
    rate_ok = ci[metric + "_low_pp"] > -2 if metric else None
    cost_ok = price < 0 if price is not None else None
    return dict(rate_metric=metric, rate_pass=rate_ok, cost_pass=cost_ok,
                numeric_pass=cost_ok and (not metric or rate_ok))


def hypotheses(meta, contrasts, panel):
    rows, results = [], {}
    for cluster in ("graph", "family"):
        keys, weights = cluster_draws(meta, cluster)
        results[cluster] = {}
        for h, key in HYPOTHESES.items():
            pairs = list(contrasts[key].values())
            ci = interval(pairs, cluster, keys, weights)
            test = gate(h, ci)
            results[cluster][h] = test["numeric_pass"]
            rows.append(dict(panel=panel, hypothesis=h, v33_m=key[0], control_m=key[1], control=key[2],
                             **effect(pairs), **ci, **test))
    disagree = [h for h in HYPOTHESES if results["graph"][h] != results["family"][h]]
    for r in rows:
        r["family_disagrees"] = r["hypothesis"] in disagree
        r["formal_graph_pass"] = (r["numeric_pass"]
                                  if panel == "formal" and r["cluster"] == "graph" else None)
    passed = all(results["graph"][h] is True for h in ("R1", "R2"))
    return rows, dict(panel=panel, dry_run=panel == "dry", graph_numeric=results["graph"],
                      family_numeric=results["family"], family_disagreements=disagree,
                      primary_pass=passed if panel == "formal" else None)


def robust_tables(robust, panel):
    meta, cells = robust_panel(robust, panel)
    margins = MARGINS[panel]
    contrasts = {c: paired_records(meta, cells, c) for c in design(margins)}
    measures, effects, coverage, changes, losses = [], [], [], [], []
    for dimension, level, ids in strata(meta):
        key = dict(stratum=dimension, level=level)
        for m in (0, 10, 20):
            coverage.append(dict(**key, m=m, included=m in margins,
                                 instances=len(ids) if m in margins else 0,
                                 runs=sum(len(cells[i, m, method]["seeds"]) for i in ids
                                          for method in METHODS) if m in margins else 0))
            if m not in margins:
                continue
            for method in METHODS:
                stats = method_stats([cells[i, m, method] for i in ids])
                measures.extend(dict(**key, m=m, method=method, **r) for r in stats)
        for (m, ref, method), group in contrasts.items():
            effects.append(dict(**key, v33_m=m, control_m=ref, control=method,
                                **effect([group[i] for i in ids])))
        summary, detail = transitions({i: meta[i] for i in ids}, cells, margins, **key)
        changes.extend(summary)
        losses.extend(detail)
    tests, decision = hypotheses(meta, contrasts, panel)
    decision.update(instances=len(meta), margins=list(margins), runs=len(robust),
                    planned=sum(r["feasible"] for r in robust),
                    planning_failures=sum(not r["feasible"] for r in robust),
                    replays=sum(len(r["draws"]) for r in robust),
                    infinite_overruns=sum(math.isinf(x["overrun"]) for r in robust for x in r["draws"]))
    failures = [dict(kind="coverage", count=decision["planning_failures"])]
    failures.extend(dict(kind="failure", **x, m=m, method=method, seed=s)
                    for i, x in meta.items() for m in margins for method in METHODS
                    for s in cells[i, m, method]["seeds"] if s not in cells[i, m, method]["prices"])
    tables = dict(coverage=coverage, scenarios=measures, effects=effects, hypotheses=tests,
                  failed_plans=failures,
                  paired=[r for group in contrasts.values() for r in group.values()],
                  transitions=changes, lost_plans=losses)
    return tables, decision


def proof_category(status):
    return status if status in ("optimal", "infeasible") else "unproven"


def gap_record(r, proof):
    """Only canonical prices can be compared to the ordered-search optimum."""
    price = r["cost"]
    optimum = proof["cost"] if proof["status"] == "optimal" else None
    gap = hit = None
    if proof["status"] == "infeasible":
        require(not r["feasible"], "solution on proven infeasible instance", r)
    if optimum is not None:
        hit = False
        if r["feasible"]:
            require(price >= optimum, "canonical price below proved optimum", r, optimum)
            if optimum == 0:
                hit = price == 0
            else:
                gap = price / optimum - 1
                hit = gap <= 0.0001
    return dict(iid=r["iid"], n=r["n"], sla=r["sla"], method=r["method"], seed=r["seed"],
                status=proof["status"], optimal_cost=optimum, feasible=r["feasible"],
                original_cost=r["original_cost"], cost=price, gap=gap, hit=hit,
                zero_cost_hit=optimum == 0 and hit)


def gap_summary(rows):
    eligible = [r for r in rows if r["status"] == "optimal"]
    successes = sum(r["feasible"] for r in eligible)
    hits = sum(r["hit"] for r in eligible)
    gaps = [r["gap"] for r in eligible if r["gap"] is not None]
    med, p95 = (np.quantile(gaps, [.5, .95], method="linear").tolist() if gaps else (None, None))
    return dict(instances=len({r["iid"] for r in rows}), all_attempts=len(rows),
                all_planned=sum(r["feasible"] for r in rows),
                optimal_instances=len({r["iid"] for r in eligible}), eligible_attempts=len(eligible),
                eligible_planned=successes, missed_feasible=len(eligible)-successes, gap_count=len(gaps),
                mean_gap=mean(gaps), median_gap=med, p95_gap=p95, max_gap=max(gaps, default=None),
                zero_optimum_attempts=sum(r["optimal_cost"] == 0 for r in eligible),
                zero_cost_hits=sum(r["zero_cost_hit"] for r in eligible),
                hits=hits, hit_pct_all=pct(hits, len(eligible)), hit_pct_planned=pct(hits, successes))


def small_tables(small, proofs, panel):
    expected = 26 if panel == "formal" else 1
    index = {}
    for p in proofs:
        iid = p["iid"]
        require(iid not in index and p["status"], "invalid proof", iid)
        if p["status"] == "optimal":
            require(p["cost"] is not None and math.isfinite(p["cost"]) and p["cost"] >= 0,
                    "invalid optimum", iid)
        index[iid] = {k: p[k] for k in ("iid", "n", "sla", "status", "cost")}
        index[iid]["category"] = proof_category(p["status"])
    require(Counter((p["n"], p["sla"]) for p in index.values()) ==
            {(n, t): expected for n in (6, 8) for t in TIERS}, "proof coverage")
    runs = {}
    for r in small:
        iid, method, seed = r["iid"], r["method"], r["seed"]
        key = iid, method, seed
        require(key not in runs and iid in index and method in METHODS
                and seed in seeds(panel, method, small=True)
                and all(index[iid][k] == r[k] for k in ("n", "sla")), "small run identity", key)
        check_score(r, small=True)
        runs[key] = gap_record(r, index[iid])
    order = [(i, m, s) for i in sorted(index) for m in METHODS for s in seeds(panel, m, small=True)]
    require(set(order) == set(runs), "incomplete small method/seed coverage")
    details = [runs[key] for key in order]
    proof_rows = [index[i] for i in sorted(index)]
    counts, summary = [], []
    for n in ("all", 6, 8):
        for sla in ("all", *TIERS):
            subset = {p["iid"] for p in proof_rows if n in ("all", p["n"]) and sla in ("all", p["sla"])}
            count = Counter(index[i]["category"] for i in subset)
            counts.append(dict(n=n, sla=sla, instances=len(subset), optimal=count["optimal"],
                               infeasible=count["infeasible"], unproven=count["unproven"]))
            for m in METHODS:
                selected = [r for r in details if r["iid"] in subset and r["method"] == m]
                summary.append(dict(n=n, sla=sla, method=m, **gap_summary(selected)))
    tables = dict(proofs=proof_rows, proof_counts=counts, small_runs=details, small_gaps=summary)
    for category in ("optimal", "infeasible", "unproven"):
        rows = [dict(kind="instance", **p) for p in proof_rows if p["category"] == category]
        tables[category] = [dict(kind="coverage", count=len(rows)), *rows]
    return tables


def build(robust, small, proofs, *, panel):
    require(panel in MARGINS, "unknown panel", panel)
    tables, decision = robust_tables(robust, panel)
    tables.update(small_tables(small, proofs, panel))
    decision["small"] = dict(attempts=len(small), instances=len(proofs),
                             **{k: tables[k][0]["count"] for k in ("optimal", "infeasible", "unproven")})
    overall = {(r["method"], r["m"], r["scenario"]): r for r in tables["scenarios"]
               if r["stratum"] == "all"}
    overview = []
    for method in METHODS:
        for m in MARGINS[panel]:
            base = overall[method, m, SCENARIOS[MAIN]]
            row = {k: base[k] for k in ("method", "m", "instances", "attempts", "planned",
                                        "planning_failures", "priced_instances", "nominal_cost", "plan_pct")}
            for label in SCENARIOS.values():
                row[label + "_pct"] = overall[method, m, label]["guarantee_pct"]
            overview.append(row)
    tables["overview"] = overview
    return tables, decision


def heat(value):
    """Fixed 0 to 100 scale, independent of the observed range."""
    a, b = (238, 246, 248), (13, 83, 111)
    return "#" + "".join(f"{round(x + (y-x) * value/100):02x}" for x, y in zip(a, b))


def chart(rows, decision):
    """Single portable SVG. Costs share a zero baseline. Cells use the full rate scale."""
    dry = decision["dry_run"]
    label = "开发空跑 · 仅检查流程" if dry else "任务 W 同一面板 · 后续实验"
    title = "名义费用、规划成功率与各情景保障率"
    width, top, step, stride, start = 1400, 160, 39, 80, 650
    bottom = top + step * len(rows)
    height = bottom + 110
    ink, grey, accent = "#16394b", "#476576", "#985008"
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">',
           f'<title id="t">{title} · {label}</title>',
           '<desc id="d">费用按规划成功的实例计算，保障率包含规划失败。'
           '金框标出独立波动正负百分之二十的主情景。数据见 overview.csv。</desc>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def rect(x, y, w, h, color, attrs=""):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" {attrs}/>')

    def text(x, y, value, size=15, color=ink, align="middle", weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{align}" fill="{color}">{escape(str(value))}</text>')

    rect(0, 0, width, height, "#ffffff")
    text(30, 46, title, 26, align="start", weight=700)
    text(1370, 45, f'{label}   /   {decision["instances"]} 例', 16,
         accent if dry else grey, "end", 600)
    text(30, 79, "费用条从零起算，标注成功例数。规划与保障均为百分比，颜色越深保障率越高。", 15,
         grey, "start")
    rect(29, 96, 1342, 1, "#cddde3")
    text(30, 143, "方法", align="start", weight=600)
    for x, value in ((270, "余量"), (396, "平均名义费用"), (521, "成功例"), (604, "规划率")):
        text(x, 143, value, weight=600)
    groups = ((1.5, "整体变慢"), (4, "独立波动"), (5.5, "长尾"), (7, "带宽"), (8.5, "恢复"))
    for center, value in groups:
        text(start + center * stride, 119, value, 14, grey)
    for j, value in enumerate(("×1.05", "×1.10", "×1.20", "±10%", "±20%", "对数正态", "×0.8", "×0.5", "×2")):
        text(start + (j + .5) * stride, 143, value, 14, accent if j == 4 else ink, weight=600)
    maximum = max((r["nominal_cost"] or 0 for r in rows), default=0)
    span = len(decision["margins"])
    for index, row in enumerate(rows):
        y = top + index * step
        if index % span == 0:
            rect(29, y, 1342, 1, "#cddde3")
            text(30, y + step * span/2 + 5, row["method"], 15, align="start", weight=600)
        text(270, y + 25, f'{row["m"]}%')
        cost = row["nominal_cost"]
        if cost is not None:
            rect(307, y + 7, 164 * cost / maximum, 25, "#cbe9dd", 'rx="3"')
        text(465, y + 25, f"{cost:.6g}" if cost is not None else "—", align="end")
        text(521, y + 25, row["priced_instances"])
        text(604, y + 25, f'{row["plan_pct"]:.1f}')
        for j, label in enumerate(SCENARIOS.values()):
            x = start + stride*j
            value = row[label + "_pct"]
            rect(x + 1, y + 1, stride - 2, step - 2, heat(value))
            text(x + stride/2, y + 25, f"{value:.1f}", 15, "#ffffff" if value >= 62 else ink)
    rect(start + 4 * stride, top, stride, step * len(rows), "none", 'stroke="#dd8b26" stroke-width="3"')
    rect(29, bottom + 2, 1342, 1, "#cddde3")
    text(30, bottom + 37, "金框为主情景。每例先按抽样、再按种子平均，最后各例等权。规划失败的保障率记零。",
         15, grey, "start")
    text(30, bottom + 70, "费用只统计规划成功的种子，各行样本可不同。配对费用差和分母见 effects.csv 与 scenarios.csv。",
         15, grey, "start")
    text(1080, bottom + 53, "0%", color=grey)
    for j in range(100):
        rect(1105 + 2*j, bottom + 40, 2, 16, heat(j * 100 / 99))
    text(1340, bottom + 53, "100%", color=grey)
    return "\n".join(svg + ["</g>", "</svg>", ""])


def report(tables, decision):
    def fmt(value):
        return "缺失" if value is None else f"{value:.4f}"

    def result(flag):
        return {True: "达到", False: "未达到", None: "不可估计"}[flag]

    dry = decision["dry_run"]
    header = "开发空跑，仅作流程检查" if dry else "任务 W 同一面板上的后续实验"
    lines = [f"# 任务 X · {header}", "",
             f'共 {decision["instances"]} 例、{decision["runs"]} 次规划，'
             f'其中成功 {decision["planned"]} 次、失败 {decision["planning_failures"]} 次。'
             f'执行回放 {decision["replays"]} 次，无穷超期 {decision["infinite_overruns"]} 次。', "",
             "![费用与保障率](overview.svg)", "", "## 预登记条件核查", ""]
    if dry:
        lines += ["开发档仅检查 0 和 20% 余量。表内为数值条件演示，不判定正式假设。", ""]
    else:
        lines += [f'按图的 R1 与 R2 联合条件{result(decision["primary_pass"])}。R3 单列。', ""]
    lines += ["费用差单位为百分比。率差单位为百分点，R2 使用主情景保障率，R3 使用规划成功率。"
              "方括号为 95% 整簇百分位区间，所有差均为 V3.3 减对照。", "",
              "|簇|条件|可比例 / 全部|配对 / 未配对|费用差 [区间]|费用空抽样|率差 [区间]|数值门槛|",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in tables["hypotheses"]:
        cluster = "图" if r["cluster"] == "graph" else "家族"
        field = r["rate_metric"]
        rate = "—"
        if field:
            estimate = r["plan_pp" if field == "plan" else "uniform_20_guarantee_pp"]
            rate = f'{fmt(estimate)} [{fmt(r[field+"_low_pp"])}, {fmt(r[field+"_high_pp"])}]'
        price = f'{fmt(r["cost_pct"])} [{fmt(r["cost_low_pct"])}, {fmt(r["cost_high_pct"])}]'
        lines.append(f'|{cluster}（{r["clusters"]}）|{r["hypothesis"]}|{r["matched_instances"]} / '
                     f'{r["instances"]}|{r["pairs"]} / {r["unpaired"]}|{price}|'
                     f'{r["cost_undefined_draws"]}|{rate}|{result(r["numeric_pass"])}|')
    diff = "、".join(decision["family_disagreements"]) or "无"
    s = decision["small"]
    lines += ["", f"按家族与按图的数值门槛结果有差异的项目为 {diff}。"
              "费用区间上限须严格小于 0，适用的率差区间下限须严格大于 −2。"
              "按未舍入值判断，缺失区间不通过。", "",
              "V3.3 均用 20% 余量。R1 对照为同余量逐例最便宜基线，R2 为无余量三选一，"
              "R3 为同余量 RA-MOMA-F50+R1。联合条件只涉及 R1 和 R2 的配对名义费用及"
              "主情景相对无余量三选一的保障率非劣。联合条件要求全部成立，不另作多重校正。"
              "逐项区间不保证同时覆盖。分层和补充比较只作描述。", "",
              "## 小实例", "",
              f'共 {s["instances"]} 例、{s["attempts"]} 次规划。已证最优 {s["optimal"]} 例，'
              f'已证无解 {s["infeasible"]} 例，未证完 {s["unproven"]} 例。'
              "表中差距以比值列示，命中率按已证最优例上的全部预定运行计算。", "",
              "|方法|成功 / 预定|未找到|有效差距数|均值|中位数|95% 分位|最大值|命中率 %|成功中 %|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in tables["small_gaps"]:
        if r["n"] == r["sla"] == "all":
            values = [r["method"], f'{r["eligible_planned"]} / {r["eligible_attempts"]}',
                      str(r["missed_feasible"]), str(r["gap_count"])]
            values.extend(fmt(r[k]) for k in ("mean_gap", "median_gap", "p95_gap", "max_gap",
                                               "hit_pct_all", "hit_pct_planned"))
            lines.append("|" + "|".join(values) + "|")
    lines += ["", "正最优费用的差距为规范化费用除以最优费用再减一，差距不超过 0.01% 计命中。"
              "最优费用为零时只计精确命中，不算差距。未证完例不进入差距和命中率。", "",
              "恢复选机使用扰动后的真实时长，正常执行与恢复都固定任务顺序，资源需求和故障模型不变。"
              "保障仅覆盖给定时长下的单点故障，不能推出绝对保障、其他情景非劣或实际执行费用优势。"
              "局部子图与固定顺序下的最优差距不能直接外推到百任务以上，未证完例可能更难。"
              "正式面板曾用于任务 W。", ""]
    return "\n".join(lines)


def outputs(tables, decision):
    files = {"decision.json": json.dumps(decision, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
             "SUMMARY_ZH.md": report(tables, decision),
             "overview.svg": chart(tables["overview"], decision)}
    for name, rows in tables.items():
        columns = dict.fromkeys(k for r in rows for k in r)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["panel", *(k for k in columns if k != "panel")],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(dict(r, panel=decision["panel"]) for r in rows)
        files[name + ".csv"] = buf.getvalue()
    return files


def analyze(robust, small, proofs, out: Path, *, panel):
    """Validate and build all outputs before saving. Do not replace any differing file."""
    tables, decision = build(robust, small, proofs, panel=panel)
    paths = {Path(out) / name: body.encode("utf-8") for name, body in outputs(tables, decision).items()}
    for path, data in paths.items():
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Conflicting analysis output: {path}")
    Path(out).mkdir(parents=True, exist_ok=True)
    for path, data in paths.items():
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(data)
    return decision
