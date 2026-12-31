"""Task W sections 4–6. Read only a complete, offline-audited panel."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

HERE = Path(__file__).resolve().parent
V33 = "V3.3"
BEST = "BA-HEFT-Best-of-Three"
F150 = "RA-MOMA-F150+R1"
LONGEST = "Longest-First-Search+R1"
ORACLE = "Cheapest-baseline"
FIXED = ("BA-HEFT", "BA-HEFT+R1", BEST, "Longest-First+R1", "HEFT")
BASELINES = ("RA-MOMA-F150", F150, "RA-MOMA-F50", "RA-MOMA-F50+R1", LONGEST, *FIXED)
ABLATIONS = ("A1", "A2", "A3", "A4", "A5")
METHODS = (V33, *BASELINES, *ABLATIONS)
CONTROLS = (*BASELINES, ORACLE, *ABLATIONS)
HYPOTHESES = {"H1": BEST, "H2": F150, "H3": LONGEST, "H4": ORACLE, "H5": "A1"}
SEEDS = {"dry": [1901], "formal": [2101, 2102, 2103]}
RATES = ("0.1", "0.25", "0.5", "1", "2")
LOADS = ("low", "medium", "high")
TIERS = ("tight", "medium", "loose")
NEW = ("BLAST", "BWA", "nf-core airrflow", "nf-core mag", "nf-core rnaseq", "nf-core sarek")
FAULTS = ("task", "node", "link", "external", "upload", None)
DRAWS = 20_000
RNG_SEED = 2026


def require(ok, *context):
    if not ok:
        raise ValueError(*context)


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def mean(values):
    observed = [v for v in values if v is not None]
    return fmean(observed) if observed else None


def score_ok(row):
    return type(row["feasible"]) is bool and (
        number(row["cost"]) and row["cost"] > 0 if row["feasible"] else row["cost"] is None)


def validate(audit, panel):
    """No best-effort joins. Even a twice-crashed job must have its failure row."""
    require(panel in SEEDS and audit["panel"] == panel and audit["seeds"] == SEEDS[panel],
            "wrong panel or seeds", panel)
    formal = panel == "formal"
    expected = (198, 22, 13, 25596, 63) if formal else (15, 5, 4, 1161, 0)
    instances = {}
    graphs, cells = {}, set()
    for x in audit["instances"]:
        iid, graph, family = x["iid"], x["graph"], x["family"]
        require(iid and iid not in instances and family and graph not in (None, ""), "instance", iid)
        require(type(x["n"]) is int and 20 <= x["n"] <= 250 and x["load"] in LOADS
                and x["sla"] in TIERS and type(x["infeasible_bound"]) is bool, "metadata", iid)
        require(all(number(x[k]) and x[k] > 0 for k in ("D", "W")), "SLA", iid)
        identity = family, x["n"]
        require(graphs.setdefault(graph, identity) == identity, "graph identity", iid)
        cells.add((graph, x["load"], x["sla"]))
        instances[iid] = x
    sizes = (len(instances), len(graphs), len({x["family"] for x in instances.values()}),
             sum(x["n"] for x in instances.values()), sum(x["family"] in NEW for x in instances.values()))
    require(sizes == expected, "panel coverage", sizes, expected)
    require(not formal or set(NEW) <= {x["family"] for x in instances.values()}, "new families")
    require(cells == {(g, load, sla) for g in graphs for load in (LOADS if formal else ("medium",))
                      for sla in TIERS}, "missing graph/load/SLA")
    runs = {i: {m: {} for m in METHODS} for i in instances}
    for row in audit["rows"]:
        iid, m, s = row["iid"], row["method"], row["seed"]
        key = iid, m, s
        require(iid in instances and m in METHODS and s not in runs[iid][m], "duplicate or unknown", key)
        require(score_ok(row), "final score", key)
        cuts = row["checkpoints"]
        require(set(cuts) == set(RATES) and all(score_ok(c) for c in cuts.values())
                and all(cuts["2"][k] == row[k] for k in ("feasible", "cost")), "trajectory", key)
        for k in ("cpu_s", "iterations", "backups", "c_base", "c_worst", "r_max"):
            v = row[k]
            if k in ("cpu_s", "iterations") or row["feasible"]:
                require((v is None and not row["feasible"]) or (number(v) and v >= 0), k, key)
        if row["feasible"]:
            meta = instances[iid]
            require(row["backups"] <= meta["n"] and row["c_base"] <= row["c_worst"] <= meta["D"] + 1e-9
                    and row["r_max"] <= meta["W"] + 1e-9, "inconsistent success", key)
        require(all(row[k] in FAULTS for k in ("worst_fault", "delay_fault")), "unknown fault", key)
        runs[iid][m][s] = row
    for iid, methods in runs.items():
        for m, group in methods.items():
            require(set(group) == ({None} if m in FIXED else set(SEEDS[panel])),
                    "incomplete method/seed coverage", iid, m)
    return dict(sorted(instances.items())), runs


def select_baseline(methods):
    # Select using each baseline's own successes, before learning which seeds pair.
    prices = {m: mean(r["cost"] for r in methods[m].values()) for m in BASELINES}
    winner = min((m for m in BASELINES if prices[m] is not None), key=prices.get, default=None)
    return winner, prices.get(winner)


def pair(v33, control):
    """Rates include every seed. Costs use matched successes on both sides."""
    deterministic = None in control
    shared = []
    gaps = 0
    for s, left in sorted(v33.items()):
        right = control.get(None if deterministic else s)
        success = right is not None and right["feasible"]
        gaps += int(left["feasible"]) - int(success)
        if left["feasible"] and success:
            shared.append((s, left["cost"], right["cost"]))
    a = mean(x[1] for x in shared)
    b = mean(x[2] for x in shared)
    wins = sum(r["feasible"] for r in v33.values())
    return dict(success_gap_units=gaps, seeds=len(v33), success_pp=100 * gaps / len(v33),
                v33_success_pct=100 * wins / len(v33),
                control_success_pct=100 * (wins - gaps) / len(v33),
                pairs=len(shared), paired_seeds=" ".join(str(x[0]) for x in shared),
                paired_v33_cost=a, paired_control_cost=b,
                cost_pct=100 * (a - b) / b if shared else None,
                worst_seed_pct=max((100 * (x - y) / y for _, x, y in shared), default=None))


def estimate(rows):
    return dict(instances=len(rows), matched_instances=sum(r["pairs"] > 0 for r in rows),
                pairs=sum(r["pairs"] for r in rows),
                v33_success_pct=mean(r["v33_success_pct"] for r in rows),
                control_success_pct=mean(r["control_success_pct"] for r in rows),
                success_pp=mean(r["success_pp"] for r in rows),
                cost_pct=mean(r["cost_pct"] for r in rows))


def groups(instances):
    yield "all", "all", list(instances)
    for label, key, levels in (
        ("size", lambda x: "<75" if x["n"] < 75 else ">=75", ("<75", ">=75")),
        ("load", lambda x: x["load"], LOADS),
        ("sla", lambda x: x["sla"], TIERS),
        ("family", lambda x: x["family"], sorted({x["family"] for x in instances.values()})),
        ("new_families", lambda x: "all" if x["family"] in NEW else None, ("all",)),
        ("new_family", lambda x: x["family"], NEW),
    ):
        for level in levels:
            yield label, level, [i for i, x in instances.items() if key(x) == level]


def budget_summary(records):
    return dict(instances=len(records), attempts=sum(r["attempts"] for r in records),
                successes=sum(r["successes"] for r in records),
                success_pct=mean(r["success_pct"] for r in records),
                priced_instances=sum(r["cost"] is not None for r in records),
                cost=mean(r["cost"] for r in records))


def trajectory(group, rate):
    cut = [r["checkpoints"][rate] for r in group.values()]
    hits = sum(c["feasible"] for c in cut)
    return dict(attempts=len(cut), successes=hits, success_pct=100 * hits / len(cut),
                cost=mean(c["cost"] for c in cut))


def diagnostics(m, ids, instances, runs):
    if m.startswith("RA-MOMA"):
        unit = "generations"
    elif m == LONGEST:
        unit = "layouts"
    else:
        unit = "checks" if m in FIXED else "iterations"
    rows = [r for i in ids for r in runs[i][m].values()]
    cpu = [r["cpu_s"] for r in rows if r["cpu_s"] is not None]
    out = dict(iteration_unit=unit, crashed=sum(r.get("crashed", False) for r in rows),
               timed_out=sum(r.get("timed_out", False) for r in rows), cpu_observed=len(cpu),
               cpu_total_s=math.fsum(cpu) if cpu else None,
               iterations_observed=sum(r["iterations"] is not None for r in rows))
    for field, denom in (("cpu_s", None), ("iterations", None), ("backups", None),
                         ("c_base", "D"), ("c_worst", "D"), ("r_max", "W")):
        def local(i):
            scale = instances[i][denom] if denom else 1
            return mean(r[field] / scale for r in runs[i][m].values()
                        if r[field] is not None and (field in ("cpu_s", "iterations") or r["feasible"]))
        per_instance = [local(i) for i in ids]
        if field in ("cpu_s", "iterations"):
            out[field + "_instances"] = sum(v is not None for v in per_instance)
        out["mean_" + field + ("_over_" + denom if denom else "")] = mean(per_instance)
    return out


def faults(runs):
    for method in METHODS:
        rows = [r for methods in runs.values() for r in methods[method].values()]
        for metric in ("worst_fault", "delay_fault"):
            counts = Counter(r[metric] for r in rows)
            hits = Counter(r[metric] for r in rows if r["feasible"])
            for kind in FAULTS:
                yield dict(method=method, metric=metric, fault=kind or "none",
                           attempts=len(rows), occurrences=counts[kind], successes=hits[kind])


def draws(labels):
    """Each draw selects K clusters with replacement. Do not average cluster means."""
    keys = sorted(set(labels), key=str)
    index = np.random.default_rng(RNG_SEED).integers(len(keys), size=(DRAWS, len(keys)))
    return keys, np.column_stack([(index == k).sum(axis=1) for k in range(len(keys))])


def bootstrap(rows, keys, weights, cluster, confidence):
    # Multiplying each within-cluster sum AND denominator by the multiplicity
    # reproduces explicitly concatenating every instance of each sampled graph.
    # All comparisons have the same number of V3.3 seeds per instance. Keep
    # counts integral until the last division for the strict rate thresholds.
    require(len({r["seeds"] for r in rows}) == 1, "inconsistent seed count")
    totals = defaultdict(lambda: [0, 0, 0., 0])
    for row in rows:
        v = totals[row[cluster]]
        v[0] += row["success_gap_units"]
        v[1] += row["seeds"]
        if row["cost_pct"] is not None:
            v[2] += row["cost_pct"]
            v[3] += 1
    sampled = weights @ np.array([totals[k] for k in keys])
    valid = sampled[:, 3] > 0
    prob = (1 - confidence) / 2
    qs = (prob, 1 - prob)
    success = 100 * sampled[:, 0] / sampled[:, 1]
    cost = sampled[valid, 2] / sampled[valid, 3]
    sl, sh = np.quantile(success, qs, method="linear").tolist()
    cl, ch = np.quantile(cost, qs, method="linear").tolist() if len(cost) else (None, None)
    return dict(cluster=cluster, clusters=len(keys), draws=len(weights), confidence=confidence,
                cost_valid_draws=len(cost), cost_undefined_draws=len(weights) - len(cost),
                success_low_pp=sl, success_high_pp=sh, cost_low_pct=cl, cost_high_pct=ch,
                success_excludes_zero=sh < 0 or sl > 0,
                cost_excludes_zero=None if cl is None else ch < 0 or cl > 0)


def gate(name, ci):
    """H5's rate is A1 minus V3.3. Its upper endpoint is -lower(V3.3 minus A1)."""
    threshold = -3 if name == "H1" else 0
    upper = ci["cost_high_pct"]
    price = upper < threshold if upper is not None else None
    rate = None
    if name in ("H2", "H3"):
        rate = ci["success_low_pp"] > -2
    if name == "H5":
        rate = -ci["success_low_pp"] < 2
    return dict(hypothesis=name, cost_threshold_pct=threshold, cost_pass=price, rate_pass=rate,
                control_minus_v33_low_pp=-ci["success_high_pp"],
                control_minus_v33_high_pp=-ci["success_low_pp"],
                numeric_pass=None if price is None else price and rate is not False)


def inference(instances, paired, panel):
    intervals, checks = [], []
    for cluster in ("graph", "family"):
        keys, weights = draws([x[cluster] for x in instances.values()])
        for m in CONTROLS:
            rows = list(paired[m].values())
            ci = bootstrap(rows, keys, weights, cluster, .9875 if m in ABLATIONS[1:] else .95)
            stats = dict(panel=panel, control=m, **estimate(rows), **ci)
            intervals.append(stats)
            for h, control in HYPOTHESES.items():
                if m == control:
                    checks.append(dict(**stats, **gate(h, ci)))
    index = {(r["cluster"], r["hypothesis"]): r["numeric_pass"] for r in checks}
    different = [h for h in HYPOTHESES if index["graph", h] != index["family", h]]
    for row in checks:
        row["family_disagrees"] = row["hypothesis"] in different
        row["formal_graph_pass"] = (row["numeric_pass"]
                                    if panel == "formal" and row["cluster"] == "graph" else None)
    passed = all(index["graph", h] is True for h in ("H1", "H2", "H3"))
    decision = dict(panel=panel, descriptive_only=panel == "dry", draws=DRAWS, seed=RNG_SEED,
                    graph_numeric={h: index["graph", h] for h in HYPOTHESES},
                    family_numeric={h: index["family", h] for h in HYPOTHESES},
                    family_disagreements=different, exclude_from_abstract=different,
                    primary_pass=passed if panel == "formal" else None)
    return intervals, checks, decision


def case_results(instances, runs, paired, winners):
    reports = []
    for i, x in instances.items():
        winner, price = winners[i]
        record = paired[ORACLE][i]
        solved = [m for m, group in runs[i].items() if any(r["feasible"] for r in group.values())]
        worst = max((paired[m][i] for m in BASELINES if paired[m][i]["pairs"]),
                    key=lambda r: r["cost_pct"], default={})
        gap = record["cost_pct"]
        reports.append(dict(iid=i, graph=x["graph"], family=x["family"], n=x["n"],
                            load=x["load"], sla=x["sla"], solved_methods=len(solved),
                            unsolved=not solved, infeasible_bound=x["infeasible_bound"],
                            bound_conflict=bool(solved) and x["infeasible_bound"],
                            v33_solved=V33 in solved, winner=winner, winner_all_success_cost=price,
                            winner_pairs=record["pairs"], v33_minus_winner_pp=record["success_pp"],
                            v33_paired_cost=record["paired_v33_cost"],
                            winner_paired_cost=record["paired_control_cost"],
                            v33_minus_winner_pct=gap, v33_more_expensive=gap is not None and gap > 0,
                            worst_seed_vs_winner_pct=record["worst_seed_pct"],
                            worst_baseline_comparison=worst.get("control"),
                            worst_cost_pct=worst.get("cost_pct"),
                            worst_success_pp=min(paired[m][i]["success_pp"] for m in BASELINES)))
    return sorted(reports, key=lambda r: (r["v33_minus_winner_pct"] is None,
                                         -(r["v33_minus_winner_pct"] or 0), r["iid"]))


def exceptions(cases):
    # Explicit denominators distinguish an empty category from an incomplete report.
    for flag in ("unsolved", "infeasible_bound", "bound_conflict", "v33_more_expensive"):
        found = [r for r in cases if r[flag]]
        header = dict(category=flag, instances=len(cases), count=len(found))
        yield dict(**header, row_type="coverage")
        for r in found:
            yield dict(**header, row_type="instance", **r)


def analyze(audit, panel):
    instances, runs = validate(audit, panel)
    checkpoints, times = {}, []
    winners = {i: select_baseline(runs[i]) for i in instances}
    paired = {m: {} for m in CONTROLS}
    for i, x in instances.items():
        info = dict(iid=i, graph=x["graph"], family=x["family"], n=x["n"],
                    load=x["load"], sla=x["sla"])
        for m in METHODS:
            for rate in RATES:
                r = dict(**info, method=m, cpu_per_task=rate, **trajectory(runs[i][m], rate))
                times.append(r)
                checkpoints[i, m, rate] = r
        for m in CONTROLS:
            selected = winners[i][0] if m == ORACLE else m
            stats = pair(runs[i][V33], runs[i].get(selected, {}))
            paired[m][i] = dict(**info, control=m, actual_method=selected, **stats)
    coverage, methods, effects = [], [], []
    for dimension, value, ids in groups(instances):
        key = dict(stratum=dimension, level=value)
        coverage.append(dict(**key, instances=len(ids), graphs=len({instances[i]["graph"] for i in ids}),
                             families=len({instances[i]["family"] for i in ids}),
                             rows=sum(len(group) for i in ids for group in runs[i].values())))
        if not ids:
            continue
        for m in METHODS:
            final = budget_summary([checkpoints[i, m, "2"] for i in ids])
            methods.append(dict(**key, method=m, **final, **diagnostics(m, ids, instances, runs)))
        for m in CONTROLS:
            effects.append(dict(**key, control=m, **estimate([paired[m][i] for i in ids])))
    budgets = [dict(method=m, cpu_per_task=rate,
                    **budget_summary([checkpoints[i, m, rate] for i in instances]))
               for m in METHODS for rate in RATES]
    cis, checks, decision = inference(instances, paired, panel)
    cases = case_results(instances, runs, paired, winners)
    decision.update(instances=len(instances), rows=len(audit["rows"]),
                    exception_counts={r["category"]: r["count"] for r in exceptions(cases)
                                      if r["row_type"] == "coverage"},
                    new_family_instances=sum(x["family"] in NEW for x in instances.values()))
    tables = dict(coverage=coverage, methods=methods, effects=effects, budgets=budgets,
                  instance_budgets=times, paired=[r for m in CONTROLS for r in paired[m].values()],
                  faults=list(faults(runs)), intervals=cis, hypotheses=checks,
                  instances=cases, exceptions=list(exceptions(cases)))
    return tables, decision


def brief(tables, decision):
    def fmt(x):
        return "不可估计" if x is None else f"{x:.4f}"

    def interval(row, metric, unit):
        return "，".join(fmt(row[f"{metric}_{side}_{unit}"]) for side in ("low", "high"))

    dry = decision["descriptive_only"]
    lines = ["# 开发空跑统计检查" if dry else "# F4.3 主对比统计核验", "",
             f"共 {decision['instances']} 例、{decision['rows']} 行。"
             "达标率差和费用差均按 V3.3 减对照报告。费用只在双方都达标的配对中计算。", ""]
    if dry:
        lines.extend(["本表只检查分析流程。所有门槛均为演算，不据此判断正式假设或修改参数。", ""])
    else:
        result = "满足" if decision["primary_pass"] else "未满足"
        lines.extend([f"按图整簇重抽样，H1、H2、H3 同时通过的条件{result}。H4、H5 单列。", ""])
    lines.extend(["|整簇单位|假设|费用可比实例|达标率差 95% 区间（百分点）|费用差 95% 区间（%）|数值门槛|",
                  "|---|---|---:|---|---|---|"])
    verdict = {True: "满足", False: "不满足", None: "不可估计"}
    for r in sorted(tables["hypotheses"], key=lambda r: (r["cluster"] != "graph", r["hypothesis"])):
        label = "图" if r["cluster"] == "graph" else "家族"
        lines.append(f"|{label}（{r['clusters']}）|{r['hypothesis']}|{r['matched_instances']}|"
                     f"{interval(r, 'success', 'pp')}|{interval(r, 'cost', 'pct')}|{verdict[r['numeric_pass']]}|")
    lines.extend(["", "H5 另检验 A1 减 V3.3 的达标率差上限是否严格小于 2 个百分点。"
                  "家族重抽样只作描述。"])
    changes = decision["family_disagreements"]
    if changes:
        lines.append("两种整簇单位下的判定在 " + "、".join(changes) + " 上不同。摘要不得引用这些结论。")
    else:
        lines.append("两种整簇单位下的数值门槛判定一致。")
    lines.extend(["", "## 消融与覆盖", "",
                  "A2–A5 使用 98.75% 区间。区间含零时不能据该指标声称组件有贡献。", "",
                  "|消融|达标率差区间（百分点）|费用差区间（%）|",
                  "|---|---|---|"])
    for r in tables["intervals"]:
        if r["cluster"] == "graph" and r["control"] in ABLATIONS[1:]:
            lines.append(f"|{r['control']}|{interval(r, 'success', 'pp')}|{interval(r, 'cost', 'pct')}|")
    counts = decision["exception_counts"]
    lines.extend(["", f"首次出现的六个家族合计 {decision['new_family_instances']} 例。"
                  + ("开发面板没有这些家族，覆盖表按零例登记。" if dry else ""),
                  f"没有方法达标的实例 {counts['unsolved']} 例，下界证明无解 {counts['infeasible_bound']} 例，"
                  f"下界与已验达标解冲突 {counts['bound_conflict']} 例。所有实例保留。",
                  f"与各例最便宜基线配对后 V3.3 更贵的有 {counts['v33_more_expensive']} 例，"
                  "详见 [逐例结果](instances.csv) 和 [分类明细](exceptions.csv)。", ""])
    return "\n".join(lines)


def render(tables, decision):
    outputs = {}
    for name, rows in tables.items():
        require(rows, "unexpected empty table", name)
        buf = io.StringIO()
        keys = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        outputs[name + ".csv"] = buf.getvalue()
    outputs["decision.json"] = json.dumps(decision, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    outputs["SUMMARY_ZH.md"] = brief(tables, decision)
    return outputs


def check_audit(audit, plan_bytes, panel):
    """Bind observations to the same task order and the full slow audit."""
    plan = json.loads(plan_bytes)
    require(audit["plan_sha256"] == hashlib.sha256(plan_bytes).hexdigest()
            and plan["panel"] == panel and audit["seeds"] == plan["seeds"]
            and audit["instances"] == list(plan["inputs"].values()), "audit plan mismatch")
    require(audit["fast"] is False and audit["feasibility_only"] is False, "not a full slow audit")
    require(audit["row_count"] == len(audit["rows"])
            and audit["jobs"] == len(audit["raw_sha256"]) == len(plan["jobs"])
            == (210 if panel == "dry" else 6336), "audit coverage")
    for r in audit["rows"]:
        j = r["job"]
        require(type(j) is int and 0 <= j < len(plan["jobs"]), "job index", j)
        job = plan["jobs"][j]
        expected = (job["method"],)
        if job["method"] in ("RA-MOMA-F50", "RA-MOMA-F150"):
            expected += (job["method"] + "+R1",)
        require(r["method"] in expected and r["seed"] == job["seed"] and r["iid"] == job["iid"],
                "job identity", j)
        counted = bool(r["slow_feasible"]) and not r["timed_out"] and not r["crashed"]
        require(counted == r["feasible"] and r["cost"] == (r["nominal_cost"] if counted else None),
                "slow score", j)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=SEEDS, required=True)
    panel = parser.parse_args().panel
    if panel == "formal":
        require((HERE / "PREREGISTERED.json").is_file(), "formal run has not been registered")
    folder = HERE / "dry" if panel == "dry" else HERE
    path = folder / "audit.json"
    require(path.is_file(), "offline audit missing", str(path))
    data = path.read_bytes()
    audit = json.loads(data)
    plan = folder / ("PREREGISTERED.json" if panel == "formal" else "manifest.json")
    require(plan.is_file(), "missing plan", str(plan))
    check_audit(audit, plan.read_bytes(), panel)
    tables, decision = analyze(audit, panel)
    decision["audit_sha256"] = hashlib.sha256(data).hexdigest()
    decision["plan_sha256"] = audit["plan_sha256"]
    outputs = render(tables, decision)
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    for name, text in outputs.items():
        target = out / name
        if target.exists():
            require(target.read_text(encoding="utf8") == text, "existing report differs", name)
    for name, text in outputs.items():
        target = out / name
        if not target.exists():
            target.write_text(text, encoding="utf8", newline="\n")
    print(f"{panel} {decision['instances']} instances, {decision['rows']} scored rows, "
          f"{len(tables)} tables, {DRAWS} draws per cluster definition. {out}")


if __name__ == "__main__":
    main()
