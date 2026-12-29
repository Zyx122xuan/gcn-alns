"""T1 development comparison after independent audit, using fixed F2 budget cutoffs.

python -B results/v3_dev/analyze_t1.py panel.jsonl.gz --audit audit.json --out DIR
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "v11_search_dev/panel.csv"
SEEN = HERE / "seen.json"
PANEL_SHA = "e2f6cdab57cbd545d687e938ab7faa33d7cb8e0ff00312a5371b450292ffbd19"
SEEN_SHA = "fa5282e14d54e349bb799ce7a8188184ad172ff2cfd3cd0322ffd3b2a01d8550"
CAND, FLOOR, BA = "V3", "V2.2-floor", "BA-HEFT"
RA = ("RA-MOMA-F50", "RA-MOMA-F150")
METHODS = (CAND, FLOOR, *RA, BA)
RA_R1 = tuple(m + "+R1" for m in RA)
BONUS = tuple(m + "+R1-free" for m in RA)
REFS = (FLOOR, *RA_R1, *RA, BA, BA + "+R1")
OFFSETS, RATES = (970, 971, 972), (0.1, 0.5, 2.0)
SLA, SOURCES = ("tight", "medium", "loose"), ("small", "medium60", "real_medium")
SEED, DRAWS = 2026, 20_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def inputs():
    for path, key in ((PANEL, PANEL_SHA), (SEEN, SEEN_SHA)):
        require(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == key,
                f"Unregistered input {path.name}")
    with PANEL.open(encoding="utf8", newline="") as f:
        panel = {x["iid"]: x for x in csv.DictReader(f)}
    raw = json.loads(SEEN.read_bytes())
    seen = set(raw)
    require(len(panel) == 240 and len(raw) == len(seen) == 50 and seen < panel.keys(),
            "Development IDs do not match")
    known = {panel[i]["cluster"] for i in seen}
    cohorts = {
        "decision": {i: v for i, v in panel.items() if i not in seen},
        "full": panel,
        "disjoint": {i: v for i, v in panel.items() if v["cluster"] not in known},
    }
    require([(len(p), len({x["cluster"] for x in p.values()}))
             for p in cohorts.values()] == [(190, 116), (240, 137), (148, 93)],
            "Unexpected cohort or cluster counts")
    return cohorts


def offsets(method):
    return OFFSETS[:1] if method in (BA, BA+"+R1") else OFFSETS


def observation(x, n, c, deployments, key, free=False):
    ok, price = x["feasible"], x["cost"]
    require(type(ok) is bool and x["c"] == c and x["budget"] == round(c*n, 9),
            f"Invalid budget or feasibility {key} c={c}")
    if ok:
        require(number(price) and price > 0 and x["solution"] in deployments and
                number(x["found_cpu"]) and x["found_cpu"] >= 0 and (free or x["found_cpu"] <= x["budget"]),
                f"Invalid deployment, cost or timestamp {key} c={c}")
    else:
        require(price is None, f"Cost for an infeasible observation {key} c={c}")
    return price


def read_records(path, audit_path, panel):
    """Stream raw records. Keep only cost or None at each cutoff after checking coverage."""
    audit = json.loads(audit_path.read_bytes(), object_pairs_hook=unique_object)
    expected = {(m, i, o) for i in panel for m in METHODS for o in offsets(m)}
    jobs = len(expected)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    require(audit["passed"] is True and audit["jobs"] == jobs and audit["panel_sha256"] == sha
            and audit.get("pilot", False) is False and audit.get("model", "f2") == "f2",
            "Full audit failed or not matched to panel")
    records = {}
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            run = json.loads(line, object_pairs_hook=unique_object)
            j = run["job"]
            key = m, i, o = j["method"], j["iid"], j["offset"]
            require(type(o) is int and key in expected, f"Duplicate or unexpected job {key}")
            expected.remove(key)
            n = int(panel[i]["n"])
            require(run["model"] == "f2" and run.get("n", n) == n
                    and all(j[k] == v for k, v in panel[i].items()), f"Incorrect model or instance {key}")
            deployments = run["deployments"]
            for field, label in (("rows", m), ("r1_rows", m + "+R1")):
                if field == "r1_rows" and m not in (*RA, BA):
                    continue
                rows = run[field]
                require(len(rows) == len(RATES), f"Missing cutoffs {key} {field}")
                for r, c in zip(rows, RATES):
                    records[label, i, o, c] = observation(r, n, c, deployments, key)
            if m in RA:
                raw = records[m, i, o, 2.]
                bonus = observation(run["bonus_row"], n, 2., deployments, key, free=True)
                require((raw is None) == (bonus is None) and (raw is None or bonus <= raw + 1e-9),
                        f"Free R1 changed feasibility or increased cost {key}")
                records[m+"+R1-free", i, o, 2.] = bonus
    require(not expected, f"Missing {len(expected)} jobs")
    positive = sum(v is not None for v in records.values())
    require(positive == audit["feasible_rows"] and audit.get("rows", len(records)) == len(records),
            "Audit row count mismatch")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, "Panel changed during analysis")
    return records, dict(jobs=jobs, rows=len(records), feasible_rows=positive, panel_sha256=sha,
                         passed=audit["passed"])


def bootstrap(panel, draws=DRAWS, seed=SEED):
    """Use the same whole-cluster draws for all comparisons within this cohort."""
    keys = sorted({r["cluster"] for r in panel.values()})
    pos = {k: n for n, k in enumerate(keys)}
    labels = {i: pos[r["cluster"]] for i, r in panel.items()}
    samples = np.random.default_rng(seed).integers(0, len(keys), size=(draws, len(keys)))

    def interval(values, *, rate=False):
        if not values:
            return None
        num, den = np.zeros(len(keys)), np.zeros(len(keys))
        for i, value in values.items():
            j = labels[i]
            num[j] += value
            den[j] += 1
        counts = den[samples].sum(1)
        count = int(np.count_nonzero(counts))
        require(count > 0, "All bootstrap draws are empty")
        sums = num[samples].sum(1)
        keep = counts > 0
        # For rates, convert integer seed differences to percentage points only
        # after pooling. This avoids rounding across the strict -2 pp bound.
        factor, divisor = (100, len(OFFSETS)) if rate else (1, 1)
        low, high = np.percentile(factor*sums[keep]/(divisor*counts[keep]), (2.5, 97.5))
        return dict(point=float(factor*num.sum()/(divisor*den.sum())), low=float(low), high=float(high),
                    instances=len(values), clusters=int(np.count_nonzero(den)), valid_draws=count)
    return interval


def compare(records, ids, ref, c, interval):
    """A single deterministic observation is paired with all three V3 offsets."""
    rates, costs = {}, {}
    both = gained = lost = neither = 0
    cheaper = costlier = 0
    ref_offsets = offsets(ref)
    for i in ids:
        changes, differences = 0, []
        for o in OFFSETS:
            a = records[CAND, i, o, c]
            b = records[ref, i, o if o in ref_offsets else ref_offsets[0], c]
            changes += (a is not None) - (b is not None)
            if a is not None and b is not None:
                both += 1
                cheaper += int(a < b - 1e-9)
                costlier += int(a > b + 1e-9)
                differences.append(100*(a-b)/b)
            elif a is not None:
                gained += 1
            elif b is not None:
                lost += 1
            else:
                neither += 1
        rates[i] = changes
        if differences:
            costs[i] = math.fsum(differences)/len(differences)
    total = both+gained+lost+neither
    replication = len(OFFSETS)//len(ref_offsets)
    return dict(rate=interval(rates, rate=True), cost=interval(costs), pairs=total, both=both,
                gained=gained, lost=lost, neither=neither, cheaper=cheaper, costlier=costlier,
                tied=both-cheaper-costlier, candidate_success=both+gained,
                reference_success=(both+lost)//replication, reference_runs=total//replication)


def decide(all_final, tight, audit):
    def overall(ref):
        r = all_final[ref]
        return (r["rate"] is not None and r["rate"]["low"] > -2
                and r["cost"] is not None and r["cost"]["high"] < 0)

    def strict(ref):
        r = tight[ref]
        return (r["rate"] is not None and r["rate"]["point"] >= -2
                and r["cost"] is not None and r["cost"]["point"] <= 0)

    return dict(T1=overall(FLOOR), T2=all(overall(m) for m in RA_R1),
                T3=all(strict(m) for m in RA_R1), T4=audit["passed"] is True)


def analyze(records, panel, draws=DRAWS):
    interval = bootstrap(panel, draws=draws)
    groups = {"all": list(panel)}
    for field, names in (("sla", SLA), ("group", SOURCES)):
        for name in names:
            groups[name] = [i for i, r in panel.items() if r[field] == name]
    data = {}
    for group, ids in groups.items():
        data[group] = {
            str(c): {m: compare(records, ids, m, c, interval)
                     for m in (REFS + BONUS if c == 2. else REFS)}
            for c in (RATES if group == "all" else (2.,))
        }
    return dict(instances=len(panel), clusters=len({r["cluster"] for r in panel.values()}),
                comparisons=data)


def fmt(x):
    if x is None:
        return "无共同可行样本"
    return f"{x['point']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}]"


def count_text(n, d):
    return f"{n}/{d} ({100*n/d:.2f}%)"


def outcome_table(lines, cohort):
    lines += ["|方法|c=0.1|c=0.5|c=2.0|", "|---|---:|---:|---:|"]
    totals = cohort["comparisons"]["all"]
    for m in (CAND, *REFS):
        cells = []
        for c in RATES:
            x = totals[str(c)][FLOOR if m == CAND else m]
            cells.append(count_text(x["candidate_success"], x["pairs"]) if m == CAND else
                         count_text(x["reference_success"], x["reference_runs"]))
        lines.append("|" + "|".join([m, *cells]) + "|")
    lines.append("")


def effect_table(lines, cohort, groups, references, budgets=(2.,)):
    lines += ["|范围|c|对照|可行率差（百分点）|共同可行成本差（%）|共同可行配对|共同可行实例|仅 V3 可行|仅对照可行|",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        for m in references:
            for c in budgets:
                x = cohort["comparisons"][g][str(c)][m]
                common = x["cost"]["instances"] if x["cost"] else 0
                scope = "合计" if g == "all" else g
                lines.append(f"|{scope}|{c}|{m}|{fmt(x['rate'])}|{fmt(x['cost'])}|"
                             f"{x['both']}/{x['pairs']}|{common}/{x['rate']['instances']}|"
                             f"{x['gained']}|{x['lost']}|")
    lines.append("")


def report(out):
    audit, rules = out["audit"], out["rules"]
    decision, full, disjoint = (out["cohorts"][k] for k in ("decision", "full", "disjoint"))
    result = "全部通过" if all(rules.values()) else "未通过全部预定条件"
    lines = [
        "# T1 开发集主对比", "",
        f"**V3 {result}。** " + "，".join(f"{k} {'通过' if v else '未通过'}" for k,v in rules.items()) + "。",
        "", f"离线核验与覆盖检查通过。共 {audit['jobs']:,} 个作业、{audit['rows']:,} 条预算或补充记录，"
        f"其中 {audit['feasible_rows']:,} 条有可行解。",
        "", "## 主要结果", "",
        "判定集为排除既定清单后剩下的 190 个开发实例，覆盖 116 个簇。"
        "仅 c=2.0 的下列对比用于判定，tight 子集含 60 例。", "",
        "- T1 要求对 V2.2-floor 的可行率差区间下限高于 −2 个百分点且成本差区间上限低于 0%。",
        "- T2 要求对两种同预算 RA-MOMA+R1 均满足 T1 的两项要求。",
        "- T3 要求在 tight 档对这两种 RA-MOMA+R1 的可行率差点估计均不低于 −2 个百分点，成本差点估计均不高于 0%。",
        "- T4 要求全部作业及存档通过离线核验。缺少共同可行样本的比较不能通过。",
        "", "可行率差为 V3 减对照。成本差按对照成本归一化，负数代表 V3 更便宜。"
        "方括号中为 95% 区间，判定使用未舍入数值。", "",
    ]
    effect_table(lines, decision, ("all", "tight"), (FLOOR, *RA_R1))
    lines += ["## 统计与计时", "",
              "每个搜索方法在同一实例使用偏移 970、971、972。确定性的 BA-HEFT 各实例只跑一次，"
              "可行率按实际作业计数，配对时将这一条结果分别与 V3 的三个偏移比较。",
              "", "可行率使用所有配对，成本只用同实例同偏移下双方均可行的配对。"
              "先在实例内对有效偏移取平均，再对实例等权平均。各样本范围分别从其全部簇中有放回重采样 20,000 次，"
              "种子为 2026。主表和分组共用所属样本的抽样。跳过分母为零的抽样，取第 2.5 与 97.5 百分位。",
              "", "全部主对比按 F2 核验。RA-MOMA 表示原始搜索结果，+R1 表示同一预算内预留时间裁剪备份。"
              "另列的 +R1-free 对最大预算的原始解追加预算外裁剪，仅供敏感性分析。", ""]
    for title, cohort in (("判定集", decision), ("完整开发集，仅供描述", full)):
        lines += [f"## {title}（{cohort['instances']} 例，{cohort['clusters']} 簇）", "",
                  "### 各预算可行率", ""]
        outcome_table(lines, cohort)
        lines += ["### 配对差值", ""]
        effect_table(lines, cohort, ("all",), REFS, RATES)
        lines += ["### 最大预算按 SLA 和来源分组", ""]
        effect_table(lines, cohort, SLA+SOURCES, (FLOOR, *RA_R1))
        lines += ["### 预算外裁剪敏感性", ""]
        effect_table(lines, cohort, ("all", "tight"), BONUS)
    lines += ["## 排除重叠簇后的敏感性分析", "",
              "190 例中另有 42 例与清单中的实例共享簇。排除全部重叠簇后，余下 148 例、93 个簇。"
              "以下数据仅供描述，未参与版本判定。", ""]
    effect_table(lines, disjoint, ("all", "tight"), (FLOOR, *RA_R1))
    lines += ["## 解释范围", "",
              "全部样本均属于开发集。T0 已用旧方案对 240 例做过固定部署复验，清单还包含只计划过的实例。"
              "本次结果不能替代独立正式测试。三个偏移共享同一输入，可行率表中的分母不能理解为独立实例数。"
              "当共同可行配对减少时，成本差描述的对象也会随之改变。"]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sets = inputs()
    records, audit = read_records(args.panel, args.audit, sets["full"])
    cohorts = {label: analyze(records, p) for label, p in sets.items()}
    decision = cohorts["decision"]["comparisons"]
    rules = decide(decision["all"]["2.0"], decision["tight"]["2.0"], audit)
    output = dict(audit=audit, rules=rules, passed=all(rules.values()), cohorts=cohorts,
                  design=dict(seed=SEED, draws=DRAWS, confidence=0.95, offsets=OFFSETS,
                              rates=RATES, panel_sha256_lf=PANEL_SHA, seen_sha256_lf=SEEN_SHA))
    text = report(output)
    files = {"analysis_t1.json": json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
             "ANALYSIS_ZH.md": text}
    args.out.mkdir(exist_ok=True, parents=True)
    require(not any((args.out / name).exists() for name in files), "Choose a new output path")
    for name, body in files.items():
        with (args.out / name).open("x", encoding="utf8", newline="\n") as f:
            f.write(body)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    print(text.split("## 统计与计时")[0], end="")


if __name__ == "__main__":
    main()
