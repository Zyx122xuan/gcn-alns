"""Analyze audited T2 component ablations, pairing offsets within each instance.

python -B results/v3_dev/ablation/analyze.py RUN_DIRECTORY --out OUTPUT_DIRECTORY
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from results.v3_dev.analyze_t1 import (
    DRAWS, PANEL_SHA, RATES, SEED, SEEN_SHA, SLA, SOURCES, inputs, number, observation,
    require, unique_object,
)

OFFSETS = (973, 974, 975)
FULL = "Full"
ABLATIONS = ("no_exact", "no_joint", "no_few", "no_feedback", "no_guide", "no_seed",
             "no_restart", "passive_only", "no_r1")
METHODS = (FULL, *ABLATIONS)
EXTRA = "passive_only_vs_no_seed"
PAIRS = {**{m: (m, FULL) for m in ABLATIONS}, EXTRA: ("passive_only", "no_seed")}
FINAL = RATES[-1]
LEVELS = (0.95, 0.995)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reject_nonfinite(value):
    raise ValueError(f"Invalid JSON number {value}")


def parse(data):
    return json.loads(data, object_pairs_hook=unique_object, parse_constant=reject_nonfinite)


def read_records(directory, panel):
    """Stream a full, audited batch. Check input identities before extracting per-budget prices."""
    path = directory / "panel.jsonl.gz"
    audit_path, log_path = directory / "audit.json", directory / "execution.json"
    a_raw, log_raw = audit_path.read_bytes(), log_path.read_bytes()
    audit, log = parse(a_raw), parse(log_raw)
    expected = {(m, i, o) for m in METHODS for i in panel for o in OFFSETS}
    jobs, digest = len(expected), sha(path)
    for meta in (audit, log):
        require(meta["pilot"] is False and meta["model"] == "f2" and
                type(meta["jobs"]) is int and meta["jobs"] == jobs and
                meta["panel_sha256"] == digest, "Receipt and full F2 batch disagree")
    head = log["provenance"]["head"]
    require(audit["passed"] is True and audit.get("head", head) == head and
            type(audit["rows"]) is int and audit["rows"] == jobs*len(RATES), "Audit mismatch")
    prices, cpu, used, successful = {}, {}, [], 0
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            record = parse(line)
            job = record["job"]
            key = m, i, o = job["method"], job["iid"], job["offset"]
            require(type(o) is int and key in expected, f"Unexpected or duplicated job {key}")
            expected.remove(key)
            n = int(panel[i]["n"])
            require(record["model"] == "f2" and type(record["n"]) is int and record["n"] == n and
                    all(job[k] == v for k, v in panel[i].items()), f"Wrong instance or model {key}")
            t, job_t = record["cpu"], record["job_cpu"]
            require(number(t) and number(job_t) and 0 <= t <= job_t+1e-9, f"CPU times {key}")
            cpu[key] = t
            used.append(job_t)
            rows, deployments = record["rows"], record["deployments"]
            require(isinstance(rows, list) and len(rows) == len(RATES) and
                    isinstance(deployments, dict), f"Wrong cutoffs or archive {key}")
            previous = None
            for x, c in zip(rows, RATES, strict=True):
                price = observation(x, n, c, deployments, key)
                require(previous is None or (price is not None and price <= previous+1e-9),
                        f"Lost an incumbent {key} at {c}")
                require(price is None or x["found_cpu"] <= t+1e-9, f"Found after stop {key}")
                prices[m, i, o, c] = previous = price
                successful += int(price is not None)
    require(not expected, f"Missing {len(expected)} jobs")
    require(type(audit["feasible_rows"]) is int and audit["feasible_rows"] == successful,
            "Incorrect audited feasible count")
    require(number(log["job_cpu_hours"]) and abs(math.fsum(used)/3600-log["job_cpu_hours"]) <= 1e-9,
            "Incorrect job CPU hours")
    require(sha(path) == digest and audit_path.read_bytes() == a_raw and log_path.read_bytes() == log_raw,
            "Inputs changed while reading")
    return prices, cpu, dict(head=head, passed=True, model="f2", panel_sha256=digest,
                             audit_sha256=hashlib.sha256(a_raw).hexdigest(),
                             execution_sha256=hashlib.sha256(log_raw).hexdigest(),
                             jobs=jobs, rows=audit["rows"], feasible_rows=successful,
                             job_cpu_hours=log["job_cpu_hours"])


def bootstrap(panel, draws=DRAWS):
    """The same samples are used for all budgets, contrasts and subgroups in one cohort."""
    clusters = sorted({r["cluster"] for r in panel.values()})
    idx = {k: j for j, k in enumerate(clusters)}
    label = {i: idx[r["cluster"]] for i, r in panel.items()}
    n = len(clusters)
    sampled = np.random.default_rng(SEED).integers(0, n, size=(draws, n))
    counts = np.zeros((draws, n), dtype=float)
    np.add.at(counts, (np.arange(draws)[:, None], sampled), 1)

    def measure(values, rate=False):
        if not values:
            return None
        sums, sizes = np.zeros(n), np.zeros(n)
        for i, x in values.items():
            j = label[i]
            sums[j] += x
            sizes[j] += 1
        # Include only clusters with eligible observations in the denominator of each draw.
        num = np.einsum("ij,j->i", counts, sums)
        den = np.einsum("ij,j->i", counts, sizes)
        keep = den > 0
        require(keep.any(), "No bootstrap draw with an eligible observation")
        scale, divisor = (100, len(OFFSETS)) if rate else (1, 1)
        estimates = scale*num[keep]/(divisor*den[keep])
        low995, low, high, high995 = map(float, np.percentile(estimates, (.25, 2.5, 97.5, 99.75)))
        return dict(point=scale*math.fsum(values.values())/(divisor*len(values)),
                    low=low, high=high, low995=low995, high995=high995,
                    instances=len(values), clusters=int(np.count_nonzero(sizes)),
                    valid_draws=int(np.count_nonzero(keep)))
    return measure


def difference(a, b):
    return None if a is None or b is None else 100*(a-b)/b


def compare(prices, ids, a, b, c, measure):
    """All binary outcomes are paired. Only paired feasible prices contribute to the cost."""
    rates, costs = {}, {}
    both = only_a = only_b = neither = 0
    for i in ids:
        changes, paired = 0, []
        for o in OFFSETS:
            x, y = prices[a, i, o, c], prices[b, i, o, c]
            changes += int(x is not None) - int(y is not None)
            delta = difference(x, y)
            if delta is not None:
                both += 1
                paired.append(delta)
            elif x is not None:
                only_a += 1
            elif y is not None:
                only_b += 1
            else:
                neither += 1
        rates[i] = changes
        if paired:
            costs[i] = math.fsum(paired)/len(paired)
    return dict(method=a, reference=b, pairs=both+only_a+only_b+neither, both=both,
                only_method=only_a, only_reference=only_b, neither=neither,
                rate=measure(rates, rate=True), cost=measure(costs))


def direction(metric, *, rate=False):
    """Keep effects on the two endpoints separate even when their signs conflict."""
    if metric is None:
        return "unavailable"
    for suffix, label in (("995", "stable_"), ("", "")):
        if metric["low"+suffix] > 0:
            return label+("reverse" if rate else "benefit")
        if metric["high"+suffix] < 0:
            return label+("benefit" if rate else "reverse")
    return "inconclusive"


def analyze(prices, cpu, panel, draws=DRAWS):
    measure = bootstrap(panel, draws)
    groups = {"all": list(panel)}
    for field, names in (("sla", SLA), ("group", SOURCES)):
        for name in names:
            groups[name] = [i for i, row in panel.items() if row[field] == name]
    comparisons = {}
    for name, ids in groups.items():
        comparisons[name] = {
            str(c): {k: compare(prices, ids, a, b, c, measure) for k, (a, b) in PAIRS.items()}
            for c in (RATES if name == "all" else (FINAL,))
        }
    methods = {}
    for m in METHODS:
        keys = [(m, i, o) for i in panel for o in OFFSETS]
        times = [cpu[key] for key in keys]
        limits = [round(FINAL*int(panel[i]["n"]), 9) for _, i, _ in keys]
        methods[m] = dict(jobs=len(keys), cpu_seconds=math.fsum(times),
                          median_cpu=statistics.median(times), mean_cpu=statistics.mean(times),
                          ended_early=sum(t < l for t, l in zip(times, limits)),
                          median_used_pct=statistics.median(100*t/l for t, l in zip(times, limits)),
                          successful={str(c): sum(prices[k+(c,)] is not None for k in keys)
                                      for c in RATES})
    return dict(instances=len(panel), clusters=len({r["cluster"] for r in panel.values()}),
                comparisons=comparisons, methods=methods)


def decisions(full):
    main = full["comparisons"]["all"][str(FINAL)]
    return {m: dict(cost=direction(main[m]["cost"]), rate=direction(main[m]["rate"], rate=True))
            for m in ABLATIONS}


def export(path, prices, cpu, panels):
    with path.open("x", newline="", encoding="utf8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["iid", "cluster", "group", "sla", "n", "in_190", "in_148", "offset", "c",
                      "comparison", "method", "reference", "method_ok", "reference_ok",
                      "rate_diff_pp", "method_cost", "reference_cost", "cost_diff_pct",
                      "method_run_cpu", "reference_run_cpu"])
        for i, row in sorted(panels["full"].items()):
            for o in OFFSETS:
                for c in RATES:
                    for k, (a, b) in PAIRS.items():
                        x, y = prices[a, i, o, c], prices[b, i, o, c]
                        u, v = int(x is not None), int(y is not None)
                        out.writerow([i, row["cluster"], row["group"], row["sla"], row["n"],
                                      int(i in panels["decision"]), int(i in panels["disjoint"]),
                                      o, c, k, a, b, u, v, 100*(u-v), x, y, difference(x, y),
                                      cpu[a, i, o], cpu[b, i, o]])


def fmt(value):
    return f"{value:+.3f}" if not value or abs(value) >= .0005 else f"{value:+.2e}"


def interval(x, wide=False):
    if x is None:
        return "无共同可行配对"
    e = "995" if wide else ""
    return f"[{fmt(x['low'+e])}, {fmt(x['high'+e])}]"


def effect(x):
    return f"{fmt(x['point'])} {interval(x)}" if x else "无共同可行配对"


def describe(verdict, name):
    label = verdict[name]
    if label == "inconclusive":
        return "未见明确差异"
    if label == "unavailable":
        return "无法估计"
    if label.endswith("benefit"):
        return "稳定贡献" if label.startswith("stable_") else "有贡献"
    text = "去掉后成本更低" if name == "cost" else "去掉后可行率更高"
    return text+("（99.5%）" if label.startswith("stable_") else "（95%）")


def report(data):
    cohorts, rules, audit = data["cohorts"], data["decisions"], data["audit"]
    full = cohorts["full"]
    comparisons = full["comparisons"]
    main = comparisons["all"][str(FINAL)]
    methods = full["methods"]
    lines = ["# F2 组件消融", "", "## 主要发现", "",
             f"按 {full['instances']} 个开发实例、{full['clusters']} 个簇的 c=2.0 结果分别判断两个指标。"
             "去掉组件后成本明显增加或可行率明显降低，说明该项在相应指标上有贡献。", ""]
    for name, metric, reverse in (("成本", "cost", "去掉后更便宜"),
                                  ("可行率", "rate", "去掉后可行率更高")):
        def labels(*tags):
            return "、".join(m for m in ABLATIONS if rules[m][metric] in tags) or "无"
        lines.append(f"- **{name}**。稳定贡献组为 {labels('stable_benefit')}。"
                     f"仅 95% 区间支持贡献的组为 {labels('benefit')}。"
                     f"{reverse}的组为 {labels('stable_reverse', 'reverse')}。"
                     f"未见明确贡献或无法估计的组为 {labels('inconclusive', 'unavailable')}。")
    lines += ["", "组名指去掉该组件的实验。passive_only 同时去掉主动备份和保底，"
              "对 Full 的差异包含两项变化。no_restart 同时禁用轮内、轮间重启，可能提早结束。"
              "它与 Full 的差异包含搜索时长的影响。", "",
              "## 主比较", "",
              "差值为消融组减 Full。成本差用 Full 的成本作分母，正值表示消融后更贵。"
              "可行率差以百分点计，负值表示消融后更少找到可行部署。"
              "两项指标独立判定，显示值作了舍入。", "",
              "|消融组|成本差 % 与 95% 区间|99.5% 区间|成本证据|可行率差与 95% 区间|99.5% 区间|可行率证据|共同可行配对|共同可行实例|",
              "|---|---:|---:|---|---:|---:|---|---:|---:|"]
    for m in ABLATIONS:
        x = main[m]
        p, r = x["cost"], x["rate"]
        n = p["instances"] if p else 0
        lines.append(f"|{m}|{effect(p)}|{interval(p, True)}|{describe(rules[m], 'cost')}|"
                     f"{effect(r)}|{interval(r, True)}|{describe(rules[m], 'rate')}|"
                     f"{x['both']}/{x['pairs']}|{n}/{full['instances']}|")
    x = main[EXTRA]
    lines += ["", "### 另看主动备份的作用", "",
              "在两组都没有 BA-HEFT 保底时，用 passive_only 减 no_seed，成本分母改为 no_seed。"
              f"共同可行 {x['both']}/{x['pairs']} 对，成本差（%）为 {effect(x['cost'])}，"
              f"可行率差（百分点）为 {effect(x['rate'])}。"
              "方括号为 95% 区间。该补充对比描述无保底时限制主动备份带来的总体差异，不参加九项主判定。", "",
              "## 实际用时与各预算可行次数", "",
              "每个作业只运行一次，依次取三个截止时刻之前的最优可行事件。用时为整次求解的进程 CPU 秒，"
              "含保底和裁剪。提前结束指未用满最大预算，按单个作业计算。原子操作可能在预算后才返回，"
              "晚于截止的改进不计入结果。", "",
              "|组别|c=0.1|c=0.5|c=2.0|平均秒|中位秒|预算使用比例中位数|提前结束次数|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, s in methods.items():
        successes = "|".join(f"{s['successful'][str(c)]}/{s['jobs']}" for c in RATES)
        lines.append(f"|{m}|{successes}|{s['mean_cpu']:.3f}|{s['median_cpu']:.3f}|"
                     f"{s['median_used_pct']:.2f}%|{s['ended_early']}|")

    def details(title, panels):
        lines.extend(["", f"## {title}", "",
                      "各行显示点估计及 95% 区间。成本差只覆盖共同可行配对。", "",
                      "|范围|c|消融组|成本差 %|可行率差（百分点）|共同可行配对|仅消融组可行|仅 Full 可行|",
                      "|---|---:|---|---:|---:|---:|---:|---:|"])
        for name, c, comparisons_for_scope in panels:
            for m in ABLATIONS:
                r = comparisons_for_scope[m]
                lines.append(f"|{name}|{c}|{m}|{effect(r['cost'])}|{effect(r['rate'])}|"
                             f"{r['both']}/{r['pairs']}|{r['only_method']}|{r['only_reference']}|")

    details("较短预算", [("全部", c, comparisons["all"][str(c)]) for c in RATES[:-1]])
    details("按 SLA 和来源分组", [(k, FINAL, comparisons[k][str(FINAL)]) for k in SLA+SOURCES])
    details("排除已见实例及重叠簇", [
        (f"{cohorts[k]['instances']} 例", FINAL, cohorts[k]["comparisons"]["all"][str(FINAL)])
        for k in ("decision", "disjoint")])
    lines += ["", "## 复验与统计口径", "",
              f"离线审计通过。共 {audit['jobs']:,} 个作业、{audit['rows']:,} 条预算记录，"
              f"其中 {audit['feasible_rows']:,} 条有可行解，合计 {audit['job_cpu_hours']:.2f} 个作业 CPU 小时。"
              "所有组使用同一 F2 终审。", "",
              "同一实例按 973、974、975 三个偏移配对。可行率差以全部偏移计算。"
              "成本差先算每个共同可行配对的百分比，再在实例内对这些偏移求平均，最后按有效实例等权平均。"
              "三组样本范围各自按整个簇有放回重采样 20,000 次，种子 2026。同一范围的各对比与子组共用抽样。"
              "每次按抽到的有效实例数归一化，跳过无有效实例的抽样。", "",
              "95% 区间取第 2.5 和 97.5 百分位，99.5% 区间取第 0.25 和 99.75 百分位。"
              "同一指标在两种区间下均严格排除零且方向支持组件才记为稳定贡献。"
              "99.5% 区间是更严格的描述标准，不代表两个指标及所有子组的联合置信水平。"
              "配对明细见 [paired.csv](paired.csv)，完整区间和有效抽样数见 [analysis.json](analysis.json)。", "",
              "## 解释限制", "",
              "数据均来自开发面板，190 例排除附件名单中的 50 例，148 例进一步排除同簇样本。"
              "两个子集与主面板重叠。单个开关的收益取决于完整算法中的其他组件。"
              "没有明确差异不能证明组件无用。如果可行配对的覆盖随开关变化，"
              "需要结合可行率看成本差。可行率差区间为零时，仍无法推断新实例必然表现相同。"]
    return "\n".join(lines)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = ["ANALYSIS_ZH.md", "analysis.json", "paired.csv"]
    require(not any((args.out / n).exists() for n in names), "Analysis files already exist")
    panels = inputs()
    prices, cpu, audit = read_records(args.directory, panels["full"])
    cohorts = {k: analyze(prices, cpu, panels[k]) for k in ("full", "decision", "disjoint")}
    data = dict(audit=audit, decisions=decisions(cohorts["full"]), cohorts=cohorts,
                design=dict(primary="full", c=FINAL, offsets=OFFSETS, budgets=RATES, draws=DRAWS,
                            seed=SEED, confidence=LEVELS, panel_sha256_lf=PANEL_SHA,
                            seen_sha256_lf=SEEN_SHA, contrasts=PAIRS))
    table = report(data)
    for name, text in zip(names[:2], (table, json.dumps(
            data, ensure_ascii=False, allow_nan=False, indent=2)+"\n"), strict=True):
        with (args.out/name).open("x", encoding="utf8", newline="\n") as f:
            f.write(text)
    export(args.out/names[-1], prices, cpu, panels)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    print(table.split("### 另看主动备份")[0].rstrip())


if __name__ == "__main__":
    main()
