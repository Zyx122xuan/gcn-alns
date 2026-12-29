"""Task S, two methods. Analyze only a complete, independently audited development run.

python -B results/v23_dev/analyze_v23.py panel.jsonl.gz --audit audit.json --out DIR [--seen ids.txt]
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PANEL = Path(__file__).resolve().parents[1] / "v11_search_dev/panel.csv"
REF, CAND = "V2.2-floor", "V2.3"
METHODS = (REF, CAND)
RATES = (0.1, 0.5, 2.0)
OFFSETS = (960, 961, 962)
SLA = ("tight", "medium", "loose")
SOURCES = ("small", "medium60", "real_medium")
DIAGNOSTICS = ("screened", "eligible", "attempted", "completed", "feasible", "improved")
SEED, DRAWS = 2026, 20_000


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def read_panel():
    with PANEL.open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    panel = {r["iid"]: r for r in rows}
    require(len(panel) == len(rows) == 240, "Expected 240 unique development IDs")
    require({r["sla"] for r in rows} == set(SLA), "Unexpected SLA groups")
    require({r["group"] for r in rows} == set(SOURCES), "Unexpected source groups")
    return panel


def read_records(path, audit_path, panel):
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    expected = {(m, i, o) for m in METHODS for i in panel for o in OFFSETS}
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    require(audit["passed"] is True and audit["pilot"] is False and audit["panel_sha256"] == sha
            and audit["jobs"] == len(expected) and audit["rows"] == len(expected)*len(RATES)
            and audit["verifier"] == "v1", "T5 audit failed or does not match this run")
    records = {}
    positive = 0
    totals = {m: Counter() for m in METHODS}
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            run = json.loads(line)
            job = run["job"]
            key = method, iid, offset = job["method"], job["iid"], job["offset"]
            require(key in expected and key not in records, f"Unexpected or duplicate job {key}")
            n = int(panel[iid]["n"])
            require(job["rho"] is None and n == run["n"] and
                    all(job[k] == v for k, v in panel[iid].items()), f"Metadata mismatch {key}")
            rows = run["rows"]
            require(len(rows) == len(RATES), f"Missing budgets {key}")
            for row, c in zip(rows, RATES):
                require(row["c"] == c and row["budget"] == round(n*c, 9) and
                        math.isfinite(row["cpu"]) and 0 <= row["cpu"] <= run["cpu"] and
                        type(row["feasible"]) is bool, f"Invalid observation {key} c={c}")
                if row["feasible"]:
                    positive += 1
                    require(math.isfinite(row["cost"]) and row["cost"] > 0 and
                            0 <= row["found_cpu"] <= row["budget"] and
                            (row["mode"] != "review" or method == CAND),
                            f"Invalid incumbent {key} c={c}")
                else:
                    require(row["cost"] is None, f"Cost without feasible solution {key}")
            diag = run["diagnostics"]
            require(math.isfinite(run["cpu"]) and math.isfinite(run["job_cpu"]) and
                    0 <= run["cpu"] <= run["job_cpu"] and
                    type(diag["iterations"]) is int and diag["iterations"] >= 0 and
                    diag["iterations"] == sum(h["iterations"] for h in run["history"]),
                    f"Invalid clock or iteration count {key}")
            totals[method].update(iterations=diag["iterations"], search_cpu=run["cpu"],
                                  job_cpu=run["job_cpu"])
            if method == CAND:
                counts = [diag[k] for k in DIAGNOSTICS]
                require(all(type(n_) is int and n_ >= 0 for n_ in counts) and
                        counts == sorted(counts, reverse=True) and
                        math.isfinite(diag["cpu"]) and diag["cpu"] >= 0,
                        f"Invalid review counters {key}")
                totals[method].update({k: diag[k] for k in (*DIAGNOSTICS, "cpu")})
            records[key] = rows
    require(set(records) == expected, f"Coverage {len(records)}/{len(expected)}")
    require(audit["feasible_rows"] == positive, "T5 feasible-row count mismatch")
    return records, dict(sha256=sha, jobs=len(records), feasible_rows=positive, passed=audit["passed"]), totals


def bootstrap(panel):
    """Share cluster draws over all budgets and subgroups, preserving instance weights."""
    keys = sorted({v["cluster"] for v in panel.values()})
    pos = {k: j for j, k in enumerate(keys)}
    draw = np.random.default_rng(SEED).integers(0, len(keys), size=(DRAWS, len(keys)))

    def interval(values):
        if not values:
            return None
        sums, sizes = np.zeros(len(keys)), np.zeros(len(keys))
        for iid, value in values.items():
            j = pos[panel[iid]["cluster"]]
            sums[j] += value
            sizes[j] += 1
        num, den = sums[draw].sum(1), sizes[draw].sum(1)
        valid = den > 0
        lo, hi = np.percentile(num[valid]/den[valid], [2.5, 97.5])
        return dict(point=float(sums.sum()/sizes.sum()), low=float(lo), high=float(hi),
                    instances=len(values), clusters=int(np.count_nonzero(sizes)))

    return interval


def compare(records, ids, c, interval):
    """Pair by instance and offset. Only jointly feasible offsets contribute to cost."""
    idx = RATES.index(c)
    rate, cost = {}, {}
    both = gained = lost = neither = adopted = 0
    for iid in ids:
        diffs, costs = [], []
        for o in OFFSETS:
            x, y = records[CAND, iid, o][idx], records[REF, iid, o][idx]
            a, b = x["feasible"], y["feasible"]
            diffs.append(100.0*(a-b))
            adopted += int(a and x["mode"] == "review")
            if a and b:
                both += 1
                costs.append(100.0*(x["cost"]-y["cost"])/y["cost"])
            elif a:
                gained += 1
            elif b:
                lost += 1
            else:
                neither += 1
        rate[iid] = float(np.mean(diffs))
        if costs:
            cost[iid] = float(np.mean(costs))
    pairs = both+gained+lost+neither
    return dict(rate=interval(rate), cost=interval(cost), pairs=pairs, both=both,
                gained=gained, lost=lost, neither=neither, adopted=adopted,
                successes={REF: both+lost, CAND: both+gained})


def decide(full, groups, audit):
    final, mid = full["2.0"]["cost"], full["0.5"]["cost"]
    return dict(
        T1=all(full[str(c)]["rate"]["low"] > -1 for c in RATES),
        T2=final is not None and final["point"] <= -0.5 and final["high"] < 0,
        T3=mid is not None and mid["high"] < 1,
        T4=all(groups[g]["cost"] is not None and groups[g]["cost"]["point"] <= 0.5
               for g in SLA+SOURCES),
        T5=audit["passed"],  # read_records rejects absent, failed or mismatched offline audits.
    )


def evaluate(records, panel, totals, seen, audit):
    interval = bootstrap(panel)
    full = {str(c): compare(records, panel, c, interval) for c in RATES}
    groups = {}
    for field in ("sla", "group", "workflow"):
        for name in sorted({p[field] for p in panel.values()}):
            ids = [i for i, row in panel.items() if row[field] == name]
            groups[name] = compare(records, ids, 2.0, interval)
    checks = decide(full, groups, audit)
    sensitivity = {}
    if seen:
        raw = [i.strip() for i in seen.read_text(encoding="utf-8-sig").splitlines() if i.strip()]
        known = set(raw)
        require(len(known) == len(raw) == 40 and known <= set(panel), "Expected 40 unique panel IDs")
        clusters = {panel[i]["cluster"] for i in known}
        subsets = {"已观察": known, "其余": set(panel)-known,
                   "排除已观察簇": {i for i in panel if panel[i]["cluster"] not in clusters}}
        sensitivity = {k: compare(records, [i for i in panel if i in ids], 2.0, interval)
                       for k, ids in subsets.items()}
    overruns = {}
    for m in METHODS:
        overruns[m] = {}
        for idx, c in enumerate(RATES):
            obs = [max(0.0, rows[idx]["cpu"]-rows[idx]["budget"])
                   for key, rows in records.items() if key[0] == m]
            overruns[m][str(c)] = dict(median=float(np.median(obs)), maximum=max(obs))
    return dict(rules=checks, choice=CAND if all(checks.values()) else REF,
                all=full, groups=groups, sensitivity=sensitivity, diagnostics=totals,
                overrun_seconds=overruns, bootstrap=dict(seed=SEED, draws=DRAWS, confidence=0.95))


def fmt(x):
    return "无共同可行样本" if x is None else f"{x['point']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}]"


def pct(num, den):
    return f"{100*num/den:.2f}%" if den else "—"


def report(out):
    rules, full, totals = out["rules"], out["all"], out["diagnostics"]
    d = totals[CAND]
    lines = [
        "# 任务 S 开发集判定", "",
        "**V2.3**　" + "，".join(f"{k} {'通过' if v else '不通过'}" for k, v in rules.items()), "",
        f"按预定规则选出 **{out['choice']}**。", "",
        f"独立核验覆盖 {out['audit']['jobs']:,} 个作业和 {out['audit']['feasible_rows']:,} 条可行预算记录。",
        "判定使用未舍入数值。所有比较均为 V2.3 减 V2.2-floor，成本差以 V2.2-floor 为分母。", "",
        "- T1 要求三个预算下的可行率差区间下限都高于 −1 个百分点。",
        "- T2 要求 c=2.0 时成本差不超过 −0.5%，且区间上限低于 0%。",
        "- T3 要求 c=0.5 时成本差区间上限低于 +1%。",
        "- T4 要求 c=2.0 时三档 SLA 和三个来源组各自都有共同可行样本，成本差均不超过 +0.5%。",
        "- T5 要求所有可行预算记录通过独立离线核验。", "",
        "## 可行率和配对结果", "",
        "|c|V2.2-floor|V2.3|共同成功|新增|丢失|共同失败|最终采用补验解|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c, x in full.items():
        total = x["pairs"]
        rates = "|".join(f"{n}/{total} ({pct(n, total)})" for n in x["successes"].values())
        wins = x["successes"][CAND]
        adoption = f"{x['adopted']}/{wins}" if wins else "—"
        lines.append(f"|{c}|{rates}|{x['both']}|{x['gained']}|{x['lost']}|{x['neither']}|{adoption}|")
    lines += [
        "", "## 配对差值与 95% 区间", "",
        "同一实例按种子偏移配对，先在实例内平均，再对实例等权平均。成本差只用共同可行的配对，负值表示 V2.3 更便宜。",
        "按簇重采样 20,000 次，随机种子为 2026。T4 仅使用三档 SLA 和三个来源组。工作流和已观察实例分组仅作描述。", "",
        "|范围|c|可行率差（百分点）|共同可行成本差（%）|共同可行实例 / 总实例|共同可行配对 / 总配对|",
        "|---|---:|---|---|---:|---:|",
    ]
    groups = {**out["groups"], **out["sensitivity"]}
    for name, c, x in [("全部", k, v) for k, v in full.items()] + [(g, "2.0", v) for g, v in groups.items()]:
        common = x["cost"]["instances"] if x["cost"] else 0
        lines.append(f"|{name}|{c}|{fmt(x['rate'])}|{fmt(x['cost'])}|{common}/{x['rate']['instances']}|"
                     f"{x['both']}/{x['pairs']}|")
    if not out["sensitivity"]:
        lines += ["", "未提供已观察的 40 个实例 ID，无法分列这批实例、其余 200 例及排除重叠簇后的结果。"]
    lines += [
        "", "## 补充验证与计算开销", "",
        "下表汇总 c=2.0 的完整轨迹。候选按提议次数统计。补验可行比例只适用于实际完成补验的候选。", "",
        "|指标|数值|", "|---|---:|",
        f"|快速估计判定恢复超限|{d['screened']:,}|",
        f"|通过补验筛选|{d['eligible']:,}|",
        f"|启动补验|{d['attempted']:,}|",
        f"|预算内完成补验|{d['completed']:,}|",
        f"|其中可行|{d['feasible']:,} ({pct(d['feasible'], d['completed'])})|",
        f"|其中刷新全局最优|{d['improved']:,} ({pct(d['improved'], d['completed'])})|",
        f"|补验 CPU 秒及其占 V2.3 搜索时间比例|{d['cpu']:.3f} ({pct(d['cpu'], d['search_cpu'])})|", "",
        "|版本|完成迭代数|搜索 CPU 小时|作业 CPU 小时|", "|---|---:|---:|---:|",
    ]
    for m, t in totals.items():
        lines.append(f"|{m}|{t['iterations']:,}|{t['search_cpu']/3600:.4f}|{t['job_cpu']/3600:.4f}|")
    lines += ["", "预算观察点可能晚于截止时刻。仅纳入 found_cpu 不超过对应预算的解。", "",
              "|版本|c|观察超时中位数（秒）|观察超时最大值（秒）|", "|---|---:|---:|---:|"]
    for m, times in out["overrun_seconds"].items():
        for c, t in times.items():
            lines.append(f"|{m}|{c}|{t['median']:.6f}|{t['maximum']:.6f}|")
    return "\n".join(lines)+"\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rows", type=Path)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seen", type=Path, help="40 previously seen instance IDs, one per line")
    args = ap.parse_args()
    panel = read_panel()
    records, audit, totals = read_records(args.rows, args.audit, panel)
    result = dict(audit=audit, **evaluate(records, panel, totals, args.seen, audit))
    text = report(result)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, body in (("analysis_v23.json", json.dumps(result, ensure_ascii=False,
                                                          indent=1, allow_nan=False)+"\n"),
                           ("ANALYSIS_ZH.md", text)):
        with (args.out/filename).open("x", encoding="utf8", newline="\n") as stream:
            stream.write(body)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    print(text, end="")


if __name__ == "__main__":
    main()
