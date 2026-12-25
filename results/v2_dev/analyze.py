"""Offline Task N statistics and Chinese brief generator.

The script consumes ``panel.jsonl`` from :mod:`panel_run`, computes the
pre-agreed cluster bootstrap rules, and emits a provenance-free compact
row file for independent re-analysis.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/v2_dev"
RATES = (0.1, 0.5, 2.0)
METHODS = ("v1.2", "V2", "V2-lite", "V2-pool", "V2-op", "RA-MOMA-exact")
V2_METHODS = ("V2", "V2-lite", "V2-pool", "V2-op")


def read_rows(path: Path = OUT / "panel.jsonl"):
    panel = {}
    index = {}
    trajectories = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            job = record["job"]
            panel[job["iid"]] = job
            trajectories.append(record)
            for row in record["rows"]:
                x = dict(job, **row)
                x["c"] = float(x["c"])
                x["feasible"] = bool(x["feasible"])
                x["cost"] = None if x["cost"] is None else float(x["cost"])
                x["cpu"] = float(x["cpu"])
                x["pool_cpu_share"] = float(x.get("pool_cpu_share", 0.0))
                index[(x["iid"], x["method"], int(x["rep"]), x["c"])] = x
    return panel, index, trajectories


def _cluster_values(ids, clusters, index, method, reference, c):
    by_cluster = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for iid in ids:
        cl = clusters[iid]
        for rep in range(3):
            a = index[iid, method, rep, c]
            b = index[iid, reference, rep, c]
            by_cluster[cl][0] += int(a["feasible"]) - int(b["feasible"])
            by_cluster[cl][1] += 1
            if a["feasible"] and b["feasible"] and b["cost"] not in (None, 0):
                by_cluster[cl][2] += 1
                by_cluster[cl][3] += 100.0 * (a["cost"] - b["cost"]) / b["cost"]
    return by_cluster


def bootstrap(ids, clusters, index, method, reference="v1.2", c=2.0):
    values = _cluster_values(ids, clusters, index, method, reference, c)
    keys = sorted(values)
    if not keys:
        return {"clusters": 0, "feasible_diff_pp": None}
    arr = np.asarray([values[k] for k in keys], dtype=float)
    point = arr[:, 0].sum() / arr[:, 1].sum() * 100.0
    common = int(arr[:, 2].sum())
    point_cost = float(arr[:, 3].sum() / common) if common else None
    rng = np.random.default_rng(2026)
    draws = rng.integers(0, len(keys), size=(20_000, len(keys)))
    fd = arr[draws, 0].sum(axis=1) / arr[draws, 1].sum(axis=1) * 100.0
    den = arr[draws, 2].sum(axis=1)
    num = arr[draws, 3].sum(axis=1)
    costs = num[den > 0] / den[den > 0]
    return {
        "clusters": len(keys),
        "common_runs": common,
        "feasible_diff_pp": float(point),
        "feasible_low": float(np.percentile(fd, 2.5)),
        "feasible_high": float(np.percentile(fd, 97.5)),
        "cost_diff_pct": point_cost,
        "cost_low": None if len(costs) == 0 else float(np.percentile(costs, 2.5)),
        "cost_high": None if len(costs) == 0 else float(np.percentile(costs, 97.5)),
        "valid_cost_bootstrap": int(len(costs)),
    }


def bootstrap_multi(ids, clusters, index, method, reference="v1.2", rates=RATES):
    """Bootstrap a feasible-rate difference pooled across the three budgets."""

    values = defaultdict(lambda: [0.0, 0.0])
    for iid in ids:
        cl = clusters[iid]
        for rep in range(3):
            for c in rates:
                a = index[iid, method, rep, c]
                b = index[iid, reference, rep, c]
                values[cl][0] += int(a["feasible"]) - int(b["feasible"])
                values[cl][1] += 1
    keys = sorted(values)
    if not keys:
        return {"clusters": 0, "feasible_diff_pp": None}
    arr = np.asarray([values[k] for k in keys], dtype=float)
    point = arr[:, 0].sum() / arr[:, 1].sum() * 100.0
    rng = np.random.default_rng(2026)
    draws = rng.integers(0, len(keys), size=(20_000, len(keys)))
    fd = arr[draws, 0].sum(axis=1) / arr[draws, 1].sum(axis=1) * 100.0
    return {
        "clusters": len(keys),
        "feasible_diff_pp": float(point),
        "feasible_low": float(np.percentile(fd, 2.5)),
        "feasible_high": float(np.percentile(fd, 97.5)),
    }


def group_stats(panel, index, method, reference="v1.2"):
    groups = {
        "all": sorted(panel),
        "real_small": sorted(i for i, x in panel.items() if x["group"] == "small"),
        "synthetic_medium": sorted(
            i for i, x in panel.items() if x["group"] == "medium60"
        ),
        "real_medium": sorted(
            i for i, x in panel.items() if x["group"] == "real_medium"
        ),
    }
    out = {}
    for label, ids in groups.items():
        out[label] = {}
        for c in RATES:
            rows = [index[i, method, r, c] for i in ids for r in range(3)]
            ref = [index[i, reference, r, c] for i in ids for r in range(3)]
            common = [
                (a, b)
                for a, b in zip(rows, ref)
                if a["feasible"] and b["feasible"] and b["cost"]
            ]
            out[label][str(c)] = {
                "n": len(rows),
                "feasible": sum(x["feasible"] for x in rows),
                "rate": sum(x["feasible"] for x in rows) / len(rows) if rows else None,
                "common_runs": len(common),
                "cost_diff_pct": (
                    None
                    if not common
                    else float(
                        np.mean([100 * (a["cost"] - b["cost"]) / b["cost"] for a, b in common])
                    )
                ),
            }
    return out


def first_feasible(index, panel, method):
    out = {}
    for iid in panel:
        vals = [
            index[iid, method, r, 2.0]["cpu"]
            for r in range(3)
            if index[iid, method, r, 2.0]["feasible"]
        ]
        out[iid] = min(vals) if vals else None
    return out


def trajectory_stats(trajectories):
    out = {}
    for method in METHODS:
        rows = [x for x in trajectories if x["job"]["method"] == method]
        total_cpu = sum(float(x.get("total_cpu", x.get("job_cpu", 0.0))) for x in rows)
        pool_cpu = sum(float(x.get("pool_cpu_seconds", 0.0)) for x in rows)
        first_step_cpus = [
            float(e["cpu"])
            for x in rows
            for h in x.get("history", [])
            for e in h.get("events", [])[:1]
        ]
        out[method] = {
            "jobs": len(rows),
            "cpu_seconds": total_cpu,
            "cpu_hours": total_cpu / 3600.0,
            "pool_cpu_seconds": pool_cpu,
            "pool_cpu_share": pool_cpu / total_cpu if total_cpu else 0.0,
            "pool_simulations": sum(int(x.get("pool_simulations", 0)) for x in rows),
            "first_step_cpu_median": (
                float(np.median(first_step_cpus)) if first_step_cpus else None
            ),
        }
    return out


def compact_rows(index):
    """Write rows without input paths, hashes, cluster IDs, or provenance."""

    fields = [
        "iid",
        "method",
        "rep",
        "offset",
        "group",
        "workflow",
        "sla",
        "c",
        "budget",
        "cpu",
        "wall",
        "iterations",
        "feasible",
        "cost",
        "active_tasks",
        "best_round",
        "best_mode",
        "return_round",
        "return_mode",
        "pool_simulations",
        "pool_cpu_seconds",
        "pool_cpu_share",
    ]
    rows = []
    for x in index.values():
        rows.append({k: x.get(k) for k in fields})
    rows.sort(key=lambda x: (x["iid"], x["method"], x["rep"], x["c"]))
    path = OUT / "rows_compact.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def brief(result):
    lines = [
        "# RC-ALNS v2 开发集评估简报",
        "",
        "本简报只使用 `results/v11_search_dev/panel.csv` 的 240 例开发输入。没有读取或运行测试、封存数据。v1.2 冻结文件保持不变，v2 代码和配置位于新增文件。",
        "",
        "## 预先约定的规则",
        "",
        "开发阶段的规则 R1–R4、bootstrap 次数和随机种子见 [`预先约定规则`](PREREG_ZH.md)。以下结果只按预先约定的差值和基础组合簇区间计算。",
        "",
        "## 规则对照",
        "",
        "|方法|R1|R2|R3|R4|描述性采纳判断|",
        "|---|---|---|---|---|---|",
    ]
    for method in V2_METHODS:
        c = result["comparisons"][method]
        tight = c["tight_c2_2.0"]
        all_rates = [c[f"all_{x}"]["feasible_low"] for x in RATES]
        r1 = tight["feasible_diff_pp"] >= 5 and tight["feasible_low"] > 0
        r2 = all(x > -2 for x in all_rates)
        r3 = (
            c["all_2.0"]["cost_diff_pct"] is not None
            and c["all_2.0"]["cost_diff_pct"] <= 0
            and c["all_2.0"]["cost_high"] < 0.5
        )
        r4 = all(
            c[f"{g}_2.0"]["feasible_diff_pp"] >= -2
            for g in ("real_small", "real_medium", "synthetic_medium")
        )
        lines.append(
            f"|{method}|{'通过' if r1 else '不通过'}|{'通过' if r2 else '不通过'}|{'通过' if r3 else '不通过'}|{'通过' if r4 else '不通过'}|{'满足' if r1 and r2 and r3 and r4 else '未满足'}|"
        )
    lines += [
        "",
        "## 对 v1.2 的差值和簇 bootstrap 95% 区间",
        "",
        "三档合并把 c=0.1、0.5、2.0 的预算行合并计算。成本差使用全部实例在 c=2.0 下的共同可行运行。",
        "",
        "|方法|三档合并可行率差（百分点）|tight 档 c=2.0 可行率差（百分点）|c=2.0 共同可行成本差|",
        "|---|---:|---:|---:|",
    ]
    for method in V2_METHODS:
        combined = result["combined_3tier"][method]
        tight = result["comparisons"][method]["tight_c2_2.0"]
        all_c2 = result["comparisons"][method]["all_2.0"]
        lines.append(
            f"|{method}|{combined['feasible_diff_pp']:.3f} [{combined['feasible_low']:.3f}, {combined['feasible_high']:.3f}]|"
            f"{tight['feasible_diff_pp']:.3f} [{tight['feasible_low']:.3f}, {tight['feasible_high']:.3f}]|"
            f"{all_c2['cost_diff_pct']:.3f}% [{all_c2['cost_low']:.3f}%, {all_c2['cost_high']:.3f}%]|"
        )
    lines += ["", "## 可行率和共同可行成本差", ""]
    for method in V2_METHODS:
        lines += [f"### {method}", "", "|分组|c|可行率|共同可行成本差|", "|---|---:|---:|---:|"]
        for group, data in result["groups"][method].items():
            for c in RATES:
                row = data[str(c)]
                cost = "—" if row["cost_diff_pct"] is None else f"{row['cost_diff_pct']:.3f}%"
                lines.append(f"|{group}|{c}|{row['rate']:.3f}|{cost}|")
    lines += ["", "## 首次可行时间、主动任务和池内模拟", ""]
    for method, stats in result["trajectory"].items():
        lines.append(
            f"- **{method}** 的累计 CPU 为 {stats['cpu_hours']:.3f} 小时，池内模拟 {stats['pool_simulations']} 次，占搜索 CPU {100*stats['pool_cpu_share']:.3f}%。"
        )
    lines += ["", "## 仅在 V2 解出或仅在 v1.2 解出的实例", ""]
    lines.append("- V2 至少一次解出而 v1.2 三次均未解出：" + ("、".join(result["only_v2"]) or "无"))
    lines.append("- v1.2 至少一次解出而 V2 三次均未解出：" + ("、".join(result["only_v12"]) or "无"))
    lines += ["", "## 复算数据", "", "压缩行数据见 [`rows_compact.csv`](rows_compact.csv)，其中去掉了输入 provenance 字段。"]
    return "\n".join(lines) + "\n"


def main():
    panel, index, trajectories = read_rows()
    expected = len(panel) * len(METHODS) * 3 * len(RATES)
    if len(index) != expected:
        raise RuntimeError(f"incomplete panel run {len(index)} != {expected}")
    clusters = {iid: row["cluster"] for iid, row in panel.items()}
    comparisons = {}
    combined_3tier = {}
    for method in V2_METHODS:
        data = {}
        for group, ids in {
            "all": sorted(panel),
            "real_small": sorted(i for i, x in panel.items() if x["group"] == "small"),
            "synthetic_medium": sorted(i for i, x in panel.items() if x["group"] == "medium60"),
            "real_medium": sorted(i for i, x in panel.items() if x["group"] == "real_medium"),
            "tight_c2": sorted(i for i, x in panel.items() if x["sla"] == "tight"),
        }.items():
            for c in RATES:
                data[f"{group}_{c}"] = bootstrap(ids, clusters, index, method, c=c)
        comparisons[method] = data
        combined_3tier[method] = bootstrap_multi(
            sorted(panel), clusters, index, method, rates=RATES
        )

    grouped = {m: group_stats(panel, index, m) for m in V2_METHODS}
    v12_first = first_feasible(index, panel, "v1.2")
    v2_first = first_feasible(index, panel, "V2")
    only_v2, only_v12 = [], []
    for iid in sorted(panel):
        v12_any = any(index[iid, "v1.2", r, 2.0]["feasible"] for r in range(3))
        v2_any = any(index[iid, "V2", r, 2.0]["feasible"] for r in range(3))
        if v2_any and not v12_any:
            only_v2.append(iid)
        if v12_any and not v2_any:
            only_v12.append(iid)
    result = {
        "panel_instances": len(panel),
        "rows": len(index),
        "comparisons": comparisons,
        "combined_3tier": combined_3tier,
        "groups": grouped,
        "trajectory": trajectory_stats(trajectories),
        "first_feasible_cpu": {"v1.2": v12_first, "V2": v2_first},
        "only_v2": only_v2,
        "only_v12": only_v12,
    }
    (OUT / "analysis.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    compact = compact_rows(index)
    (OUT / "BRIEF_ZH.md").write_text(brief(result), encoding="utf-8")
    sums = []
    for path in (OUT / "analysis.json", OUT / "BRIEF_ZH.md", compact):
        sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(index), "output": [str(compact), str(OUT / 'BRIEF_ZH.md')]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

