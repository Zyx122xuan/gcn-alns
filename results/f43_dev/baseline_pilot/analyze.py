"""Summarize the independently replayed pilot. No solver imports or selection knobs."""
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
BEST = "BA-HEFT-Best-of-Three"
RA = ("RA-MOMA-F50", "RA-MOMA-F150")
ARMS = tuple(m + "+R1" for m in RA)
SEARCH = ("V3.3", *RA, *ARMS, "Longest-First-Search+R1")
FIXED = ("Longest-First+R1", "BA-HEFT", "BA-HEFT+R1", BEST, "HEFT")
METHODS = SEARCH + FIXED
SIZES = ("small", "medium60")
TIERS = ("tight", "medium", "loose")


def read():
    audit = json.loads((HERE / "audit.json").read_bytes())
    manifest = (HERE / "manifest.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == audit["plan_sha256"]
    plan = json.loads(manifest)
    assert audit["verified"] == sum(r["layout"] is not None for r in audit["rows"])
    assert not audit["fast"] and audit["external_retry"] == "file"
    records = {(r["job"], r["method"]): r for r in audit["rows"]}
    rows, cpu = [], []
    for j, expected in enumerate(plan["jobs"]):
        path = HERE / "raw" / f"{j:03d}.json.gz"
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == audit["raw_sha256"][path.name]
        job = json.loads(gzip.decompress(data))
        assert job["job"] == expected
        cpu.append(job["job_cpu_s"])
        for r in job["rows"]:
            a = records.pop((j, r["method"]))
            assert all(r[k] == a[k] for k in r.keys() & a.keys())
            assert a["feasible"] == (a["cost"] is not None)
            rec = dict(a, raw=f"raw/{path.name}")
            if "ra" in r:
                stats = r["ra"]
                rec.update(stats, invalid_fraction=stats["invalid"] / stats["evaluations"]
                           if stats["evaluations"] else None)
                if "r1_stats" in r:
                    rec.update({"r1_" + k: v for k, v in r["r1_stats"].items()})
            rows.append(rec)
    assert not records and len(rows) == 510 and len(cpu) == 390
    assert {(r["iid"], r["method"], r["seed"]) for r in rows} == {
        (iid, name, seed) for iid in plan["inputs"] for name in METHODS
        for seed in ((1201, 1202) if name in SEARCH else (None,))}
    return rows, sum(cpu), audit


def select(rows):
    """A pair must match on both instance and seed. Never pool seeds across instances."""
    matched = {m: {(r["iid"], r["seed"]): r["cost"] for r in rows
                   if r["method"] == m and r["feasible"]} for m in ARMS}
    scores = {m: len(x) for m, x in matched.items()}
    if len(set(scores.values())) != 1:
        winner = max(ARMS, key=scores.get)
        return dict(criterion="feasible_runs", successes=scores, selected=winner,
                    supplement=next(m for m in ARMS if m != winner))
    common = sorted(matched[ARMS[0]].keys() & matched[ARMS[1]].keys())
    assert common, "The registered tie-break requires common runs"
    reference = {r["iid"]: r["cost"] for r in rows if r["method"] == BEST and r["feasible"]}
    pairs = defaultdict(list)
    for iid, seed in common:
        pairs[iid].append(seed)
    details = []
    for iid, seeds in pairs.items():
        assert reference.get(iid, 0) > 0, ("Missing registered denominator", iid)
        costs = {m: fmean(matched[m][iid, s] for s in seeds) for m in ARMS}
        details.append(dict(iid=iid, seeds=seeds, reference=reference[iid], mean_cost=costs,
                            ratio={m: costs[m] / reference[iid] for m in ARMS}))
    ratios = {m: fmean(x["ratio"][m] for x in details) for m in ARMS}
    assert ratios[ARMS[0]] != ratios[ARMS[1]], "Registered criteria tied"
    winner, other = sorted(ARMS, key=ratios.get)
    return dict(criterion="paired_instance_ratio", successes=scores, selected=winner,
                supplement=other, common_runs=len(common), instances=len(pairs),
                equal_weight_ratio=ratios, details=details)


def summarize(group):
    prices = defaultdict(list)
    for r in group:
        if r["feasible"]:
            prices[r["iid"]].append(r["cost"])
    return dict(runs=len(group), feasible=sum(r["feasible"] for r in group),
                timed_out=sum(r["timed_out"] for r in group),
                priced_instances=len(prices),
                cost=fmean(fmean(v) for v in prices.values()) if prices else None,
                cpu_s=fmean(r["cpu_s"] for r in group), total_cpu_s=sum(r["cpu_s"] for r in group),
                iterations=fmean(r["iterations"] for r in group))


def diagnostics(group):
    gen = [r["generation"] for r in group]
    n = sum(r["evaluations"] for r in group)
    bad = sum(r["invalid"] for r in group)
    return dict(runs=len(group), initial_complete=sum(r["initial_complete"] for r in group),
                initial_feasible=sum(r["initial_feasible"] for r in group),
                min_generation=min(gen), median_generation=median(gen), max_generation=max(gen),
                fewer_than_five=sum(g < 5 for g in gen), no_generation=gen.count(0),
                no_survivor_after_generation=sum(r["generation"] > 0 and r["new_survivors"] == 0
                                                 for r in group),
                total_new_survivors=sum(r["new_survivors"] for r in group),
                evaluations=n, invalid=bad, invalid_fraction=bad / n if n else None,
                eval_mean_cpu_s=sum(r["eval_cpu_s"] for r in group) / n if n else None)


def tables(rows):
    results, ra = [], []
    for size in ("all", *SIZES):
        for tier in ("all", *TIERS):
            for method in METHODS:
                group = [r for r in rows if r["method"] == method and
                         size in ("all", r["size"]) and tier in ("all", r["sla"])]
                base = dict(size=size, sla=tier, method=method, external_retry="file")
                results.append(dict(base, **summarize(group)))
                if method in RA + ARMS:
                    ra.append(dict(base, **diagnostics(group)))
    return results, ra


def write(name, body):
    path = HERE / name
    if path.exists():
        assert path.read_text(encoding="utf8") == body, path
    else:
        path.write_text(body, encoding="utf8", newline="\n")


def csv_table(name, rows):
    buf = io.StringIO()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    out = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    write(name, buf.getvalue())


def detail(results, ra):
    lines = ["# 开发小试分组结果", "",
             "费用仅取预算内达标部署，先对同一实例的达标种子取平均，再对有费用的实例等权平均。"
             "各方法覆盖的实例可能不同。CPU 秒及计数对所有运行取平均，含失败运行。", "",
             "计数列中，V3.3 为搜索迭代，Longest-First-Search+R1 为不同主部署数，"
             "RA-MOMA 为完整代数，确定性构造为核验次数。", ""]
    for size in SIZES:
        for tier in TIERS:
            lines.extend([f"## {size} · {tier}", "",
                          "|方法|达标|计费实例数|费用均值|CPU 秒均值|计数均值|超时失效|",
                          "|---|---:|---:|---:|---:|---:|---:|"])
            for r in results:
                if (r["size"], r["sla"]) != (size, tier):
                    continue
                price = "—" if r["cost"] is None else f'{r["cost"]:.3f}'
                lines.append(f'|{r["method"]}|{r["feasible"]}/{r["runs"]}|{r["priced_instances"]}|'
                             f'{price}|{r["cpu_s"]:.3f}|{r["iterations"]:.1f}|{r["timed_out"]}|')
            lines.append("")
    lines.extend(["## RA-MOMA 种群与评估", "",
                  "原始行覆盖整个搜索预算，加 R1 行统计前 90% 的搜索。初始达标表示已完成评估的初始个体中"
                  "至少有一个达标。第 0 代为初始种群。无效占比和单次耗时按已完成的目标评估汇总。"
                  "新个体数统计进入下一代的子代或局部强化候选，允许基因重复。", "",
                  "|规模|方法|初始完整|初始达标|代数最小 / 中位 / 最大|不足 5 代|无效评估 / 总数|比例|毫秒 / 次|新个体数|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in ra:
        if r["size"] == "all" or r["sla"] != "all":
            continue
        lines.append(f'|{r["size"]}|{r["method"]}|{r["initial_complete"]}/{r["runs"]}|'
                     f'{r["initial_feasible"]}/{r["runs"]}|{r["min_generation"]} / '
                     f'{r["median_generation"]:g} / {r["max_generation"]}|{r["fewer_than_five"]}/{r["runs"]}|'
                     f'{r["invalid"]}/{r["evaluations"]}|{r["invalid_fraction"]:.2%}|'
                     f'{1000*r["eval_mean_cpu_s"]:.3f}|{r["total_new_survivors"]}|')
    lines += ["", "详见[逐次结果](runs.csv)、[分组统计](summary.csv)、[按规模与档位拆分的种群诊断](ra.csv)"
              "和[预注册选择计算](selection.json)。"]
    return "\n".join(lines) + "\n"


def main():
    assert __debug__
    rows, cpu, audit = read()
    choice = select(rows)
    choice.update(external_retry="file", physical_cpu_s=cpu, verified=audit["verified"],
                  plan_sha256=audit["plan_sha256"])
    print({k: v for k, v in choice.items() if k != "details"})
    results, ra = tables(rows)
    csv_table("runs.csv", rows)
    csv_table("summary.csv", results)
    csv_table("ra.csv", ra)
    write("selection.json", json.dumps(choice, indent=2, allow_nan=False) + "\n")
    write("DETAIL_ZH.md", detail(results, ra))
    for r in results:
        if r["size"] == r["sla"] == "all":
            print(r["method"], r["feasible"], "/", r["runs"], "expired", r["timed_out"])


if __name__ == "__main__":
    main()
