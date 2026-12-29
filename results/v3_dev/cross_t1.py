"""Descriptive T1 cross-check. Compare two searches under two fault models at c=2.

python -B results/v3_dev/cross_t1.py MAIN_DIR CROSS_DIR --out DIR
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

if __package__:
    from . import analyze_t1 as stats
else:
    import analyze_t1 as stats


V3, V22 = METHODS = (stats.CAND, stats.FLOOR)
OLD, REPLAY, F2 = "first_start", "reassessed", "f2"
FINAL = 2.0
# A and B identify the scoring rule as well as the search algorithm.
CONTRASTS = {
    "methods_old": ((OLD, V3), (OLD, V22)),
    "methods_f2": ((F2, V3), (F2, V22)),
    "methods_reassessed": ((REPLAY, V3), (REPLAY, V22)),
    "search_v3": ((F2, V3), (REPLAY, V3)),
    "search_floor": ((F2, V22), (REPLAY, V22)),
    "replay_v3": ((REPLAY, V3), (OLD, V3)),
    "replay_floor": ((REPLAY, V22), (OLD, V22)),
}
NAMES = {OLD: "旧模型", REPLAY: "旧解按 F2 重验", F2: "F2"}


def read_cross(path, panel):
    source = path / "panel.jsonl.gz"
    raw_audit = (path / "audit.json").read_bytes()
    audit = json.loads(raw_audit, object_pairs_hook=stats.unique_object)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    pending = {(m, i, o) for i in panel for o in stats.OFFSETS for m in METHODS}
    stats.require(audit["passed"] is True and audit["jobs"] == len(pending)
                  and audit["panel_sha256"] == sha and audit["pilot"] is False
                  and audit["model"] == OLD and audit["phase"] == "cross",
                  "Cross audit failed or mismatched")
    old, replay = {}, {}
    rows = positive = 0
    with gzip.open(source, "rt", encoding="utf8") as stream:
        for line in stream:
            run = json.loads(line, object_pairs_hook=stats.unique_object)
            job = run["job"]
            key = m, i, o = job["method"], job["iid"], job["offset"]
            stats.require(type(o) is int and key in pending, f"Unexpected or duplicate cross job {key}")
            pending.remove(key)
            n = int(panel[i]["n"])
            stats.require(run["model"] == OLD and run.get("n", n) == n
                          and all(job[k] == v for k, v in panel[i].items()), f"Wrong cross metadata {key}")
            rates = tuple(x["c"] for x in run["rows"])
            stats.require(rates == stats.RATES, f"Wrong cutoffs {key}")
            for x, c in zip(run["rows"], rates):
                price = stats.observation(x, n, c, run["deployments"], key)
                rows += 1
                positive += int(price is not None)
                if c == FINAL:
                    old[key] = price
    stats.require(not pending, f"Missing {len(pending)} cross jobs")
    stats.require(positive == audit["feasible_rows"] and audit["rows"] == rows,
                  "Cross audit row mismatch")
    stats.require(hashlib.sha256(source.read_bytes()).hexdigest() == sha, "Cross file changed")
    for result in audit["reassessed"]:
        key = result["method"], result["iid"], result["offset"]
        stats.require(type(key[2]) is int and key in old and key not in replay,
                      f"Unexpected or duplicate reassessment {key}")
        ok, price = result["feasible"], result["cost"]
        stats.require(type(ok) is bool and result.get("c", FINAL) == FINAL, f"Bad reassessment {key}")
        if ok:
            stats.require(old[key] is not None and stats.number(price) and price > 0,
                          f"Missing original solution or invalid F2 cost {key}")
        else:
            stats.require(price is None, f"Infeasible reassessment with a cost {key}")
        replay[key] = price
    stats.require(old.keys() == replay.keys(), "Incomplete reassessment")
    summary = dict(panel_sha256=sha, audit_sha256=hashlib.sha256(raw_audit).hexdigest(),
                   jobs=len(old), rows=rows, feasible_rows=positive, reassessed=len(replay),
                   passed=audit["passed"])
    return old, replay, summary


def paired(prices, ids, interval, left, right):
    # Reuse the primary analysis with its original orientation and three matched offsets.
    records = {
        (label, i, o, FINAL): prices[mode][m, i, o]
        for label, (mode, m) in ((V3, left), (V22, right))
        for i in ids for o in stats.OFFSETS
    }
    return stats.compare(records, ids, V22, FINAL, interval)


def flips(prices, ids, method):
    keys = [(method, i, o) for i in ids for o in stats.OFFSETS]
    ok = [k for k in keys if prices[OLD][k] is not None]
    lost = [k for k in ok if prices[REPLAY][k] is None]
    return dict(runs=len(keys), no_original=len(keys)-len(ok), originals=len(ok),
                retained=len(ok)-len(lost), lost=len(lost), affected_ids=len({k[1] for k in lost}),
                percent_lost=100*len(lost)/len(ok) if ok else None)


def analyze(prices, panel, draws=stats.DRAWS):
    interval = stats.bootstrap(panel, draws=draws)
    groups = {"all": list(panel)}
    for field, names in (("sla", stats.SLA), ("group", stats.SOURCES)):
        for name in names:
            groups[name] = [i for i, r in panel.items() if r[field] == name]
    result = {}
    for name, ids in groups.items():
        if ids:
            result[name] = dict(
                instances=len(ids), clusters=len({panel[i]["cluster"] for i in ids}),
                flips={m: flips(prices, ids, m) for m in METHODS},
                comparisons={k: paired(prices, ids, interval, a, b) for k, (a, b) in CONTRASTS.items()})
    return result


def loss_rate(x):
    return stats.count_text(x["lost"], x["originals"]) if x["originals"] else "无可重验解"


def table(lines, cohort, keys):
    lines += ["|A|B|A 可行|B 可行|可行率差（百分点）|共同可行成本差（%）|共同可行配对|共同可行实例|仅 A 可行|仅 B 可行|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in keys:
        a, b = (f"{m}（{NAMES[mode]}）" for mode, m in CONTRASTS[k])
        x = cohort["comparisons"][k]
        n = x["pairs"]
        common = x["cost"]["instances"] if x["cost"] else 0
        lines.append(f"|{a}|{b}|{stats.count_text(x['candidate_success'], n)}|"
                     f"{stats.count_text(x['reference_success'], n)}|{stats.fmt(x['rate'])}|"
                     f"{stats.fmt(x['cost'])}|{x['both']}/{n}|{common}/{cohort['instances']}|"
                     f"{x['gained']}|{x['lost']}|")
    lines.append("")


def report(data):
    primary = data["cohorts"]["decision"]["all"]["flips"]
    lines = ["# T1 补充分析（c=2.0）", "",
             f"在排除既定清单的开发子集中，旧模型选出的可行解改用 F2 核验后，"
             f"V3 有 {loss_rate(primary[V3])} 未通过，V2.2-floor 有 {loss_rate(primary[V22])} 未通过。",
             "", "这里的旧模型指 first_start。表中“旧模型”和“F2”均按各自模型搜索并验证。"
             "“旧解按 F2 重验”保留旧搜索选中的部署，只更换核验模型。"
             "没有旧解的作业仍计为搜索失败，单独列出，不计入翻转分母。", "",
             "差值为 A 减 B，成本以 B 为分母，负数表示 A 更便宜。"
             "方括号给出 95% 区间。本分析只描述结果，不改变主对比的 T1 至 T4 判定。", ""]
    for label, title in (("decision", "排除既定清单"), ("full", "完整开发集")):
        cohort = data["cohorts"][label]["all"]
        lines += [f"## {title}（{cohort['instances']} 例，{cohort['clusters']} 簇）", "",
                  "### 同一条件下比较 V3 与 V2.2-floor", ""]
        table(lines, cohort, ("methods_old", "methods_f2", "methods_reassessed"))
        lines += ["### 同一算法按 F2 评估两种搜索结果", ""]
        table(lines, cohort, ("search_v3", "search_floor"))
        lines += ["### 保持部署不变，改用 F2 核验", "",
                  "|算法|原作业|无旧解|有旧解|F2 仍可行|转为不可行 / 有旧解|至少一次翻转的实例|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for m, x in cohort["flips"].items():
            lines.append(f"|{m}|{x['runs']}|{x['no_original']}|{x['originals']}|{x['retained']}|"
                         f"{loss_rate(x)}|{x['affected_ids']}/{cohort['instances']}|")
        lines.append("")
        table(lines, cohort, ("replay_v3", "replay_floor"))
    lines += ["## 统计与局限", "",
              "所有可行率均以同一批实例的全部三个偏移为分母。成本只在双方均可行的同实例同偏移上计算。"
              "先在每个实例内对有效偏移求平均，再给每个实例同等权重。"
              "每个样本范围按簇有放回抽样 20,000 次，随机种子为 2026，取第 2.5 与 97.5 百分位。"
              "机器可读结果另列 SLA 和来源分组。", "",
              "同一实例的偏移 970、971、972 只用来配对，搜索过程可能随模型改变。"
              "重验仅覆盖旧搜索在该预算下选中的部署，不能说明其余候选中是否还有 F2 可行解。"
              "各行共同可行样本可能不同，不能把几行成本差直接相减来归因。"]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_dir", type=Path)
    parser.add_argument("cross_dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sets = stats.inputs()
    old, replay, old_audit = read_cross(args.cross_dir, sets["full"])
    raw_main = (args.main_dir / "audit.json").read_bytes()
    main_records, main_audit = stats.read_records(args.main_dir / "panel.jsonl.gz",
                                                  args.main_dir / "audit.json", sets["full"])
    stats.require(json.loads(raw_main)["phase"] == "main"
                  and raw_main == (args.main_dir / "audit.json").read_bytes(), "Main audit mismatch")
    main_audit["audit_sha256"] = hashlib.sha256(raw_main).hexdigest()
    fresh = {k: main_records[k+(FINAL,)] for k in old}
    prices = {F2: fresh, OLD: old, REPLAY: replay}
    output = dict(audits={OLD: old_audit, F2: main_audit},
                  design=dict(c=FINAL, seed=stats.SEED, draws=stats.DRAWS, offsets=stats.OFFSETS,
                              panel_sha256_lf=stats.PANEL_SHA, seen_sha256_lf=stats.SEEN_SHA,
                              confidence=0.95, contrasts=CONTRASTS),
                  cohorts={k: analyze(prices, sets[k]) for k in ("decision", "full")})
    text = report(output)
    files = {"cross_t1.json": json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
             "CROSS_ZH.md": text}
    args.out.mkdir(exist_ok=True, parents=True)
    stats.require(not any((args.out / name).exists() for name in files), "Choose a new output path")
    for name, body in files.items():
        with (args.out / name).open("x", encoding="utf8", newline="\n") as stream:
            stream.write(body)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    print(text.split("## 完整开发集")[0], end="")


if __name__ == "__main__":
    main()
