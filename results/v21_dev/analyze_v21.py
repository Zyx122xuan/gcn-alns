"""Rules R1-R4 for Task O. Averages within an instance first, then over instances
(pre-agreed rules, section 6). Whole clusters are resampled 20,000 times, seed 2026.

python -B results/v21_dev/analyze_v21.py <panel.jsonl.gz> --out <dir>
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

RATES = (0.1, 0.5, 2.0)
REF = "v1.2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panel", type=Path, default=Path("results/v11_search_dev/panel.csv"))
    ap.add_argument("--candidates", default="V2.1,V2-lite")
    a = ap.parse_args()
    P = {r["iid"]: r for r in csv.DictReader(a.panel.open(encoding="utf8"))}
    R, meta, offsets = {}, {}, set()
    with gzip.open(a.rows, "rt", encoding="utf8") as f:
        for r in map(json.loads, f):
            j = r["job"]
            offsets.add(j["offset"])
            for x in r["rows"]:
                key = j["method"], j["iid"], j["offset"], float(x["c"])
                if key in R:
                    raise SystemExit(f"duplicate {key}")
                R[key] = x["feasible"], x["cost"], x["active_tasks"]
            meta[j["method"], j["iid"], j["offset"]] = r
    offsets = sorted(offsets)
    names = [m for m in a.candidates.split(",")]
    for m in names+[REF]:
        for i in P:
            for o in offsets:
                if any((m, i, o, c) not in R for c in RATES):
                    raise SystemExit(f"missing {m} {i} {o}")
    if len(offsets) != 3 or len(P) != 240:
        raise SystemExit("panel is not 240 instances x 3 offsets")
    keys = sorted({r["cluster"] for r in P.values()})
    pos = {k: n for n, k in enumerate(keys)}
    draw = np.random.default_rng(2026).integers(0, len(keys), size=(20000, len(keys)))

    def boot(v):
        s, n = np.zeros(len(keys)), np.zeros(len(keys))
        for i, x in v.items():
            s[pos[P[i]["cluster"]]] += x
            n[pos[P[i]["cluster"]]] += 1
        num, den = s[draw].sum(1), n[draw].sum(1)
        q = np.percentile(num[den > 0]/den[den > 0], [2.5, 97.5])
        return dict(point=float(s.sum()/n.sum()), low=float(q[0]), high=float(q[1]), instances=int(n.sum()))

    def compare(m, c, ids):
        rate, cost = {}, {}
        for i in ids:
            z = [(R[m, i, o, c], R[REF, i, o, c]) for o in offsets]
            rate[i] = float(np.mean([100.*(x[0]-y[0]) for x, y in z]))
            d = [100.*(x[1]-y[1])/y[1] for x, y in z if x[0] and y[0]]
            if d:
                cost[i] = float(np.mean(d))
        return dict(rate=boot(rate), cost=boot(cost))

    split = lambda k: {v: [i for i in P if P[i][k] == v] for v in sorted({r[k] for r in P.values()})}
    groups = {**split("group"), **split("sla"), **split("workflow")}
    out = dict(offsets=offsets, clusters=len(keys), methods={})
    fmt = lambda x: f"{x['point']:+.2f} [{x['low']:+.2f}, {x['high']:+.2f}]"
    L = ["# 任务 O 判定（候选减 v1.2；可行率差为百分点，成本差为 %；方括号为簇 bootstrap 95% 区间）", ""]
    for m in names:
        full = {str(c): compare(m, c, list(P)) for c in RATES}
        sub = {g: compare(m, 2.0, ids) for g, ids in groups.items()}
        t, k = sub["tight"]["rate"], full["2.0"]["cost"]
        rules = dict(R1=t["point"] >= 5 and t["low"] > 0,
                     R2=all(full[str(c)]["rate"]["low"] > -2 for c in RATES),
                     R3=k["point"] <= 0 and k["high"] < .5,
                     R4=all(sub[g]["rate"]["point"] >= -2 for g in split("group")))
        out["methods"][m] = dict(rules=rules, adopted=all(rules.values()), all=full, groups=sub)
        L += [f"## {m}", "", "规则："+"，".join(f"{r} {'通过' if ok else '不通过'}" for r, ok in rules.items()), "",
              "|范围|c|可行率差|共同可行成本差|", "|---|---:|---|---|"]
        L += [f"|全部|{c}|{fmt(full[str(c)]['rate'])}|{fmt(full[str(c)]['cost'])}|" for c in RATES]
        L += [f"|{g}|2.0|{fmt(x['rate'])}|{fmt(x['cost'])}|" for g, x in sub.items()]+[""]
    L += ["## 可行率（%）与主动任务", "", "|方法|0.1|0.5|2.0|c=2.0 可行解含主动备份的比例|", "|---|---:|---:|---:|---:|"]
    for m in [REF]+names:
        z = [R[m, i, o, 2.0] for i in P for o in offsets if R[m, i, o, 2.0][0]]
        v = [100*np.mean([R[m, i, o, c][0] for i in P for o in offsets]) for c in RATES]
        out["methods"].setdefault(m, {})["feasible"] = [float(x) for x in v]
        L.append(f"|{m}|"+"|".join(f"{x:.2f}" for x in v)+f"|{100*np.mean([(x[2] or 0) > 0 for x in z]):.1f}|")
    sw = [h["start"]/r["rows"][2]["budget"] for (m, _, _), r in meta.items() if m == "V2.1"
          for h in [next((h for h in r["history"] if h["mode"] != "find"), None)] if h]
    if sw:
        n = sum(k[0] == "V2.1" for k in meta)
        out["switch"] = dict(runs=n, switched=len(sw), median_budget_share=float(np.median(sw)))
        L += ["", f"V2.1 转入降成本阶段：{len(sw)}/{n} 条，转入时刻占 c=2.0 预算的中位数 {100*np.median(sw):.1f}%。"]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"analysis_v21.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)+"\n", encoding="utf8", newline="\n")
    (a.out/"ANALYSIS_ZH.md").write_text("\n".join(L)+"\n", encoding="utf8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
