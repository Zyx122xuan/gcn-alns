"""Task R rules and tables. Means within an instance first, then over instances. Whole clusters are
resampled 20,000 times, seed 2026, two-sided 95% intervals.

python -B results/v22_dev/analyze_v22.py <main.jsonl.gz> <capacity.jsonl.gz> --out <dir>
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

RATES = (0.1, 0.5, 2.0)
BA, V21, F50, F150 = "BA-HEFT+R1", "v2.1", "RA-MOMA-F50", "RA-MOMA-F150"
CAND = ("V2.2-floor", "V2.2-seeded")
SIMPLE = (BA, "HEFT+RA+R1", "Reactive-Only+RA+R1")
SEARCH = (V21, *CAND, F50, F150)
MAIN, CAP = SEARCH+SIMPLE, (V21, *CAND, F50, *SIMPLE)
OFFSETS, RHO = (930, 931, 932), (4.0, 2.5, 1.6)


def read(path):
    out = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        for r in map(json.loads, f):
            j = r["job"]
            k = j["rho"], j["method"], j["iid"], j["offset"]
            if k in out:
                raise SystemExit(f"duplicate {k}")
            out[k] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main", type=Path)
    ap.add_argument("capacity", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panel", type=Path, default=Path("results/v11_search_dev/panel.csv"))
    ap.add_argument("--partial", action="store_true", help="script test only: skip the coverage check")
    a = ap.parse_args()
    P = {r["iid"]: r for r in csv.DictReader(a.panel.open(encoding="utf8"))}
    A, B = read(a.main), read(a.capacity)
    offsets = lambda m, part: OFFSETS if part == "main" and m in SEARCH else OFFSETS[:1]
    capids = sorted({k[2] for k in B})
    if not a.partial:
        want = {(None, m, i, o) for m in MAIN for i in P for o in offsets(m, "main")}
        cap = {(x, m, i, OFFSETS[0]) for x in RHO for m in CAP for i in capids}
        if set(A) != want or set(B) != cap or len(P) != 240 or len(capids) != 105:
            raise SystemExit(f"coverage {len(A)}/{len(want)} {len(B)}/{len(cap)}")
    keys = sorted({r["cluster"] for r in P.values()})
    pos = {k: n for n, k in enumerate(keys)}
    draw = np.random.default_rng(2026).integers(0, len(keys), size=(20000, len(keys)))

    def boot(v):
        if not v:
            return None
        s, n = np.zeros(len(keys)), np.zeros(len(keys))
        for i, x in v.items():
            s[pos[P[i]["cluster"]]] += x
            n[pos[P[i]["cluster"]]] += 1
        num, den = s[draw].sum(1), n[draw].sum(1)
        q = np.percentile(num[den > 0]/den[den > 0], [2.5, 97.5])
        return dict(point=float(s.sum()/n.sum()), low=float(q[0]), high=float(q[1]), instances=int(n.sum()))

    def value(R, rho, m, i, o, c, r1=False):
        r = R[rho, m, i, o]
        x = r["rows"][RATES.index(c)]
        cost = r.get("r1_cost") if r1 and c == 2.0 and x["feasible"] else x["cost"]
        return x["feasible"], cost

    def compare(R, rho, part, m, ref, c, ids, r1=False):
        """Method minus reference; negative cost means the method is cheaper. A method with one
        deterministic run is paired with every offset of the other."""
        rate, cost = {}, {}
        for i in ids:
            om, on = offsets(m, part), offsets(ref, part)
            z = [(value(R, rho, m, i, o if o in om else om[0], c), value(R, rho, ref, i, o if o in on else on[0], c, r1))
                 for o in (om if len(om) >= len(on) else on)
                 if (rho, m, i, o if o in om else om[0]) in R and (rho, ref, i, o if o in on else on[0]) in R]
            if not z:
                continue
            rate[i] = float(np.mean([100.*(x[0]-y[0]) for x, y in z]))
            d = [100.*(x[1]-y[1])/y[1] for x, y in z if x[0] and y[0]]
            if d:
                cost[i] = float(np.mean(d))
        return dict(rate=boot(rate), cost=boot(cost))

    def feasible(R, rho, part, m, c, ids):
        v = [np.mean([value(R, rho, m, i, o, c)[0] for o in offsets(m, part) if (rho, m, i, o) in R])
             for i in ids if (rho, m, i, offsets(m, part)[0]) in R]
        return 100*float(np.mean(v)) if v else float("nan")

    f = lambda x: "—" if x is None else f"{x['point']:+.2f} [{x['low']:+.2f}, {x['high']:+.2f}]"
    ids = list(P)
    out = dict(rules={}, main={}, capacity={})
    L = ["# 任务 R 判定", "", "差值为候选减对照：可行率差为百分点，成本差为 %，负数表示候选更便宜；方括号为簇 bootstrap 95% 区间。", ""]
    passed = {}
    for m in CAND:
        ba, old = (compare(A, None, "main", m, x, 2.0, ids) for x in (BA, V21))
        t, moma = old["cost"], {x: compare(A, None, "main", m, x, 2.0, ids, r1=True) for x in (F50, F150)}
        g = dict(G1=ba["rate"]["low"] > -2 and old["rate"]["low"] > -2,
                 G2=t["high"] < 1,
                 G3=all(x["rate"]["low"] > -2 and x["cost"]["high"] < 0 for x in moma.values()))
        saving = -ba["cost"]["point"]
        level = "继续" if saving >= 8 and ba["cost"]["high"] < -5 else "偏弱" if saving >= 3 and ba["cost"]["high"] < 0 else "不足"
        passed[m] = all(g.values())
        out["rules"][m] = dict(checks=g, passed=passed[m], saving=saving, level=level)
        L += [f"- **{m}**："+"，".join(f"{k} {'通过' if v else '不通过'}" for k, v in g.items())
              + f"；比 {BA} 平均便宜 {saving:.2f}%，成本优势判为“{level}”"]
    choice = None
    if any(passed.values()):
        choice = next(m for m in CAND if passed[m])
        if all(passed.values()):
            a1, a2 = (out["rules"][m]["saving"] for m in CAND)
            choice = CAND[1] if a2-a1 >= .5 else CAND[0]
    out["rules"]["choice"] = choice
    L += ["", f"按规则选出：**{choice or '无'}**", "", "## 主面板可行率（%）", "", "|方法|0.1|0.5|2.0|", "|---|---:|---:|---:|"]
    for m in MAIN:
        L.append(f"|{m}|"+"|".join(f"{feasible(A, None, 'main', m, c, ids):.2f}" for c in RATES)+"|")
    split = lambda k: {v: [i for i in P if P[i][k] == v] for v in sorted({r[k] for r in P.values()})}
    groups = {**split("sla"), **split("group"), **split("workflow")}
    for m in CAND:
        L += ["", f"## {m} 的主面板对比", "", "|对照|范围|c|可行率差|共同可行成本差|", "|---|---|---:|---|---|"]
        for ref in (V21, F50, F150, *SIMPLE):
            for c in RATES:
                x = compare(A, None, "main", m, ref, c, ids)
                out["main"][f"{m}|{ref}|all|{c}"] = x
                L.append(f"|{ref}|全部|{c}|{f(x['rate'])}|{f(x['cost'])}|")
        for ref in (F50, F150):
            x = compare(A, None, "main", m, ref, 2.0, ids, r1=True)
            out["main"][f"{m}|{ref}+R1|all|2.0"] = x
            L.append(f"|{ref}+R1|全部|2.0|{f(x['rate'])}|{f(x['cost'])}|")
        for g, sub in groups.items():
            for ref in (BA, V21):
                x = compare(A, None, "main", m, ref, 2.0, sub)
                out["main"][f"{m}|{ref}|{g}|2.0"] = x
                L.append(f"|{ref}|{g}|2.0|{f(x['rate'])}|{f(x['cost'])}|")
    L += ["", "## 资源变紧（描述，105 例，c=2.0）", "", "|方法|"+"|".join(f"空闲核数 = {x}×需求" for x in RHO)+"|", "|---|"+"---:|"*len(RHO)]
    for m in CAP:
        L.append(f"|{m}|"+"|".join(f"{feasible(B, x, 'capacity', m, 2.0, capids):.2f}" for x in RHO)+"|")
    L += ["", "|候选|对照|倍数|可行率差|共同可行成本差|", "|---|---|---:|---|---|"]
    for m in CAND:
        for ref in (V21, F50, *SIMPLE):
            for x in RHO:
                z = compare(B, x, "capacity", m, ref, 2.0, capids)
                out["capacity"][f"{m}|{ref}|{x}"] = z
                L.append(f"|{m}|{ref}|{x}|{f(z['rate'])}|{f(z['cost'])}|")
    L += ["", "## 其他", ""]
    ba = [r for k, r in A.items() if k[1] == BA]
    L.append(f"- {BA} 用时（CPU 秒）中位数 {np.median([r['cpu'] for r in ba]):.2f}，最大 {max(r['cpu'] for r in ba):.2f}")
    raw = [100*(r["history"][0]["events"][0][1]/r["rows"][2]["cost"]-1) for r in ba if r["rows"][2]["feasible"]]
    if raw:
        L.append(f"- 裁剪前比裁剪后平均贵 {np.mean(raw):.1f}%")
    for m in CAND:
        w = [r["rows"][2].get("mode") for k, r in A.items() if k[1] == m and r["rows"][2]["feasible"]]
        if w:
            L.append(f"- {m} 最终解来自 BA-HEFT 保底轮的比例 {100*np.mean([x == 'ba_heft' for x in w]):.1f}%")
    for m in (F50, F150):
        w = [r for k, r in A.items() if k[1] == m]
        if w:
            L.append(f"- {m} 评估次数中位数 {np.median([r['evaluations'] for r in w]):.0f}，代数中位数 {np.median([r['generation'] for r in w]):.0f}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"analysis_v22.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)+"\n", encoding="utf8", newline="\n")
    (a.out/"ANALYSIS_ZH.md").write_text("\n".join(L)+"\n", encoding="utf8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
