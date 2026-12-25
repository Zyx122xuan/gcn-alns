"""Preregistered analysis of the v2.1 test (results/v21_formal/PREREG_ZH.md, sections 5 and 6).

python -B scripts/analyze_v21_formal.py <rows.jsonl.gz> --out results/v21_formal/analysis
Means are taken within an instance, then over instances. Whole base combinations (one graph,
one machine snapshot, three SLA tiers) are resampled 20,000 times with seed 2026.
"""
import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RATES = (0.1, 0.5, 2.0)
OFFSETS = (200, 201, 202)
M, V12, EXACT, TUNED, RA = "RC-ALNS-v2.1", "RC-ALNS-B", "RA-MOMA-exact", "RA-MOMA-exact-tuned", "Reactive-Only+RA"
ABL = ["v2.1:"+n for n in ("no_verify", "passive_only", "no_improve", "no_feedback", "no_operators", "single")]
KEEP = ("iid", "method", "c", "offset", "paired_offsets", "feasible", "cost", "failed", "active", "return_mode",
        "rounds", "budget", "first_cpu", "worst_kind", "r_max", "r_eff", "c_base", "deadline", "solution",
        "extra", "n", "generation", "cpu")


def load(path, cases):
    t = {}
    with gzip.open(path, "rt", encoding="utf8") as h:
        for r in map(json.loads, h):
            if r["sha"] != cases[r["iid"]]["sha"]:
                raise SystemExit("instance hash "+r["iid"])
            x = {k: r.get(k) for k in KEEP}
            for o in ([x["offset"]] if x["offset"] is not None else x["paired_offsets"]):
                key = x["method"], float(x["c"]), x["iid"], int(o)
                if key in t:
                    raise SystemExit(f"duplicate {key}")
                t[key] = x
    methods = sorted({k[0] for k in t})
    for m in methods:
        for c in RATES:
            for i in cases:
                for o in OFFSETS:
                    if (m, c, i, o) not in t:
                        raise SystemExit(f"missing {m} {c} {i} {o}")
    return t, methods


class Boot:
    """Resampling frame is always every unit of the given instances."""
    def __init__(self, cases, unit):
        self.unit = {i: unit(r) for i, r in cases.items()}
        self.keys = sorted(set(self.unit.values()))
        self.pos = {k: j for j, k in enumerate(self.keys)}
        self.draw = np.random.default_rng(2026).integers(0, len(self.keys), size=(20000, len(self.keys)))

    def __call__(self, values):
        s, n = np.zeros(len(self.keys)), np.zeros(len(self.keys))
        for i, v in values.items():
            s[self.pos[self.unit[i]]] += v
            n[self.pos[self.unit[i]]] += 1
        if not n.sum():
            return None
        num, den = s[self.draw].sum(1), n[self.draw].sum(1)
        q = np.percentile(num[den > 0]/den[den > 0], [2.5, 97.5, 1.25, 98.75])
        return dict(point=float(s.sum()/n.sum()), ci95=q[:2].tolist(), ci97_5=q[2:].tolist(),
                    units=len(self.keys), instances=int(n.sum()), effective=int((den > 0).sum()))


def values(t, a, b, c, cases):
    rate, cost, pairs = {}, {}, 0
    for i in cases:
        z = [(t[a, c, i, o], t[b, c, i, o]) for o in OFFSETS]
        rate[i] = float(np.mean([100.*(bool(x["feasible"])-bool(y["feasible"])) for x, y in z]))
        d = [100.*(x["cost"]-y["cost"])/y["cost"] for x, y in z if x["feasible"] and y["feasible"]]
        if d:
            cost[i] = float(np.mean(d))
            pairs += len(d)
    return rate, cost, pairs


def fmt(e):
    return "不可估计" if e is None else f"{e['point']:+.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", type=Path)
    ap.add_argument("--lock", type=Path, default=Path("results/v21_formal/lock.json"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    lock = json.loads(a.lock.read_bytes())
    cases = {r["iid"]: r for r in lock["cases"]}
    t, methods = load(a.rows, cases)
    moma = TUNED
    base, graph = Boot(cases, lambda r: r["workflow_sha256"]+r["snapshot"]), Boot(cases, lambda r: r["workflow_sha256"])
    if lock["kind"] == "formal" and (len(cases), len(base.keys), len(graph.keys)) != (207, 69, 23):
        raise SystemExit("panel is not 207 instances / 69 combinations / 23 graphs")

    def compare(b, c, sub=None, a_=M):
        use = sub or cases
        rate, cost, pairs = values(t, a_, b, c, use)
        if sub:
            boot = Boot(sub, lambda r: r["workflow_sha256"]+r["snapshot"])
            return dict(rate=boot(rate), cost=boot(cost), pairs=pairs)
        return dict(rate=base(rate), cost=base(cost), pairs=pairs, rate_graph=graph(rate), cost_graph=graph(cost))

    H = {}
    def judge(name, control, conditions):
        parts, ok = [], True
        for c, what, side, bound in conditions:
            z = compare(control, c)
            e = z[what]
            good = e is not None and (e["ci95"][0] > bound if side == "low" else e["ci95"][1] < bound)
            ok &= good
            parts.append(dict(c=c, quantity=what, side=side, bound=bound, passed=bool(good), **z))
        H[name] = dict(control=control, passed=bool(ok), parts=parts)
    judge("H1", RA, [(2.0, "rate", "low", 0.), (2.0, "cost", "high", 0.)])
    judge("H2", moma, [(2.0, "rate", "low", 0.), (0.5, "rate", "low", 0.)])
    judge("H3", "v2.1:no_verify", [(2.0, "rate", "low", 0.)])
    judge("H4", "v2.1:passive_only", [(2.0, "rate", "low", 0.)])
    judge("H5", V12, [(2.0, "rate", "low", 0.)])

    controls = [V12, TUNED, EXACT, RA]+ABL
    paired = {b: {str(c): compare(b, c) for c in RATES} for b in controls}
    identical = {b: sum(t[M, 2.0, i, o]["solution"] == t[b, 2.0, i, o]["solution"] for i in cases for o in OFFSETS) for b in [V12]+ABL}
    if any(v == 3*len(cases) for v in identical.values()):
        print("WARNING: a variant returned exactly the deployments of v2.1 everywhere", identical, file=sys.stderr)
    strata = {}
    for field in ("workflow", "sla", "load", "group"):
        for v in sorted({r[field] for r in cases.values()}):
            sub = {i: r for i, r in cases.items() if r[field] == v}
            strata[f"{field}:{v}"] = {b: compare(b, 2.0, sub) for b in (V12, moma, RA, "v2.1:passive_only")}
    rate = {m: [100*float(np.mean([bool(t[m, c, i, o]["feasible"]) for i in cases for o in OFFSETS])) for c in RATES] for m in methods}
    shape = {}
    for m in methods:
        z = [t[m, 2.0, i, o] for i in cases for o in OFFSETS]
        have = [x for x in z if x["worst_kind"]]
        ok = [x for x in z if x["feasible"]]
        k = Counter(x["worst_kind"] for x in have)
        shape[m] = dict(returned=len(have), worst={w: k[w]/max(1, len(have)) for w in ("node", "task", "link")}, feasible=len(ok))
        if ok:
            shape[m].update(makespan=float(np.median([x["c_base"]/x["deadline"] for x in ok])),
                            recovery=float(np.median([x["r_max"]/x["r_eff"] for x in ok])),
                            active_mean=float(np.mean([x["active"] for x in ok])),
                            uses_active=float(np.mean([x["active"] > 0 for x in ok])))
        first = [x["first_cpu"]/x["n"] for x in z if x["first_cpu"] is not None]
        shape[m]["first_feasible_cpu_per_task"] = float(np.median(first)) if first else None
    solved = lambda m: {i for i in cases if any(t[m, 2.0, i, o]["feasible"] for o in OFFSETS)}
    every = set().union(*(solved(m) for m in methods))
    result = dict(rows_sha256=hashlib.sha256(a.rows.read_bytes()).hexdigest(), lock_sha256=hashlib.sha256(a.lock.read_bytes()).hexdigest(),
                  instances=len(cases), combinations=len(base.keys), graphs=len(graph.keys), moma_control=moma,
                  failed_rows=sum(bool(x["failed"]) for x in t.values()), hypotheses=H, paired=paired, strata=strata,
                  feasible=rate, structure=shape, identical_deployments=identical,
                  unsolved_by_all=sorted(set(cases)-every), only_others_solve=sorted(every-solved(M)))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=1)+"\n", encoding="utf8", newline="\n")
    L = ["# v2.1 正式测试：预注册分析", "", f"{len(cases)} 例，{len(base.keys)} 个基础组合，{len(graph.keys)} 个图。差值均为 v2.1 减对照；"
         "可行率单位为百分点，成本单位为 %，方括号为基础组合簇 bootstrap 95% 区间。", "",
         "|假设|对照|c|可行率差|共同可行成本差|按图聚类的可行率差|判定|", "|---|---|---:|---|---|---|---|"]
    for k, h in H.items():
        for c in dict.fromkeys(p["c"] for p in h["parts"]):
            z = next(p for p in h["parts"] if p["c"] == c)
            L.append(f"|{k}|{h['control']}|{c}|{fmt(z['rate'])}|{fmt(z['cost'])}|{fmt(z['rate_graph'])}|{'通过' if h['passed'] else '未通过'}|")
    L += ["", "## 配对比较（描述）", "", "|对照|c|可行率差|成本差|共同可行对|c=2.0 部署相同|", "|---|---:|---|---|---:|---:|"]
    L += [f"|{b}|{c}|{fmt(z['rate'])}|{fmt(z['cost'])}|{z['pairs']}|{identical.get(b, '')}|" for b, d in paired.items() for c, z in d.items()]
    L += ["", "## 分层，c=2.0（描述）", "", "|层|对照|可行率差|成本差|", "|---|---|---|---|"]
    L += [f"|{s}|{b}|{fmt(z['rate'])}|{fmt(z['cost'])}|" for s, d in strata.items() for b, z in d.items()]
    L += ["", "## 可行率（%）与解的结构（c=2.0）", "", "|方法|0.1|0.5|2.0|C0/D|R/R_eff|用主动备份|最坏：节点/任务/链路|", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for m in methods:
        s = shape[m]
        g = lambda k, f: format(s[k], f) if k in s else ""
        L.append(f"|{m}|"+"|".join(f"{x:.2f}" for x in rate[m])+f"|{g('makespan', '.3f')}|{g('recovery', '.3f')}|{g('uses_active', '.1%')}|"
                 +"/".join(f"{100*s['worst'][k]:.1f}" for k in ("node", "task", "link"))+"|")
    L += ["", f"所有方法都没解出：{len(result['unsolved_by_all'])} 例。v2.1 没解出但有其他方法解出：{len(result['only_others_solve'])} 例。"]
    (a.out/"ANALYSIS_ZH.md").write_text("\n".join(L)+"\n", encoding="utf8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
