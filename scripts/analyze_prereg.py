"""Post-lock corrected confirmatory analysis, following preregistration v3.5 sections 6 and 12.2.

Why it exists: the locked scripts/analyze_formal.py departs from the preregistration.
  * H1, H2(a), H3 pooled the 30 large instances (285 instances, 155 clusters) although
    section 6 restricts every decision to the 255-instance main panel (125 clusters).
  * Costs were averaged over pairs instead of within instance first, then over instances.
  * The registered instance-level sensitivity bootstrap (K=255), the 0.1/0.5 tiers of the
    ablation comparisons and all ablation cost differences were missing.
This script only reads persisted rows. It never reruns a trajectory.

python -B scripts/analyze_prereg.py --main <rows.jsonl> --ablation <rows.jsonl> \
       [--a1-corrected <rows.jsonl>] --out <dir>
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RATES = (0.1, 0.5, 2.0)
OFFSETS = (200, 201, 202)
RC, RA, EXACT = "RC-ALNS-B", "Reactive-Only+RA", "RA-MOMA-exact"
KEEP = ("iid", "method", "c", "offset", "paired_offsets", "feasible", "cost", "failed", "active",
        "return_mode", "rounds", "search_cpu", "budget", "cpu", "first_cpu", "worst_kind", "r_max",
        "r_eff", "c_base", "deadline", "solution", "over_backup_excluded")


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_rows(path):
    with open(path, encoding="utf8") as f:
        return [{k: r.get(k) for k in KEEP} for r in map(json.loads, filter(str.strip, f))]


def load_cases(lock, root):
    """Registered cluster key: graph + resource snapshot for real cases, instance ID for synthetic."""
    out = {}
    for c in json.loads(Path(lock).read_bytes())["cases"]:
        raw = (root / c["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != c["sha"]:
            raise SystemExit("instance hash " + c["iid"])
        if c["group"] in ("medium60", "synthetic_large"):
            key = c["iid"]
        else:
            d = json.loads(raw)
            key = content_hash([d[k] for k in ("tasks", "edges", "data", "nodes")]
                               + [d["meta"]["window"], d["meta"]["machine_ids"]])
        out[c["iid"]] = dict(group=c["group"], sla=c["sla"], cluster=key)
    return out


def table(rows, offsets=OFFSETS):
    """(method, c, iid, offset) -> row. Constructive rows are matched to all three offsets."""
    out = {}
    for r in rows:
        for o in ([r["offset"]] if r["offset"] is not None else (r["paired_offsets"] or offsets)):
            key = r["method"], float(r["c"]), r["iid"], int(o)
            if key in out:
                raise SystemExit(f"duplicate row {key}")
            out[key] = r
    return out


def boot(values, cases, unit):
    """values: iid -> instance mean. Whole-unit bootstrap weighted by occurrence of instances."""
    ids = sorted(cases)                     # every panel instance defines the resampling frame
    keys = sorted({cases[i]["cluster"] if unit == "cluster" else i for i in ids})
    pos = {k: j for j, k in enumerate(keys)}
    s, n = np.zeros(len(keys)), np.zeros(len(keys))
    for i in ids:
        if i in values:
            j = pos[cases[i]["cluster"] if unit == "cluster" else i]
            s[j] += values[i]
            n[j] += 1
    if not n.sum():
        return dict(point=None, note="no common pair")
    draw = np.random.default_rng(2026).integers(0, len(keys), size=(20000, len(keys)))
    num, den = s[draw].sum(1), n[draw].sum(1)
    est = num[den > 0] / den[den > 0]
    q = np.percentile(est, [2.5, 97.5, 1.25, 98.75])
    return dict(point=s.sum()/n.sum(), ci95=q[:2].tolist(), ci97_5=q[2:].tolist(),
                units=len(keys), instances=int(n.sum()), effective=len(est))


def compare(t, left, right, c, cases, offsets=OFFSETS, units=("cluster", "instance")):
    """Feasibility difference in points and common-feasible relative cost difference in %."""
    rate, cost, pairs = {}, {}, 0
    for i in cases:
        d, e = [], []
        for o in offsets:
            x, y = t.get((left, c, i, o)), t.get((right, c, i, o))
            if x is None or y is None:
                raise SystemExit(f"missing pair {left} {right} {c} {i} {o}")
            d.append(100.*(bool(x["feasible"]) - bool(y["feasible"])))
            if x["feasible"] and y["feasible"]:
                e.append(100.*(x["cost"] - y["cost"])/y["cost"])
        rate[i] = float(np.mean(d))
        if e:
            cost[i] = float(np.mean(e))
            pairs += len(e)
    return dict(rate={u: boot(rate, cases, u) for u in units},
                cost={u: boot(cost, cases, u) for u in units}, common_pairs=pairs)


def rate(t, m, c, cases, offsets=OFFSETS):
    return 100.*float(np.mean([bool(t[m, c, i, o]["feasible"]) for i in cases for o in offsets]))


def fmt(e, d=2):
    if e.get("point") is None:
        return "不可估计"
    return f"{e['point']:+.{d}f} [{e['ci95'][0]:+.{d}f}, {e['ci95'][1]:+.{d}f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", type=Path, required=True)
    ap.add_argument("--ablation", type=Path, required=True)
    ap.add_argument("--a1-corrected", type=Path)
    ap.add_argument("--lock", type=Path, default=Path("results/formal_panel/lock.json"))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cases = load_cases(a.lock, a.root)
    panel = {k: v for k, v in cases.items() if not v["group"].endswith("_large")}
    large = {k: v for k, v in cases.items() if v["group"].endswith("_large")}
    formal = json.loads(a.lock.read_bytes())["kind"] == "formal"
    if formal and (len(panel), len({v["cluster"] for v in panel.values()}), len(large)) != (255, 125, 30):
        raise SystemExit("panel is not 255 instances / 125 clusters / 30 large")
    rows = load_rows(a.main) + load_rows(a.ablation)
    if a.a1_corrected:
        fixed = load_rows(a.a1_corrected)
        for r in fixed:
            if r["method"] != "A1":
                raise SystemExit("unexpected method in corrected A1 file")
            r["method"] = "A1c"
        rows += fixed
    t = table(rows)
    methods = sorted({k[0] for k in t})
    on_main = [m for m in methods if all((m, 2.0, i, 200) in t for i in panel)]
    on_large = [m for m in methods if large and all((m, 2.0, i, 200) in t for i in large)]

    H = {}
    def judge(name, control, c, floor, cost=False, extra=None):
        z = compare(t, RC, control, c, panel)
        ok = z["rate"]["cluster"]["ci95"][0] > floor
        if cost:
            q = z["cost"]["cluster"]
            ok = ok and q.get("point") is not None and q["ci95"][1] < 0
        rec = dict(control=control, c=c, floor=floor, **z)
        if extra:
            rec["second"] = dict(c=extra, **compare(t, RC, control, extra, panel))
            ok = ok and rec["second"]["rate"]["cluster"]["ci95"][0] > 0
        rec["passed"] = bool(ok)
        H[name] = rec
    judge("H1", RA, 2.0, 0., cost=True)
    judge("H2(a)", EXACT, 2.0, -3., extra=.5)
    judge("H3 (A1 as executed)", "A1", 2.0, 0.)
    if a.a1_corrected:
        judge("H3 (A1 corrected, protocol deviation)", "A1c", 2.0, 0.)
    judge("H4", "A7", 2.0, 0.)

    variants = [m for m in ["A1", "A1c"] + [f"A{i}" for i in range(2, 9)] if m in on_main]
    # An ablation that never changes a returned deployment is reported, not interpreted.
    identical = {m: dict(same_solution=sum(t[RC, 2.0, i, o]["solution"] == t[m, 2.0, i, o]["solution"]
                                           for i in panel for o in OFFSETS), pairs=len(panel)*3)
                 for m in variants}
    ablation = {m: {str(c): compare(t, RC, m, c, panel) for c in RATES} for m in variants}
    controls = {m: {str(c): compare(t, RC, m, c, panel) for c in RATES} for m in (RA, EXACT)}
    strata = {}
    for field in ("group", "sla"):
        for v in sorted({x[field] for x in panel.values()}):
            sub = {k: x for k, x in panel.items() if x[field] == v}
            strata[v] = {m: compare(t, RC, m, 2.0, sub, units=("cluster",))
                         for m in [RA, EXACT]+[x for x in ("A1c", "A7", "A8") if x in variants]}
    feasible = {m: {str(c): rate(t, m, c, panel) for c in RATES} for m in on_main}
    feasible_large = {m: {str(c): rate(t, m, c, large) for c in RATES} for m in on_large}
    rc2 = [t[RC, 2.0, i, o] for i in panel for o in OFFSETS]
    modes = {s: dict(feasible=len(z), passive=sum(r["return_mode"] == "passive" for r in z),
                     with_active=sum((r["active"] or 0) > 0 for r in z))
             for s in ("tight", "medium", "loose")
             for z in [[t[RC, 2.0, i, o] for i in panel if panel[i]["sla"] == s for o in OFFSETS
                        if t[RC, 2.0, i, o]["feasible"]]]}
    result = dict(inputs={str(p): file_sha(p) for p in (a.main, a.ablation, a.a1_corrected, a.lock) if p},
                  panel=len(panel), clusters=len({v["cluster"] for v in panel.values()}),
                  failed_rows=sum(bool(r["failed"]) for r in rows), hypotheses=H,
                  feasible_main=feasible, feasible_large=feasible_large, controls=controls,
                  ablation=ablation, identical_to_rc=identical, strata=strata, rc_return=modes,
                  rc_rounds_median=float(np.median([r["rounds"] for r in rc2])))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"prereg_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=1)+"\n",
                                              encoding="utf8", newline="\n")
    L = [f"# 按预注册 §6 / §12.2 的判定（主面板 {len(panel)} 例，{result['clusters']} 簇）", "",
         "可行率差单位为百分点，成本差单位为 %，均为 RC-ALNS-B 减对照，方括号为簇 bootstrap 95% 区间。", "",
         "|假设|对照|c|可行率差|共同可行成本差|实例级可行率差|判定|", "|---|---|---:|---|---|---|---|"]
    for k, h in H.items():
        for z, verdict in [(h, "通过" if h["passed"] else "未通过")]+([(h["second"], "同上")] if "second" in h else []):
            L.append(f"|{k}|{h['control']}|{z['c']}|{fmt(z['rate']['cluster'])}|{fmt(z['cost']['cluster'])}"
                     f"|{fmt(z['rate']['instance'])}|{verdict}|")
    L += ["", "## 消融（主面板）", "", "|变体|c|可行率差|成本差|共同可行对|与 RC 部署相同（c=2.0）|", "|---|---:|---|---|---:|---|"]
    for m in variants:
        for c in RATES:
            z = ablation[m][str(c)]
            L.append(f"|{m}|{c}|{fmt(z['rate']['cluster'])}|{fmt(z['cost']['cluster'])}|{z['common_pairs']}"
                     f"|{identical[m]['same_solution']}/{identical[m]['pairs']}|")
    L += ["", "## 分层（c=2.0，描述）", "", "|层|对照|可行率差|成本差|", "|---|---|---|---|"]
    for s, z in strata.items():
        L += [f"|{s}|{m}|{fmt(x['rate']['cluster'])}|{fmt(x['cost']['cluster'])}|" for m, x in z.items()]
    for title, f in (("主面板可行率（%）", feasible), ("large 可行率（%，描述）", feasible_large)):
        if f:
            L += ["", "## "+title, "", "|方法|0.1|0.5|2.0|", "|---|---:|---:|---:|"]
            L += [f"|{m}|"+"|".join(f"{v[str(c)]:.2f}" for c in RATES)+"|" for m, v in f.items()]
    L += ["", "RC 返回解（c=2.0，可行）："+json.dumps(modes, ensure_ascii=False)]
    (a.out/"PREREG_ANALYSIS_ZH.md").write_text("\n".join(L)+"\n", encoding="utf8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
