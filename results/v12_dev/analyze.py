"""Offline acceptance statistics for the v1.2 development panel."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/v12_dev"
RATES = (0.1, 0.5, 2.0)
METHODS = ("v1.1", "v1.2a", "v1.2b", "A7")


def load():
    panel = {r["iid"]: r for r in __import__("csv").DictReader((OUT / "panel.csv").open(encoding="utf-8"))}
    index = {}
    trajectories = []
    for line in (OUT / "panel.jsonl").open(encoding="utf-8"):
        x = json.loads(line)
        j = x["job"]
        trajectories.append(x)
        for row in x["rows"]:
            r = dict(j, **row)
            r["c"] = float(r["c"])
            r["feasible"] = bool(r["feasible"])
            r["cost"] = None if r["cost"] is None else float(r["cost"])
            r["iterations"] = int(r["iterations"])
            index[(j["iid"], j["method"], int(j["rep"]), r["c"])] = r
    if len(trajectories) != 2880 or len(index) != 8640:
        raise RuntimeError((len(trajectories), len(index)))
    return panel, index, trajectories


def bootstrap(ids, cluster_of, idx, method, reference="v1.1", c=2.0):
    clusters = sorted({cluster_of[i] for i in ids})
    by_cluster = {}
    for cl in clusters:
        members = [i for i in ids if cluster_of[i] == cl]
        fd = 0.0
        n = 0
        cn = 0.0
        cc = 0.0
        for i in members:
            for rep in range(3):
                a = idx[i, method, rep, c]
                b = idx[i, reference, rep, c]
                fd += int(a["feasible"]) - int(b["feasible"])
                n += 1
                if a["feasible"] and b["feasible"]:
                    cn += 1
                    cc += 100.0 * (a["cost"] - b["cost"]) / b["cost"]
        by_cluster[cl] = (fd, n, cn, cc)
    point_fd = sum(x[0] for x in by_cluster.values()) / sum(x[1] for x in by_cluster.values()) * 100.0
    common = sum(x[2] for x in by_cluster.values())
    point_cost = sum(x[3] for x in by_cluster.values()) / common if common else None
    rng = np.random.default_rng(2026)
    draws = rng.integers(0, len(clusters), size=(20000, len(clusters)))
    fd = np.array([by_cluster[x][0] for x in clusters], dtype=float)
    nn = np.array([by_cluster[x][1] for x in clusters], dtype=float)
    cn = np.array([by_cluster[x][2] for x in clusters], dtype=float)
    cc = np.array([by_cluster[x][3] for x in clusters], dtype=float)
    f_samples = fd[draws].sum(axis=1) / nn[draws].sum(axis=1) * 100.0
    c_num = cc[draws].sum(axis=1)
    c_den = cn[draws].sum(axis=1)
    c_samples = c_num[c_den > 0] / c_den[c_den > 0]
    return dict(clusters=len(clusters), feasible_diff_pp=point_fd,
                feasible_low=float(np.percentile(f_samples, 2.5)),
                feasible_high=float(np.percentile(f_samples, 97.5)),
                common_runs=int(common), cost_diff_pct=point_cost,
                cost_low=None if len(c_samples) == 0 else float(np.percentile(c_samples, 2.5)),
                cost_high=None if len(c_samples) == 0 else float(np.percentile(c_samples, 97.5)),
                valid_cost_bootstrap=int(len(c_samples)))


def compare(panel, idx, method, reference="v1.1"):
    ids = sorted(panel)
    out = {"method": method, "reference": reference, "rates": {}}
    for c in RATES:
        out["rates"][str(c)] = {
            "cluster": bootstrap(ids, {i: panel[i]["cluster"] for i in ids}, idx, method, reference, c),
            "instance": bootstrap(ids, {i: i for i in ids}, idx, method, reference, c),
        }
    return out


def feasibility_cost_by_group(panel, idx, method, reference, group):
    ids = [i for i, p in panel.items() if group == "all" or p["group"] == group]
    out = {}
    for c in RATES:
        runs = [idx[i, method, r, c] for i in ids for r in range(3)]
        ref = [idx[i, reference, r, c] for i in ids for r in range(3)]
        common = [(a, b) for a, b in zip(runs, ref) if a["feasible"] and b["feasible"]]
        out[str(c)] = dict(n=len(runs), feasible=sum(x["feasible"] for x in runs),
                           rate=sum(x["feasible"] for x in runs) / len(runs),
                           common_runs=len(common),
                           cost_diff=(None if not common else float(np.mean(
                               [100*(a["cost"]-b["cost"])/b["cost"] for a,b in common]))))
    return out


def mode_stats(panel, idx, method):
    out = {}
    for group_name, ids in [("all", sorted(panel)), ("small", sorted(i for i,p in panel.items() if p["group"] == "small")),
                            ("medium60", sorted(i for i,p in panel.items() if p["group"] == "medium60")),
                            ("real_medium", sorted(i for i,p in panel.items() if p["group"] == "real_medium"))]:
        for sla in ("tight", "medium", "loose", "all"):
            selected = [i for i in ids if sla == "all" or panel[i]["sla"] == sla]
            rows = [idx[i, method, r, 2.0] for i in selected for r in range(3)]
            rows = [x for x in rows if x["feasible"]]
            if not rows: continue
            modes = [x["return_mode"] or x["best_mode"] for x in rows]
            active = [x["active_tasks"] for x in rows if x["active_tasks"] is not None]
            out[group_name + ":" + sla] = dict(n=len(rows), passive=sum(m == "passive" for m in modes),
                                               hybrid=sum(m == "hybrid" for m in modes),
                                               passive_ratio=sum(m == "passive" for m in modes) / len(rows),
                                               active_n=len(active), active_min=min(active) if active else None,
                                               active_median=float(np.median(active)) if active else None,
                                               active_max=max(active) if active else None)
    return out


def main():
    panel, idx, trajectories = load()
    comparisons = {m: compare(panel, idx, m) for m in ("v1.2a", "v1.2b", "A7")}
    eligible = {}
    for m in ("v1.2a", "v1.2b"):
        rates = comparisons[m]["rates"]
        c1 = all(rates[str(c)]["cluster"]["feasible_low"] > -2.0 for c in RATES)
        c2 = rates["2.0"]["cluster"]["cost_diff_pct"] is not None and rates["2.0"]["cluster"]["cost_diff_pct"] < 0 and rates["2.0"]["cluster"]["cost_high"] < 0.5
        eligible[m] = dict(C1=c1, C2=c2, eligible=c1 and c2)
    if sum(x["eligible"] for x in eligible.values()) == 1:
        selection = next(m for m,x in eligible.items() if x["eligible"])
    elif sum(x["eligible"] for x in eligible.values()) == 2:
        b = bootstrap(sorted(panel), {i:panel[i]["cluster"] for i in panel}, idx, "v1.2b", "v1.2a", 2.0)
        selection = "v1.2b" if b["feasible_low"] > -2.0 and b["cost_diff_pct"] < 0 else "v1.2a"
        eligible["v1.2b_vs_v1.2a"] = b
    else:
        selection = "v1.1"
    descriptive = {}
    for m in ("v1.2a", "v1.2b"):
        descriptive[m] = dict(vs_A7={str(c): bootstrap(sorted(panel), {i:panel[i]["cluster"] for i in panel}, idx, m, "A7", c) for c in RATES},
                              modes=mode_stats(panel, idx, m),
                              by_size={g: feasibility_cost_by_group(panel, idx, m, "v1.1", g) for g in ("small", "medium60", "real_medium")})
    # v1.1 mode/active distribution is included for the requested comparison.
    descriptive["v1.1"] = dict(modes=mode_stats(panel, idx, "v1.1"))
    cyber = "train_CyberShake_small_low_r5_medium_real"
    cyber_rows = {m: [idx[cyber,m,r,2.0]["cost"] for r in range(3) if idx[cyber,m,r,2.0]["feasible"]] for m in METHODS}
    excluded = {}
    iter_ratio = {}
    for c in RATES:
        b_rows=[idx[i,"v1.2b",r,c] for i in panel for r in range(3)]
        v_rows=[idx[i,"v1.1",r,c] for i in panel for r in range(3)]
        excluded[str(c)] = sum(int(x["over_backup_excluded"]) for x in b_rows)
        iter_ratio[str(c)] = sum(x["iterations"] for x in b_rows) / max(sum(x["iterations"] for x in v_rows),1)
    cpu = sum(x["job_cpu"] for x in trajectories)
    result=dict(n_trajectories=len(trajectories), n_runs=len(idx), comparisons=comparisons,
                eligible=eligible, selection=selection, descriptive=descriptive,
                cyber=cyber_rows,
                v12b_excluded=excluded, v12b_iteration_ratio_vs_v11=iter_ratio,
                cpu_seconds=cpu, cpu_hours=cpu/3600,
                wall_seconds=json.loads((OUT/"panel_execution.json").read_text())["wall"])
    (OUT/"analysis.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"selection":selection,"eligible":eligible,"cpu_hours":cpu/3600,"cyber":cyber_rows},indent=2,ensure_ascii=False))


if __name__ == "__main__": main()
