"""Read-only comparisons of the recorded, budget-eligible pilot outcomes. No solving."""
import csv
import json
import math
import statistics as stats
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "manifest.json").read_bytes())
TARGET = PLAN["target"]
METHODS = list(PLAN["methods"])
BASELINES = ["r1", "cheap", "after", "best3", "lf", "lfsearch"]
EPS = 1.e-8


def csvfile(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read():
    records = {}
    for j, job in enumerate(PLAN["jobs"]):
        raw = json.loads((HERE / "raw" / f"{j:03d}.json").read_bytes())
        assert sorted(d["method"] for d in raw) == (sorted(BASELINES[:-1])
            if job["method"]=="rules" else [job["method"]])
        for d in raw:
            key = (d["iid"], d["method"], d["seed"])
            assert (d["iid"], d["seed"]) == (job["iid"],job["seed"])
            assert key not in records and d["name"] == PLAN["methods"][d["method"]]
            assert d["final"]["feasible"] == (d["final"]["cost"] is not None)
            if d["final"]["feasible"]:
                assert d["final"]["cmax"] <= d["sla"]["deadline_s"] + 1.e-9
                assert d["final"]["delay"] <= d["sla"]["task_delay_s"] + 1.e-9
            records[key]=d
    return records


def pct(base, final):
    if base is not None and final is not None:
        return 100*(base-final)/base


def cost(row):
    return row["final"]["cost"]


def attribute(d):
    """Follow strict new records in chronological order, never add warm repeats."""
    start = d.get("initial",{}).get("cost")
    best = start
    by = Counter()
    first = None
    log = []
    for e in d["log"]:
        if e["round"] == 0:
            continue
        if best is not None and e["cost"] >= best:
            continue
        if first is None:
            first = e
        savings = best - e["cost"] if best is not None else None
        if savings is not None:
            by[e["source"]] += savings
        start_mode = d["meta"]["v31"]["rounds"][e["round"]]["start"]
        log.append(dict(iid=d["iid"], seed=d["seed"], before=best, saving=savings, start_mode=start_mode, **e))
        best = e["cost"]
    assert best == cost(d)
    assert by["warm"] < EPS
    if start is not None:
        assert math.isclose(sum(by.values()),start-best,abs_tol=EPS)
    return by,first,log


def paired(iid, seed, rec, changes):
    desc = PLAN["inputs"][iid]
    trials = {k:rec[iid,k,seed if k not in BASELINES[:-1] else 970] for k in METHODS}
    assert all(v["sla"] == trials["v31"]["sla"] for v in trials.values())
    costs = {k:cost(d) for k,d in trials.items()}
    assert costs["best3"] == min((costs[k] for k in ("r1","cheap","after") if costs[k] is not None),default=None)
    old, new = trials["v3"], trials["v31"]
    a = old.get("initial",{}).get("cost")
    b = new.get("initial",{}).get("cost")
    assert a == costs["r1"] and b == costs["best3"], (iid, seed, a, b, costs)
    for solver,method in ((old,"r1"),(new,"best3")):
        if "initial" in solver:
            assert solver["initial"]["layout"] == trials[method]["final"]["layout"]
        assert solver["rounds"][0]["closed"] and solver["rounds"][0]["end"] <= .5 * desc["n"]
    by, first, history = attribute(new)
    changes.extend(history)
    best_rule = min((k for k in ("best3","lf","lfsearch") if costs[k] is not None),
                    key=costs.get, default=None)
    best_base_cost = costs.get(best_rule)
    source = new["meta"].get("v31_source")
    init = [e for e in new["log"] if e["round"]==0]
    controls = dict(iid=iid,seed=seed,family=desc["family"],scale=desc["size"],
                    n=desc["n"],load=desc["load"],sla=desc["sla"],budget_s=new["limit"],
                    deadline=new["sla"]["deadline_s"], W=new["sla"]["task_delay_s"])
    data = dict(**controls,**costs, best_baseline=best_rule, best_baseline_cost=best_base_cost,
                same_initial_layout=(old["initial"]["layout"]==new["initial"]["layout"]
                                     if a is not None and b is not None else None),
                v31_setup_s=new["rounds"][0]["end"],
                v3_start=a,v31_start=b, v31_initial_source=init[-1]["source"] if init else None,
                v3_vs_own_start_pct=pct(a,costs["v3"]), v31_vs_own_start_pct=pct(b,costs["v31"]),
                v31_vs_v3_pct=pct(costs["v3"],costs["v31"]),
                v31_vs_best_baseline_pct=pct(best_base_cost,costs["v31"]),
                v31_vs_lfsearch_pct=pct(costs["lfsearch"],costs["v31"]),
                v3_backups=old["final"]["backups"], v31_backups=new["final"]["backups"],
                v31_initial_backups=new.get("initial",{}).get("backups"),
                v31_D_used=new["final"]["cmax"],v31_W_used=new["final"]["delay"],
                v31_source=source,first_better_or_feasible_s=first["cpu"] if first else None,
                global_improvements_after_seed=sum(e["saving"] is not None and e["saving"]>EPS for e in history),
                winning_round=new["meta"]["v31"]["winning_round"],
                v31_rounds=len(new["rounds"])-1, v31_steps=new["iterations"],
                v3_rounds=len(old["rounds"])-1, v3_steps=old["iterations"],
                v3_search_has_feasible=any(e["round"]>0 for e in old["log"]),
                v31_new_record_after_seed=any(e['saving'] is None or e['saving']>EPS for e in history))
    for k in ("v3","v31","lfsearch"):
        short = trials[k]["checkpoints"]["0.5"]
        data[k+"_short"] = short["cost"] if short else None
    for label, sources in {"moves":("move","joint","wide_joint","group_fast","group_random","group_cheap"),
                           "restarts":("independent","restart"), "postprocess":("r1","cheap_after_r1")}.items():
        data[label+"_pp"] = 100*sum(by[s] for s in sources)/b if b is not None else None
    for label, sources in {"ordinary":("move",),"joint":("joint",),"wide_joint":("wide_joint",),
                           "group":("group_fast","group_random","group_cheap")}.items():
        data[label+"_pp"] = 100*sum(by[s] for s in sources)/b if b is not None else None
    for mode in ("warm","independent"):
        data[mode+"_rounds_pp"] = (100*sum(x["saving"] for x in history if x["start_mode"]==mode)/b
                                  if b is not None else None)
    if b is not None:
        assert math.isclose(sum(data[k+"_pp"] for k in ("moves","restarts","postprocess")),
                            data["v31_vs_own_start_pct"],abs_tol=EPS)
    if a is not None and b is not None:
        assert math.isclose((a-b)+(b-costs["v31"])-(a-costs["v3"]),costs["v3"]-costs["v31"],abs_tol=EPS)
        assert math.isclose(sum(data[k+"_pp"] for k in ("ordinary","joint","wide_joint","group")),
                            data["moves_pp"],abs_tol=EPS)
        assert math.isclose(data["warm_rounds_pp"]+data["independent_rounds_pp"],
                            data["v31_vs_own_start_pct"],abs_tol=EPS)
    # Same denominator (V3 final) to account exactly for the cross-version gap.
    for label in ("initial_gap","net_search_gap"):
        data[label+"_pp"] = None
    if a is not None and b is not None:
        data["initial_gap_pp"]=100*(a-b)/costs["v3"]
        data["net_search_gap_pp"]=100*((b-costs["v31"])-(a-costs["v3"]))/costs["v3"]
        assert math.isclose(data["initial_gap_pp"]+data["net_search_gap_pp"],
                            data["v31_vs_v3_pct"],abs_tol=EPS)
    return data


def contrast(rows, base, cand="v31"):
    both=[x for x in rows if x[base] is not None and x[cand] is not None]
    diff=[x[base]-x[cand] for x in both]
    gains=[pct(x[base],x[cand]) if abs(x[base]-x[cand])>EPS else 0. for x in both]
    return dict(n=len(rows),base_ok=sum(x[base] is not None for x in rows),
                candidate_ok=sum(x[cand] is not None for x in rows),paired=len(both),
                wins=sum(d>EPS for d in diff),ties=sum(abs(d)<=EPS for d in diff),
                losses=sum(d < -EPS for d in diff),
                mean=stats.mean(gains) if gains else None,median=stats.median(gains) if gains else None,
                min=min(gains,default=None),max=max(gains,default=None))


def summary(rows):
    out = {k:contrast(rows,k) for k in ["v3",*BASELINES,"v31_start","best_baseline_cost"]}
    out["v3_own"] = contrast(rows,"v3_start","v3")
    out["short"] = contrast(rows,"v3_short","v31_short")
    out["extra_time"] = contrast(rows,"v31_short")
    out["short_vs_initial"] = contrast(rows,"v31_start","v31_short")
    out["first_after_seed"]=sum(x["v31_start"] is None and x["v31"] is not None for x in rows)
    out["final_source"] = Counter(x["v31_source"] or "no_feasible" for x in rows)
    out["seed_source"] = Counter(x["v31_initial_source"] or "no_feasible" for x in rows)
    out["v3_without_search_record"] = sum(not x["v3_search_has_feasible"] for x in rows)
    out["decomposition"] = {k:stats.mean(col) if (col:=[x[k] for x in rows if x[k] is not None]) else None
                            for k in rows[0] if k.endswith("_pp")}
    return out


def main():
    rec = read()
    changes=[]
    pairs=[paired(i,970,rec,changes) for i in PLAN["inputs"]]
    tight=[x for x in pairs if x["sla"]=="tight"]
    more=[paired(TARGET,s,rec,changes) for s in (971,972)]
    groups={"tight":tight,"small":[x for x in tight if x["scale"]=="small"],
            "large":[x for x in tight if x["scale"]=="medium60"],
            "other19":[x for x in tight if x["iid"]!=TARGET],
            "excluding_small_montage":[x for x in tight if not (x["family"]=="Montage" and x["scale"]=="small")],
            "excluding_montage_family":[x for x in tight if x["family"]!="Montage"],
            "small_non_montage":[x for x in tight if x["scale"]=="small" and x["family"]!="Montage"],
            "same_initial_layout":[x for x in tight if x["same_initial_layout"]],
            "different_initial_layout":[x for x in tight if x["same_initial_layout"]==False],
            "montage3":[x for x in tight if x["iid"]==TARGET]+more}
    stats_by={k:summary(v) for k,v in groups.items()}
    assert len(rec)==182 and len(pairs)==22 and len(tight)==20
    csvfile("paired.csv",pairs+more)
    csvfile("v31_records.csv",changes)
    csvfile("runs.csv",[dict(iid=i,method=d["name"],seed=s,n=d["n"],tier=d["sla"]["tier"],
                             budget=d.get("limit"),cpu=d["cpu_s"],wall=d["wall_s"],
                             D=d["sla"]["deadline_s"],W=d["sla"]["task_delay_s"],**d["final"],
                             status=d["meta"].get("ba_rules",{}).get("status")) for (i,k,s),d in rec.items()])
    (HERE / "summary.json").write_text(json.dumps(stats_by,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    print(len(rec),"verified records")
    print("tight",stats_by["tight"])


if __name__=="__main__":
    main()
