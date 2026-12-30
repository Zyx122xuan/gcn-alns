"""Offline paired comparisons only. Never invokes a scheduler."""
import csv
import json
import math
import statistics as st
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
PREV = HERE.parents[1] / "v31_dev" / "pilot_f42_01"
M = json.loads((HERE/"manifest.json").read_bytes())
PREV_M = json.loads((PREV/"manifest.json").read_bytes())
TARGET = M["target"]
VERSIONS = ("v3", "v31", "v32")
BASES = ("r1", "cheap", "after", "best3", "lf", "lfsearch")
EPS = 1e-8
SOURCES = {"move":"regular", "joint":"joint", "wide_joint":"joint", "chain":"chain",
           "scarcity":"scarcity", "independent":"starts", "restart":"starts", "warm":"starts",
           "r1":"post", "cheap_after_r1":"post", "group_cheap":"group",
           "group_fast":"group", "group_random":"group"}


def read(path, plan):
    rec = {}
    for n, job in enumerate(plan["jobs"]):
        raw = json.loads((path/"raw"/f"{n:03d}.json").read_bytes())
        expected = set(BASES[:-1]) if job["method"]=="rules" else {job["method"]}
        assert {x["method"] for x in raw} == expected
        for d in raw:
            key = (d["iid"],d["method"],d["seed"])
            assert key not in rec and (key[0],key[2]) == (job["iid"],job["seed"])
            assert plan["methods"][key[1]] == d["name"]
            assert (d["final"]["cost"] is not None) == d["final"]["feasible"]
            if d["method"] in (*VERSIONS, "lfsearch"):
                assert d["limit"] == 2*d["n"]
                assert all(e["cpu"]<=d["limit"] for e in d["log"])
                assert min((e["cost"] for e in d["log"]),default=None)==d["final"]["cost"]
            rec[key]=d
    return rec


def pct(base, new):
    if base is None or new is None:
        return None
    return 0. if abs(base-new)<=EPS else 100*(base-new)/base


def records(d):
    start = d.get("initial",{}).get("cost")
    best = start
    rows = []
    pp = Counter()
    for e in d["log"]:
        if e["round"]==0 or (best is not None and e["cost"]>=best):
            continue
        gain = None if best is None else best-e["cost"]
        actual = gain is None or gain>EPS
        mode = d["meta"]["v32"]["rounds"][e["round"]]["start"]
        rows.append(dict(iid=d["iid"],seed=d["seed"],before=best,saving=gain,
                         material=actual,mode=mode,**e))
        if start is not None:
            pp[SOURCES[e["source"]]] += 100*gain/start
            pp[mode+"_round"] += 100*gain/start
        best=e["cost"]
    assert best==d["final"]["cost"]
    if start is not None:
        assert math.isclose(sum(pp[k] for k in set(SOURCES.values())),pct(start,best),abs_tol=EPS)
        assert math.isclose(pp["warm_round"]+pp["independent_round"],pct(start,best),abs_tol=EPS)
    return rows,pp

def row(i, s, rec, prev, changes):
    info=M["inputs"][i]
    d={k:rec[i,k,s if k not in BASES[:-1] else 970] for k in M["methods"]}
    a=d["v32"]
    assert all(x["sla"]==a["sla"] for x in d.values())
    costs={k:x["final"]["cost"] for k,x in d.items()}
    for k in (*VERSIONS[:-1],"lfsearch"):
        assert prev[i,k,s]["sla"]==a["sla"] and prev[i,k,s]["limit"]==a["limit"]
    assert costs["best3"]==min((costs[k] for k in BASES[:3] if costs[k] is not None),default=None)
    best=min((k for k in ("best3","lf","lfsearch") if costs[k] is not None),
             default=None,key=costs.get)
    out=dict(iid=i,seed=s,family=info["family"],scale=info["size"],n=info["n"],
             load=info["load"],sla=info["sla"],budget_s=a["limit"], **costs,
             best_baseline=best,best_baseline_cost=costs.get(best))
    for k in VERSIONS:
        v=d[k]
        start=v.get("initial",{})
        sk=k+"_start"
        out[sk]=start.get("cost")
        out[k+"_own_pct"]=pct(out[sk],costs[k])
        out[k+"_start_backups"]=start.get("backups")
        out[k+"_backups"]=v["final"]["backups"] if costs[k] is not None else None
        out[k+"_setup_s"]=v["rounds"][0]["end"]
        out[k+"_iterations"]=v["iterations"]
        out[k+"_rounds"]=len(v["rounds"])-1
        assert v["rounds"][0]["closed"] and out[k+"_setup_s"] < .5*v["n"]
        expected=d["r1" if k=="v3" else "best3"]["final"]
        assert out[sk]==expected["cost"] and (out[sk] is None or start["layout"]==expected["layout"])
    out["same_start_31_32"]=None if out["v32_start"] is None else (
        a["initial"]["layout"]==d["v31"]["initial"]["layout"])
    out["lfsearch_backups"]=d["lfsearch"]["final"]["backups"] if costs["lfsearch"] is not None else None
    for k in (*VERSIONS,"lfsearch"):
        short=d[k]["checkpoints"]["0.5"]
        out[k+"_short"]=short["cost"] if short else None
    for k in (*VERSIONS[:-1],"lfsearch"):
        out["prior_"+k]=prev[i,k,s]["final"]["cost"]
    for k in (*VERSIONS[:-1],"best_baseline_cost","lfsearch","v32_short","prior_v31","prior_lfsearch"):
        out["v32_vs_"+k+"_pct"]=pct(out[k],out["v32"])
    out["D"]=a["sla"]["deadline_s"]
    out["W"]=a["sla"]["task_delay_s"]
    out["v32_cmax"]=a["final"]["cmax"]
    out["v32_delay"]=a["final"]["delay"]
    out["v32_source"]=a["meta"].get("v32_source")
    out["v32_winning_round"]=a["meta"]["v32"]["winning_round"]
    history,pp=records(a)
    changes.extend(history)
    out["improvements"]=sum(e["material"] and e["before"] is not None for e in history)
    out["first_improve_s"]=next((e["cpu"] for e in history if e["material"]),None)
    for k in (*sorted(set(SOURCES.values())),"warm_round","independent_round"):
        out[k+"_pp"]=pp[k] if out["v32_start"] is not None else None
    for key in ("scarcity_attempts","chain_attempts","scarcity_moves","chain_moves",
                "group_moves","wide_joint_moves","bound_rejections","protected_repairs","targeted_attempts",
                "delay_hints","deadline_hints"):
        out[key]=sum(rr[key] for rr in a["meta"]["v32"]["rounds"])
    return out


def compare(rows,base,cand="v32"):
    a=[pct(x[base],x[cand]) for x in rows if x[base] is not None and x[cand] is not None]
    return dict(n=len(rows),base_ok=sum(x[base] is not None for x in rows),
                candidate_ok=sum(x[cand] is not None for x in rows),paired=len(a),
                wins=sum(z>0 for z in a),ties=a.count(0.),losses=sum(z<0 for z in a),
                mean=st.mean(a) if a else None,median=st.median(a) if a else None,
                min=min(a,default=None),max=max(a,default=None),
                ge1=sum(z>=1. for z in a),ge5=sum(z>=5. for z in a),ge10=sum(z>=10. for z in a))


def summary(rows):
    metrics={k:compare(rows,k) for k in ("v3","v31",*BASES,"best_baseline_cost","v32_short",
                                        "prior_v3","prior_v31","prior_lfsearch")}
    for k in VERSIONS:
        metrics[k+"_own"]=compare(rows,k+"_start",k)
        metrics[k+"_early"]=compare(rows,k+"_start",k+"_short")
    metrics["early_vs_v31"]=compare(rows,"v31_short","v32_short")
    metrics["v31_vs_lfsearch"]=compare(rows,"lfsearch","v31")
    eligible=[x for x in rows if x["v32_start"] is not None]
    metrics["same_start"]=sum(x["same_start_31_32"] is True for x in rows)
    metrics["first_after_start"]=sum(x["v32_start"] is None and x["v32"] is not None for x in rows)
    metrics["mean_points"]={k:st.mean(x[k] for x in eligible) if eligible else None
                            for k in rows[0] if k.endswith("_pp")}
    metrics["iteration_medians"]={k:st.median(x[k+"_iterations"] for x in rows) for k in VERSIONS}
    metrics["mean_search_gap_pp"]=st.mean(x["v32_own_pct"]-x["v31_own_pct"] for x in eligible) if eligible else None
    metrics["v32_winners"]=Counter(x["v32_source"] for x in eligible)
    return metrics


def write_csv(name, rows):
    with (HERE/name).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    assert M["inputs"]==PREV_M["inputs"] and M["config_hash"]==PREV_M["config_hash"]
    assert M["rates"]==PREV_M["rates"] and M["workers"]==PREV_M["workers"]
    rec,prev=read(HERE,M),read(PREV,PREV_M)
    assert len(rec)==206 and len(prev)==182
    assert set(rec)==set(prev)|{(i,"v32",s) for i,k,s in prev if k=="v31"}
    changes=[]
    main_rows=[row(i,970,rec,prev,changes) for i in M["inputs"]]
    more=[row(TARGET,s,rec,prev,changes) for s in (971,972)]
    tight=[x for x in main_rows if x["sla"]=="tight"]
    assert len(main_rows)==22 and len(tight)==20
    groups={"tight":tight,
            "small":[x for x in tight if x["scale"]=="small"],
            "large":[x for x in tight if x["n"]==100],
            "same_start_all_versions":[x for x in tight if x["v3_start"] is not None and
                  rec[x["iid"],"v3",970]["initial"]["layout"]==rec[x["iid"],"v32",970]["initial"]["layout"]],
            "small_sipht":[x for x in tight if x["family"]=="SIPHT" and x["scale"]=="small"],
            "other_small":[x for x in tight if x["family"]!="SIPHT" and x["scale"]=="small"],
            "exclude_small_sipht":[x for x in tight if x["family"]!="SIPHT" or x["scale"]!="small"],
            "exclude_sipht":[x for x in tight if x["family"]!="SIPHT"],
            "exclude_montage":[x for x in tight if x["family"]!="Montage"],
            "exclude_both":[x for x in tight if x["family"] not in ("Montage","SIPHT")],
            "montage3":[x for x in tight if x["iid"]==TARGET]+more}
    out={k:summary(v) for k,v in groups.items()}
    for k in ("v3","v31","lfsearch"):
        out["tight"]["fresh_vs_archive_"+k]=compare(tight,"prior_"+k,k)
    write_csv("paired.csv",main_rows+more)
    write_csv("v32_records.csv",changes)
    write_csv("runs.csv",[dict(iid=i,method=d["name"],seed=s,n=d["n"],tier=d["sla"]["tier"],
                                  budget=d.get("limit"),cpu=d["cpu_s"],wall=d["wall_s"],
                                  D=d["sla"]["deadline_s"],W=d["sla"]["task_delay_s"],**d["final"],
                                  status=d["meta"].get("ba_rules",{}).get("status"))
                           for (i,k,s),d in rec.items()])
    (HERE/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("matched rows",len(rec),"vs V3.1",out["tight"]["v31"],"vs own start",out["tight"]["v32_own"])


if __name__=="__main__":
    main()
