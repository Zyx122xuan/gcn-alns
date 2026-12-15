"""Check all records before comparing the same method/instance/rep across versions."""
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.v5_run import (entries,jobs,file_hash,ROOT,PRIOR,SOURCE,load_json,
                            content_hash,write_manifest,CFG,MODEL3,V5)


def audited(stage):
    folder=ROOT/stage
    rows=entries(stage)
    info=load_json(folder/"complete.json")
    spec=info["spec"]
    assert spec==load_json(folder/"manifest.json")["spec"]
    assert spec["inputs"]==content_hash(rows) and spec["source"]==V5
    assert spec["script"]==file_hash("scripts/v5_run.py") and spec["config"]==file_hash(CFG)
    assert spec["helpers"]==file_hash("scripts/v4_cost_run.py") and spec["model"]==file_hash(MODEL3)
    assert len(info["files"])==len(rows)*10
    for _,e,m,r in jobs(stage,rows):
        r=spec["reps"][r]
        f=folder/"runs"/f"{e['iid']}_{m}_{r}.json"
        assert file_hash(f)==info["files"][f.name]
        x=load_json(f)
        assert all(x[k]==v for k,v in e.items()) and (x["method"],x["rep"])==(m,r)
        assert content_hash(x.pop("deployment"))==x["solution"]
        assert x["feasible"]==bool(x["confirmed"])
        if x["feasible"]:
            costs=[c for _,c in x["records"]]
            assert x["cost"]==min(costs)==x["search_min"]==costs[-1]
            assert all(a>b for a,b in zip(costs,costs[1:]))
        else:
            assert x["search_min"] is None and not x["records"]
        x.pop("records")
        x.pop("path")
        yield x,f.name


def accept():
    folder=ROOT/"acceptance"
    old=load_json(PRIOR/"complete.json")
    assert old["spec"]["source"]==SOURCE and old["spec"]["config"]==file_hash(CFG)
    assert old["spec"]["model"]==file_hash(MODEL3)
    rows=[]
    for x,name in audited("acceptance"):
        f=PRIOR/"verified"/x["group"]/name
        assert file_hash(f)==old["files"][name]
        prev=load_json(f)
        assert all(x[k]==prev[k] for k in ("sha","iid","method","rep","group"))
        assert prev["seed_alns"]==2026+x["rep"]
        x.update(old_ok=prev["feasible"],old_cost=prev["cost"],old_history=prev["best_cost"],
                 old_solution=prev["solution"])
        rows.append(x)
    data=pd.DataFrame(rows).sort_values(["group","iid","method","rep"])
    assert len(data)==2700 and not data.duplicated(["iid","rep","method"]).any()
    data.to_csv(folder/"paired.csv",index=False)
    stats=[]
    for (g,m),s in data.groupby(["group","method"]):
        both=s[s.feasible & s.old_ok]
        pct=(both.cost/both.old_cost-1)*100
        assert len(s)==675
        stats.append(dict(group=g,method=m,n=len(s),v4=int(s.old_ok.sum()),v5=int(s.feasible.sum()),
            gain=int((s.feasible & ~s.old_ok).sum()),loss=int((~s.feasible & s.old_ok).sum()),
            pp=(s.feasible.mean()-s.old_ok.mean())*100,pairs=len(both),
            old=both.old_cost.mean(),new=both.cost.mean(),pct=pct.mean(),median=pct.median(),
            cheaper=int((pct < -1e-9).sum()),dearer=int((pct > 1e-9).sum()),
            vs_history=((both.cost/both.old_history-1)*100).mean(),seconds=s.seconds.mean()))
    totals=dict(confirmed=int(data.confirmed.sum()),runs=len(data),feasible=int(data.feasible.sum()),
                infeasible=int((~data.feasible).sum()),wall=load_json(folder/"complete.json")["wall_s"],
                process_h=data.seconds.sum()/3600,source=V5,v4=SOURCE,stats=stats)
    write_manifest(totals,folder/"summary.json")
    print(pd.DataFrame(stats).round(4).to_string(index=False))
    print({k:v for k,v in totals.items() if k!="stats"})


if __name__=="__main__":
    accept()
