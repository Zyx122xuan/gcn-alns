"""Re-verify every raw trace, then compare paired development runs."""
import gzip
import json
import sys

import numpy as np
import pandas as pd

from scripts.v5_phase import (ALNS, GCN, PHASE, FOLDER, SOURCE, COLUMNS, MODEL3, CFG, GATE,
    verify, inputs, load_json, file_hash, write_manifest, content_hash)
from scripts.v5_gate_summary import KEY, PARTS, bootstrap, compare

METHODS = (ALNS, GCN, PHASE)


def check_pair(rows,traces):
    a,p = rows
    assert a["method"] == ALNS and p["method"] == PHASE
    assert all(a[k] == p[k] for k in ("iid","rep","offset","first","feasible","sha"))
    first = p["first"]
    assert p["feasible"] == (first is not None)
    if first is None:
        assert p["steps"] == a["steps"] and p["solution"] == a["solution"]
    expected = first+1 if first is not None and first < p["steps"] else None
    assert p["activation"] == expected and not a["guided"]
    assert p["guided"] == (p["steps"]-first if expected else 0)
    left,right = traces
    assert len(left) == 1 + (a["steps"] if first is None else first)
    assert left == right
    for i,row in enumerate(left):
        assert len(row) == len(COLUMNS)
        for name,h in zip(COLUMNS,row):
            absent = (name=="cand" and i==0) or (name=="best_feasible" and i!=first)
            assert h is None if absent else len(h)==64
    return dict(iid=p["iid"],rep=p["rep"],group=p["group"],sla=p["sla"],
                first=first,feasible=p["feasible"],checks=len(left),alns_sha=content_hash(left),
                phase_sha=content_hash(right))


def read(paired_only=False):
    entries = inputs()
    spec = load_json(FOLDER/"manifest.json")["spec"]
    assert spec["inputs"] == content_hash(entries) and spec["source"] == SOURCE
    assert spec["plan"] == file_hash(FOLDER/"PLAN_ZH.md") and spec["script"] == file_hash("scripts/v5_phase.py")
    assert spec["model"] == file_hash(MODEL3) and spec["config"] == file_hash(CFG)
    assert spec["prior"] == file_hash(GATE/"complete.json")
    assert not (FOLDER/"STOP.json").exists()
    rows,checks,wall = [],[],{}
    for stage in (["paired"] if paired_only else ["paired","v3"]):
        out = verify(stage,spec)
        wall[stage] = out["wall_s"]
        for e in entries:
            for r in range(5):
                name = f"{stage}_{e['iid']}_{r}.json.gz"
                assert name in out["files"]
                with gzip.open(FOLDER/"runs"/name,"rt",encoding="utf8") as file:
                    data = json.load(file)
                if stage == "paired":
                    checks.append(check_pair(data["rows"],data["traces"]))
                else:
                    v, = data["rows"]
                    assert v["method"] == GCN and v["guided"] == v["steps"]
                for row in data["rows"]:
                    assert row["rep"] == r and all(row[k]==v for k,v in e.items())
                    assert row["solution"] == content_hash(row.pop("deployment"))
                    assert bool(row["confirmed"]) == row["feasible"] == (row["first"] is not None)
                    assert np.isclose(sum(row[k] for k in PARTS),row["cost"],rtol=1e-11)
                    row.pop("path")
                    rows.append(row)
        if stage=="paired":
            assert out["checks"] == sum(x["checks"] for x in checks)
    pairs = pd.DataFrame(checks)
    df = pd.DataFrame(rows).sort_values(["group","iid","rep","method"])
    assert len(pairs)==975 and not df.duplicated(KEY+["method"]).any()
    assert (pairs.phase_sha == pairs.alns_sha).all()
    counts = dict(pairs=len(pairs),checks=int(pairs.checks.sum()),confirmed=int(pairs.feasible.sum()),
        initialized=int((pairs["first"]==0).sum()),never=int((~pairs.feasible).sum()),
        guided_runs=int((df[df.method==PHASE].guided>0).sum()),runs=len(df),
        replayed=int((df.method!=PHASE).sum()),wall_s=wall,process_h=df.seconds.sum()/3600,
        checkpoint_s=df.audit_s.sum())
    print(counts,flush=True)
    pairs.to_csv(FOLDER/"prefix.csv",index=False)
    write_manifest(counts,FOLDER/("acceptance.json" if paired_only else "audit.json"))
    return df


def contrast(a,b,c=None):
    res = compare(a,b,c)
    ok = a.feasible & b.feasible
    if c is not None:
        ok &= c.feasible
    res.update(bootstrap(pd.DataFrame({k+"_diff":(b[k]-a[k]).where(ok) for k in PARTS})))
    for suffix in ("_pp","_diff"):
        assert np.isclose(sum(res[k+suffix] for k in PARTS),res["pct" if suffix=="_pp" else "diff"],
                          atol=1e-8,equal_nan=True)
    return res


def retention(v3,phase):
    return 100*phase/v3 if v3<0 else np.nan


def summarize(df):
    methods,results,triples = [],[],[]
    for group in ("small","medium60"):
        g = df[df.group == group]
        for sla in ("all","tight","medium","loose"):
            subset = g if sla=="all" else g[g.sla==sla]
            ids = dict(group=group,sla=sla)
            blocks = {m:subset[subset.method==m].set_index(KEY).sort_index() for m in METHODS}
            for m,x in blocks.items():
                first = x["first"].dropna()
                methods.append(dict(**ids,method=m,n=len(x),feasible=len(first),rate=100*x.feasible.mean(),
                    init=int((first==0).sum()),never=len(x)-len(first),first_mean=first.mean(),
                    first_median=first.median(),steps=x.steps.sum(),guided=x.guided.sum(),
                    guided_pct=100*x.guided.sum()/x.steps.sum(),active_runs=int((x.guided>0).sum()),
                    mean_s=x.seconds.mean(),median_s=x.seconds.median(),checkpoint_s=x.audit_s.mean(),
                    net_mean_s=(x.seconds-x.audit_s).mean(),net_median_s=(x.seconds-x.audit_s).median()))
            a,v,p = [blocks[m] for m in METHODS]
            for base,new in [(ALNS,GCN),(ALNS,PHASE),(GCN,PHASE)]:
                results.append(dict(**ids,base=base,new=new,**contrast(blocks[base],blocks[new])))
            dv,dp = compare(a,v,p),compare(a,p,v)
            assert dv["both"] == dp["both"] and dv["used"] == dp["used"]
            triples.append(dict(**ids,both=dv["both"],used=dv["used"],v3=dv["pct"],phase=dp["pct"],
                retained_pct=retention(dv["pct"],dp["pct"]),v3_lo=dv["pct_lo"],v3_hi=dv["pct_hi"],
                phase_lo=dp["pct_lo"],phase_hi=dp["pct_hi"],comm_v3=dv["comm_pp"],comm_phase=dp["comm_pp"]))
    return pd.DataFrame(methods),pd.DataFrame(results),pd.DataFrame(triples)


if __name__=="__main__":
    only = sys.argv[1:] == ["paired"]
    frame = read(only)
    if not only:
        for name,d in zip(("runs","methods","pairs","common"),(frame,*summarize(frame))):
            d.to_csv(FOLDER/(name+".csv"),index=False)
            print(name,len(d))
