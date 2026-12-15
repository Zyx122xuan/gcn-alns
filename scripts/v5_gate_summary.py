"""Instance bootstrap, pairwise effects and common-cohort retention."""
import numpy as np
import pandas as pd

from scripts.v5_gate import (ROOT,FOLDER,PLAN,inputs,tasks,dest,load_json,write_manifest,
    content_hash,file_hash,STAGE,ALNS,GCN,GATE,METHODS,SOURCE,MODEL3,CFG)

KEY=["iid","rep"]
PARTS=["primary","backup","comm","reserve","recovery"]


def read():
    info=load_json(FOLDER/"complete.json")
    spec=info["spec"]
    rows=inputs()
    assert spec==load_json(FOLDER/"manifest.json")["spec"]
    assert spec["source"]==SOURCE and spec["plan"]==file_hash(PLAN) and spec["inputs"]==content_hash(rows)
    assert spec["script"]==file_hash("scripts/v5_gate.py") and spec["model"]==file_hash(MODEL3)
    assert spec["config"]==file_hash(CFG) and len(info["files"])==2925
    old={s:load_json(ROOT/s/"complete.json")["files"] for s in STAGE.values()}
    checks=0
    data=[]
    for e,m,r in tasks(rows):
        p=dest(e,m,r)
        assert file_hash(p)==info["files"][p.name]
        x=load_json(p)
        assert (x["iid"],x["method"],x["rep"])==(e["iid"],m,r) and x["sha"]==e["sha"]
        assert content_hash(x.pop("deployment"))==x["solution"]
        x.pop("path")
        if m!=GATE:
            stage=STAGE[e["group"]]
            f=ROOT/stage/"runs"/f"{e['iid']}_{m}_{x['offset']}.json"
            assert file_hash(f)==old[stage][f.name]
            d=load_json(f)
            assert all(x[k]==d[k] for k in ("solution","feasible","cost","rmax","extra","steps","hits","misses"))
            checks+=1
        assert bool(x["confirmed"])==x["feasible"]
        assert np.isclose(sum(x[k] for k in PARTS),x["cost"],rtol=1e-11)
        data.append(x)
    df=pd.DataFrame(data).sort_values(["group","iid","rep","method"])
    assert checks==1950 and not df.duplicated(KEY+["method"]).any()
    t=df.pivot(index=KEY,columns="method",values="solution")
    gate=df[df.method==GATE].set_index(KEY).loc[t.index]
    no=(gate.off==0)&~gate.greedy_off&(gate.off_restarts==0)
    assert (t[GCN][no]==t[GATE][no]).all()
    totals=dict(replayed=checks,wall_s=info["wall_s"],process_h=df.seconds.sum()/3600,
                never_gated=int(no.sum()),gate_same=int((t[GCN]==t[GATE]).sum()),
                confirmed=int(df.confirmed.sum()),runs=len(df))
    print(totals)
    write_manifest(totals,FOLDER/"audit.json")
    return df


def bootstrap(z,draws=20000):
    # Equal-weight instance means. Draw each instance with all its repeats intact.
    x=z.groupby(level="iid",sort=True).mean()
    indices=np.random.default_rng(2026).integers(0,len(x),(draws,len(x)))
    out={}
    for key in x:
        values=x[key].to_numpy(float)
        sims=values[indices]
        n=np.isfinite(sims).sum(axis=1)
        estimates=np.nansum(sims,axis=1)[n>0]/n[n>0]
        if len(estimates):
            out[key]=np.nanmean(values)
            out[key+"_lo"],out[key+"_hi"]=np.percentile(estimates,[2.5,97.5])
        else:
            out[key]=out[key+"_lo"]=out[key+"_hi"]=np.nan
    return out


def compare(a,b,c=None):
    assert a.index.equals(b.index)
    common=a.feasible & b.feasible
    if c is not None:
        assert c.index.equals(a.index)
        common &= c.feasible
    x=a.cost.where(common)
    y=b.cost.where(common)
    delta=pd.DataFrame(dict(feas_pp=(b.feasible.astype(float)-a.feasible.astype(float))*100,
        cost_a=x,cost_b=y,diff=y-x,pct=100*(y/x-1),extra_a=a.extra.where(common),
        extra_b=b.extra.where(common),extra_delta=(b.extra-a.extra).where(common)))
    for k in PARTS:
        delta[k+"_pp"]=100*(b[k]-a[k])/x
    rec=dict(n=len(a),both=int(common.sum()),used=int(x.groupby(level="iid").count().gt(0).sum()),
        wins=int((b.feasible & ~a.feasible).sum()),losses=int((a.feasible & ~b.feasible).sum()),
        cheaper=int((y<x-1e-9).sum()),dearer=int((y>x+1e-9).sum()),
        run_pct=delta.pct.mean(),median_pct=delta.pct.groupby(level="iid").mean().median(),
        **bootstrap(delta))
    return rec


def summarize(df):
    methods,results,triples=[],[],[]
    for group,g in df.groupby("group"):
        for sla,subset in [("all",g),*list(g.groupby("sla"))]:
            ids=dict(group=group,sla=sla)
            blocks={m:subset[subset.method==m].set_index(KEY).sort_index() for m in METHODS}
            for m,x in blocks.items():
                ok=x[x.feasible]
                methods.append(dict(**ids,method=m,n=len(x),feasible=len(ok),rate=100*x.feasible.mean(),
                    extra=ok.extra.mean(),steps=x.steps.sum(),compressed=x.compressed.sum(),
                    compressed_pct=100*x.compressed.sum()/x.steps.sum(),off=x.off.sum(),
                    low=x.low.sum(),offers=x.offers.sum(),greedy_off=x.greedy_off.sum(),
                    any_off=int((x.off>0).sum()),restarts=x.restarts.sum(),off_restarts=x.off_restarts.sum(),
                    mean_s=x.seconds.mean(),median_s=x.seconds.median()))
            a,v,h=[blocks[m] for m in METHODS]
            for base,new in [(ALNS,GCN),(ALNS,GATE),(GCN,GATE)]:
                rec=compare(blocks[base],blocks[new])
                results.append(dict(**ids,base=base,new=new,**rec))
            dv=compare(a,v,h)
            dh=compare(a,h,v)
            assert dv["both"]==dh["both"]
            retained=100*dh["pct"]/dv["pct"] if dv["pct"]<0 else np.nan
            triples.append(dict(**ids,both=dv["both"],used=dv["used"],v3=dv["pct"],gate=dh["pct"],
                retained_pct=retained,extra_plain=dv["extra_a"],extra_v3=dv["extra_b"],extra_gate=dh["extra_b"],
                v3_lo=dv["pct_lo"],v3_hi=dv["pct_hi"],gate_lo=dh["pct_lo"],gate_hi=dh["pct_hi"]))
    return pd.DataFrame(methods),pd.DataFrame(results),pd.DataFrame(triples)


if __name__=="__main__":
    df=read()
    methods,results,triples=summarize(df)
    for name,d in [("runs",df),("methods",methods),("pairs",results),("common",triples)]:
        d.to_csv(FOLDER/(name+".csv"),index=False)
    print(methods[["group","sla","method","feasible","rate","extra","compressed_pct","any_off","greedy_off","off_restarts","mean_s","median_s"]].round(3).to_string(index=False))
    print(results.query("sla in ('all','tight')")[["group","sla","base","new","both","wins","losses","feas_pp","feas_pp_lo","feas_pp_hi","pct","pct_lo","pct_hi","extra_delta"]].round(3).to_string(index=False))
    print(triples.round(3).to_string(index=False))
