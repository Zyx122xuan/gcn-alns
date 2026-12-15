"""Bootstrap whole synthetic instances, retaining all paired solver repeats."""
import numpy as np
import pandas as pd
from scripts.v5_run import ROOT,ALNS,GCN,CFG,load_json,write_manifest,file_hash
from scripts.v5_accept import audited
from scripts.v5_static import measure,load_config

PARTS=["primary","backup","comm","reserve","recovery"]
K=["iid","rep"]
OUT=ROOT/"medium60"


def pair(data):
    assert not data.duplicated(K+["method"]).any()
    a,g=[data[data.method==m].set_index(K).sort_index() for m in (ALNS,GCN)]
    assert a.index.equals(g.index)
    s=a[["workflow","load","sla","hour","ccr"]].copy()
    s["a_ok"],s["g_ok"]=a.feasible,g.feasible
    both=s["a_ok"]&s["g_ok"]
    s["both"]=both
    s["a"]=a.cost.where(both)
    s["g"]=g.cost.where(both)
    s["diff"]=s.g-s.a
    s["pct"]=100*s["diff"]/s.a
    for k in PARTS:
        s[k+"_a"]=a[k].where(both)
        s[k+"_g"]=g[k].where(both)
        s[k+"_diff"]=s[k+"_g"]-s[k+"_a"]
        s[k+"_pp"]=100*s[k+"_diff"]/s.a
    assert np.allclose(s.loc[both,[k+"_pp" for k in PARTS]].sum(axis=1),s.loc[both,"pct"],atol=1e-8)
    return s.reset_index()


def block_stats(s,n=20000,seed=2026):
    # Equal-weight instances, conditional on any jointly feasible repetition.
    z=s.groupby("iid",sort=True).mean(numeric_only=True)
    take=np.random.default_rng(seed).integers(0,len(z),size=(n,len(z)))
    def est(col):
        x=col.to_numpy(dtype=float)
        if np.isnan(x).all():
            return [None]*3
        selected=x[take]
        denom=np.isfinite(selected).sum(axis=1)
        boot=np.nansum(selected,axis=1)[denom>0]/denom[denom>0]
        return [np.nanmean(x),*np.percentile(boot,[2.5,97.5])]
    rec=dict(instances=len(z),used=z.pct.count(),n=len(s),a_n=s.a_ok.sum(),g_n=s.g_ok.sum(),
             both=s.both.sum(),wins=(s.pct < -1e-9).sum(),losses=(s.pct > 1e-9).sum(),
             lower_instances=(z.pct < -1e-9).sum(),pct_pairs=s.pct.mean(),p50=z.pct.median(),
             ccr=z.ccr.mean())
    z["feas_pp"]=100*(z.g_ok-z.a_ok)
    for col in ["feas_pp","a","g","diff","pct"]+[k+j for k in PARTS for j in ("_a","_g","_diff","_pp")]:
        rec[col],rec[col+"_lo"],rec[col+"_hi"]=est(z[col])
    return rec


def main():
    info=load_json(OUT/"complete.json")
    assert info["spec"]["driver"]==file_hash("scripts/v5_medium.py")
    assert info["spec"]["reps"]==list(range(100,105))
    sample=load_json(OUT/"inputs.json")
    cfg=load_config(CFG)
    static=[]
    for e in sample["entries"]:
        raw=load_json(e["path"])
        static.append(measure(e["iid"],"synthetic","medium60",e["workflow"],
                         [v["workload"] for v in raw["tasks"].values()],list(raw["data"].values()),cfg))
    dag=pd.DataFrame(static)
    dag.to_csv(OUT/"static.csv",index=False)
    runs=pd.DataFrame([x for x,_ in audited("medium60")]).sort_values(K+["method"])
    runs["ccr"]=runs.iid.map(dag.set_index("name").ccr)
    assert len(runs)==600 and runs.iid.nunique()==60 and runs.ccr.notna().all()
    runs.to_csv(OUT/"runs.csv",index=False)
    s=pair(runs)
    s.to_csv(OUT/"pairs.csv",index=False)
    cols=["workflow","load","sla","hour","iid"]
    z=s.groupby(cols).mean(numeric_only=True)
    z["n_pairs"]=s.groupby(cols).both.sum()
    z.to_csv(OUT/"instances.csv")
    stats=[]
    for dim in ("all","workflow","load","sla"):
        for key,t in ([("all",s)] if dim=="all" else s.groupby(dim)):
            stats.append(dict(dimension=dim,level=key,**block_stats(t)))
    df=pd.DataFrame(stats)
    df.to_csv(OUT/"summary.csv",index=False)
    print(df.iloc[:6][["level","used","n","a_n","g_n","both","wins","losses","lower_instances","pct_pairs",
                          "p50","a","g","diff","diff_lo","diff_hi","pct","pct_lo","pct_hi","ccr"]].round(4).to_string(index=False))
    print({k:round(v,4) for k,v in stats[0].items() if k.startswith("feas") or k.endswith(("_pp","_pp_lo","_pp_hi"))})
    print("wall",info["wall_s"],"process_h",runs.seconds.sum()/3600,"timing",runs.groupby("method").seconds.mean().to_dict())


if __name__=="__main__":
    main()
