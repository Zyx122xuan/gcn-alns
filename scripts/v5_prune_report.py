"""Hash-verified paired analysis. Reads only the two preregistered development groups."""
from itertools import combinations
import sys

import numpy as np
import pandas as pd

from scripts.v5_prune import (OUT,PHASE_DIR,BASE,ALNS,PHASE,LONG,METHODS,PruneStats,asdict,
    check,spec,legacy,path,inputs,file_hash,content_hash,write_manifest,load_json)
from scripts.v5_run import PRIOR as V4

PARTS=["primary","backup","comm","reserve","recovery"]
KEY=["iid","rep"]


def references(entries,completed):
    old=load_json(V4/"complete.json")["files"]
    small=pd.read_csv(V4/"tables/small_reference.csv").set_index("iid")
    assert len(small)==135 and small.index.is_unique
    records=[]
    for e in entries:
        iid=e["iid"]
        dev=e["group"]=="small"
        if not dev and "long" not in completed:
            continue
        choices=[]
        for r in range(5):
            if dev:
                f=V4/"verified"/"small"/f"{iid}_long_{r}.json"
                assert file_hash(f)==old[f.name]
                z=load_json(f)
                if z["improvements"]:
                    assert z["best_cost"]==z["improvements"][-1][1]
                    choices.append((z["best_cost"],z["seed_alns"],z,"best_"))
            else:
                f=path(e,r,LONG)
                assert f.name in completed["long"]["files"]
                z=load_json(f)
                assert z["method"]==LONG and not z["triggers"]
                if z["feasible"]:
                    choices.append((z["cost"],z["seed_alns"],z,""))
            assert z["iid"]==iid and z["sha"]==e["sha"] and z["steps"]==10000 and z["seed_alns"]==12027+r
        rec=dict(iid=iid,group=e["group"],workflow=e["workflow"],sla=e["sla"],
                 version="v4 history" if dev else "v5 long",feasible_long=len(choices))
        if dev:
            assert bool(choices)==pd.notna(small.loc[iid,"reference"])
        if choices:
            best=min(a[0] for a in choices)
            if dev:
                assert np.isclose(best,small.loc[iid,"reference"],rtol=1e-9)
                choices=[x for x in choices if x[1]==small.loc[iid,"best_seed"]]
            cost,seed,z,p=min(choices,key=lambda x:(x[0],x[1]))
            assert cost==best and cost>0
            parts={"ref_"+k:z[p+k] for k in PARTS}
            assert np.isclose(sum(parts.values()),cost,rtol=1e-10)
            dep=z[p+"deployment"]
            rec.update(ref_cost=cost,ref_seed=seed,ref_solution=content_hash(dep),
                ref_extra=sum(len(v)-1 for v in dep["placement"].values()),**parts)
        records.append(rec)
    return pd.DataFrame(records)


def read(preview):
    entries=inputs()
    frozen=spec(entries)
    assert not (OUT/"STOP.json").exists()
    previous=load_json(PHASE_DIR/"complete_paired.json")["files"]
    completed={stage:check(stage,frozen) for stage in (["R1","R2"] if preview else ["R1","R2","long"])}
    refs=references(entries,completed)
    data=[]
    for e in entries:
        for r in range(5):
            for m,original in zip(BASE,legacy(e,r,previous)):
                original.update(asdict(PruneStats()))
                records=[original]
                for stage in ("R1","R2"):
                    f=path(e,r,m+"+"+stage)
                    assert f.name in completed[stage]["files"]
                    row=load_json(f)
                    assert row["method"]==m+"+"+stage and row["rep"]==r and row["offset"]==original["offset"]
                    assert all(row[k]==v for k,v in e.items())
                    assert row["attempts"]==row["cache_hits"]+row["full"]
                    assert row["attempts"]==row["deleted"]+row["infeasible"]+row["nondecreasing"]
                    assert row["verify_s"]<=row["prune_s"] and bool(row["triggers"])==row["feasible"]
                    if stage=="R1":
                        assert row["original"]==original["solution"]
                        assert row["feasible"]==original["feasible"] and row["cost"]<=original["cost"]
                        assert row["extra"]+row["deleted"]==original["extra"]
                        assert row["primary"]==original["primary"]
                    records.append(row)
                for x in records:
                    assert content_hash(x.pop("deployment"))==x["solution"]
                    assert np.isclose(sum(x[k] for k in PARTS),x["cost"],rtol=1e-10)
                    x.pop("path")
                    data.append(x)
    df=pd.DataFrame(data)
    assert len(df)==5850 and not df.duplicated(KEY+["method"]).any()
    meta=dict(runs=len(df),reused=1950,r1_passed=1950,wall_s={k:v["wall_s"] for k,v in completed.items()},
              probe=False,summary_script=file_hash(__file__),references=len(refs),ref_ok=int(refs.ref_cost.count()))
    return df,refs,meta


def weights(n):
    ids=np.random.default_rng(2026).integers(0,n,(20000,n))
    counts=np.zeros((len(ids),n),dtype=float)
    np.add.at(counts,(np.arange(len(ids))[:,None],ids),1.)
    return counts


def bootstrap(delta,w):
    inst=delta.groupby(level="iid",sort=True).mean()
    good=inst.iloc[:,0].notna()
    assert inst.notna().eq(good,axis=0).all().all()
    x=inst[good].to_numpy(dtype=float)
    keep=w[:,good.to_numpy()]
    denom=keep.sum(axis=1)
    ok=denom>0
    if ok.any():
        sims=np.einsum("ij,jk->ik",keep[ok],x,optimize=False)/denom[ok,None]
        low,high=np.percentile(sims,[2.5,97.5],axis=0)
        mean=x.mean(axis=0)
    else:
        low=high=mean=np.full(len(delta.columns),np.nan)
    rec=dict(used=len(x))
    for k,v,l,h in zip(delta.columns,mean,low,high):
        rec.update({k:v,k+"_lo":l,k+"_hi":h})
    return rec


def comparison(a,b,w):
    assert a.index.equals(b.index)
    ok=a.feasible & b.feasible
    x=a.cost.where(ok)
    diff=(b.cost-a.cost).where(ok)
    changes=dict(pct=100*diff/x,diff=diff,extra_diff=(b.extra-a.extra).where(ok))
    for k in PARTS:
        changes[k+"_diff"]=(b[k]-a[k]).where(ok)
        changes[k+"_pp"]=100*changes[k+"_diff"]/x
    result=bootstrap(pd.DataFrame(changes),w)
    assert np.isclose(sum(result[k+"_pp"] for k in PARTS),result["pct"],equal_nan=True,atol=1e-9)
    return dict(n=len(a),both=int(ok.sum()),wins=int((b.feasible & ~a.feasible).sum()),
        losses=int((a.feasible & ~b.feasible).sum()),cheaper=int((diff<0).sum()),dearer=int((diff>0).sum()),
        **result)


def subsets(df):
    for group in ("small","medium60"):
        g=df[df.group==group]
        for sla in ("all","tight","medium","loose"):
            part=g if sla=="all" else g[g.sla==sla]
            for wf,block in [("all",part),*part.groupby("workflow")]:
                yield dict(group=group,sla=sla,workflow=wf),block


def summarize(df,refs):
    x=df.merge(refs[["iid","ref_cost","ref_extra"]+["ref_"+k for k in PARTS]],how="left",on="iid",validate="many_to_one")
    x["gap_pct"]=100*(x.cost/x.ref_cost-1).where(x.feasible)
    groups,pairs,gaps=[],[],[]
    for ids,block in subsets(x):
        w=weights(block.iid.nunique())
        series={m:block[block.method==m].set_index(KEY).sort_index() for m in METHODS}
        for m,b in series.items():
            valid=b[b.feasible].groupby(level="iid")[["cost","extra",*PARTS]].mean()
            rec=dict(**ids,method=m,n=len(b),feasible=int(b.feasible.sum()),rate=100*b.feasible.mean(),
                     instances=len(valid),**valid.mean().to_dict(),mean_s=b.seconds.mean(),
                     median_s=b.seconds.median(),with_delete=int((b.deleted>0).sum()),
                     p95_prune_s=b.prune_s.quantile(.95),p95_attempts=b.attempts.quantile(.95))
            for k in asdict(PruneStats()):
                rec[k+"_mean"]=b[k].mean()
                rec[k+"_total"]=b[k].sum()
            groups.append(rec)
            ok=b.feasible & b.ref_cost.notna()
            diff=dict(pct=b.gap_pct,diff=(b.cost-b.ref_cost).where(ok),extra_diff=(b.extra-b.ref_extra).where(ok))
            for k in PARTS:
                diff[k+"_pp"]=100*(b[k]-b["ref_"+k]).where(ok)/b.ref_cost
            gaps.append(dict(**ids,method=m,matched=int(ok.sum()),below=int((b.gap_pct<0).sum()),
                             **bootstrap(pd.DataFrame(diff),w)))
        for m,n in combinations(METHODS,2):
            pairs.append(dict(**ids,base=m,new=n,**comparison(series[m],series[n],w)))
    return dict(methods=pd.DataFrame(groups),pairs=pd.DataFrame(pairs),gaps=pd.DataFrame(gaps),runs=x,references=refs)


if __name__=="__main__":
    preview=sys.argv[1:]==["preview"]
    df,refs,audit=read(preview)
    tables=summarize(df,refs)
    print(audit)
    if not preview:
        for name,d in tables.items():
            d.to_csv(OUT/(name+".csv"),index=False)
            print(name,len(d))
        write_manifest(audit,OUT/"audit.json")
    sub=tables["pairs"].query("sla=='all' and workflow=='all'")
    print(sub[["group","base","new","both","wins","losses","pct","pct_lo","pct_hi"]].round(4).to_string(index=False))
