"""Prespecified development-only paired CCR statistics and repeated-measures contrasts."""
from functools import lru_cache
from itertools import product
import numpy as np
import pandas as pd
from scripts.ccr_run import BASE,P3,L,ARMS,OUT,TARGETS,GROUPS,design,load_json,file_hash,write_manifest
from scripts.v5_prune_report import weights,bootstrap,comparison,PARTS

KEY=["iid","rep"]
WF=["Montage","CyberShake","Epigenomics","LIGO","SIPHT"]
SLA=["tight","medium","loose"]
TAGS=list(TARGETS)
NAMES=dict(zip(TAGS,["原始","0.01","0.1","0.5","1","10"]))
LABEL=dict(zip(GROUPS,["真实 small","真实 medium","合成 medium"]))
CUTS=[.0031623,.031623,.31623,.707107,3.1623]
BINS=["<0.00316","0.00316–0.0316","0.0316–0.316","0.316–0.707","0.707–3.16","≥3.16"]
W=lru_cache(maxsize=24)(weights)


def sign_flip(series):
    z=series.dropna().to_numpy()
    n=len(z)
    if not n:
        return np.nan
    assert n<=18
    signs=1.-2.*((np.arange(1<<n)[:,None]>>np.arange(n))&1)
    return np.mean(abs((signs*z).sum(axis=1))>=abs(z.sum()))


def holm(p):
    p=np.array(p,dtype=float)
    order=np.argsort(p)
    adjusted=np.empty_like(p)
    adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted


def robust(delta,meta,exact=False):
    # Include all eligible clusters in sampling; average only observed instance contrasts.
    values=delta.groupby(level="iid").mean()
    b=meta[["hour","family"]].groupby(level="iid").first().join(values.rename("y"))
    h=b.groupby("hour").y.agg(["sum","count","mean"])
    w=W(len(h))
    denom=w@h["count"].values
    v=(w@h["sum"].values)[denom>0]/denom[denom>0]
    f=b.groupby("family").y.agg(["sum","count","mean"])
    leave=(b.y.sum()-f["sum"])/(b.y.count()-f["count"]).replace(0,np.nan)
    n=h["mean"].count()
    return dict(hours=n,families=f["mean"].count(),family_equal=f["mean"].mean(),
                omit_min=leave.min(),omit_max=leave.max(),hour_equal=h["mean"].mean(),
                hour_lo=np.percentile(v,2.5) if len(v) else np.nan,
                hour_hi=np.percentile(v,97.5) if len(v) else np.nan,
                p=sign_flip(h["mean"]) if exact else np.nan,min_p=2.**(1-n) if n else np.nan)


def deltas(a,b):
    assert a.index.equals(b.index) and a.feasible.equals(b.feasible)
    z=(b[["cost","extra",*PARTS]]-a[["cost","extra",*PARTS]]).where(a.feasible,axis=0)
    d=100*z.div(a.cost,axis=0)
    return pd.DataFrame(dict(pct=d.cost,extra=z.extra,backup=d.backup,comm=d.comm))


def subgroup(df):
    for g,group in df.groupby("group",sort=False):
        for tag in TAGS:
            t=group[group.tag==tag]
            if t.empty:
                continue
            for sla,wf in product(["all",*SLA],["all",*WF]):
                b=t
                if sla!="all":
                    b=b[b.sla==sla]
                if wf!="all":
                    b=b[b.workflow==wf]
                if len(b):
                    yield dict(group=g,tag=tag,sla=sla,workflow=wf),b


def blocks(df):
    return {m:df[df.method==m].set_index(KEY).sort_index() for m in ARMS}


def analyse(df):
    pairs,methods,matched,points=[],[],[],[]
    orig=blocks(df[df.tag=="raw"])
    ref={m:deltas(orig[BASE],orig[m]) for m in (P3,L)}
    for ids,part in subgroup(df):
        block=blocks(part)
        a=block[BASE]
        w=W(part.iid.nunique())
        ix=pd.MultiIndex.from_arrays([a.parent,a.index.get_level_values("rep")],names=KEY)
        common=a.feasible & orig[BASE].feasible.loc[ix].to_numpy()
        for m,b in block.items():
            valid=b[b.feasible].groupby(level="iid")[["cost","extra","first",*PARTS]].mean()
            methods.append(dict(**ids,method=m,n=len(b),ok=int(b.feasible.sum()),used=len(valid),
                rate=b.feasible.mean()*100,mean_s=b.seconds.mean(),median_s=b.seconds.median(),
                **valid.mean().to_dict()))
            if m==BASE:
                continue
            d=deltas(a,b)
            stats=comparison(a,b,w)
            assert stats["wins"]==stats["losses"]==0
            row=dict(**ids,method=m,**stats,rate=100*a.feasible.mean(),
                     median_pct=d.pct.groupby(level="iid").mean().median(),
                     mean_s=b.seconds.mean(),base_s=a.seconds.mean())
            if ids["workflow"]=="all" and ids["sla"]=="all":
                row.update(robust(d.pct,a))
                z=d.groupby(level="iid").mean().join(a.groupby(level="iid").first()[["parent","workflow","sla","hour","ccr"]])
                z["both"]=a.feasible.groupby(level="iid").sum()
                points.append(z.reset_index().assign(group=ids["group"],tag=ids["tag"],method=m))
            pairs.append(row)
            if ids["tag"]=="raw":
                continue
            baseline=ref[m].loc[ix].set_axis(a.index)
            dd=(d-baseline).where(common,axis=0)
            vals=bootstrap(dd,w)
            rec=dict(**ids,method=m,**vals,both=int(common.sum()),n=len(a),
                     change_pp=100*(a.feasible.mean()-orig[BASE].feasible.loc[ix].mean()))
            if ids["workflow"]=="all" and ids["sla"]=="all":
                rec.update(robust(dd.pct,a,exact=ids["tag"]=="c1"))
            matched.append(rec)
    p=pd.DataFrame(pairs)
    q=pd.DataFrame(matched)
    sel=(q.sla=="all")&(q.workflow=="all")&(q.tag=="c1")
    assert sel.sum()==6
    q.loc[sel,"p_holm"]=holm(q.loc[sel,"p"])
    return pd.DataFrame(methods),p,q,pd.concat(points,ignore_index=True)


def binned(points):
    rows=[]
    for (g,m,k),z in points.groupby(["group","method",np.digitize(points.ccr,CUTS)]):
        # Average available repetitions within condition, then conditions within parent.
        t=z.set_index("parent").rename_axis("iid")
        rows.append(dict(group=g,method=m,bin=BINS[k],n=t.index.nunique(),conditions=len(t),
            both=int(t.both.sum()),**bootstrap(t[["pct","comm","backup","extra"]],W(t.index.nunique()))))
    return pd.DataFrame(rows)


def balanced(df):
    out=[]
    for g,group in df.groupby("group"):
        for panel in (["raw","c50","c1","c10x"],["raw","c1","c10x"],TAGS):
            sel=group[group.tag.isin(panel)]
            complete=sel[sel.method==BASE].groupby(["parent","rep"]).feasible.agg(["size","sum"])
            eligible=complete[complete["size"]==len(panel)]
            if not len(eligible):
                continue
            valid=eligible[eligible["sum"]==len(panel)].index
            for tag in panel:
                b=blocks(sel[sel.tag==tag])
                a=b[BASE]
                ix=pd.MultiIndex.from_arrays([a.parent,a.index.get_level_values("rep")])
                for m in (P3,L):
                    d=deltas(a,b[m]).set_axis(ix).reindex(eligible.index)
                    d.index.names=KEY
                    d.loc[~d.index.isin(valid),:]=np.nan
                    out.append(dict(group=g,panel="/".join(panel),tag=tag,method=m,both=len(valid),
                               **bootstrap(d,W(eligible.index.get_level_values(0).nunique()))))
    return pd.DataFrame(out)


def main():
    entries,meta=design()
    for stage in ("baseline","guided"):
        done=load_json(OUT/f"complete_{stage}.json")
        assert done["spec"]==meta
        for name,h in done["files"].items():
            assert file_hash(OUT/"runs"/name)==h
    df=pd.read_csv(OUT/"guided.csv",float_precision="round_trip")
    assert len(df)==25065 and len(entries)==1671 and set(df.method)==set(ARMS)
    assert not df.duplicated(KEY+["method"]).any()
    assert df.groupby(KEY)[["feasible","prefix","first","checks","sha","offset"]].nunique(dropna=False).eq(1).all().all()
    assert df.groupby(KEY).size().eq(3).all()
    methods,pairs,matched,points=analyse(df)
    tables=dict(methods=methods,pairs=pairs,matched=matched,points=points,bins=binned(points),
                balanced=balanced(df),tight=pairs.query("sla=='tight'"))
    for k,x in tables.items():
        x.to_csv(OUT/(k+".csv"),index=False)
    write_manifest(dict(analysis=file_hash(__file__),data=file_hash(OUT/"guided.csv"),source=meta["source"],
                  tables={k:file_hash(OUT/(k+".csv")) for k in tables},pairs=len(df)//3,
                  prefix=int(df[df.method==BASE].checks.sum()),mismatch=0),OUT/"audit.json")
    print(pairs.query("sla=='all' and workflow=='all'")[["group","tag","method","both","used","pct","pct_lo","pct_hi","comm_pp","backup_pp"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
