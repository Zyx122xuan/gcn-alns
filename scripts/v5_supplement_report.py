"""First audit all pairs, then report on the prespecified development strata."""
from itertools import product
import sys

import numpy as np
import pandas as pd
from scripts.v5_prune_report import bootstrap,comparison,weights,KEY,PARTS
from scripts.v5_prune_tables import ci,fmt,table
from scripts.v5_supplement import (BASE,L,S,P3,OUT,OLD,REAL,ARMS,design,verify,
    target,content_hash,write_manifest,file_hash,gzip,json)

P2="P2"
FACTOR=(BASE,P2,L,S,P3)
GROUPS={"small":"真实 small","medium60":"合成 medium","real_medium":"真实 medium"}
WORKFLOWS=("all","Montage","CyberShake","Epigenomics","LIGO","SIPHT")
OPS=["available","selected","best","better","final_weight","guided_restarts"]
SHARED=["iid","rep","group","load","sla","workflow","method","sha","offset","steps","first","feasible",
        "cost","extra","solution","guided","restarts","seconds","prune_s",*PARTS]


def read(stage):
    assert not (OUT/"STOP.json").exists()
    entries,meta=design(stage)
    complete=verify(stage,meta)
    factor=stage=="factor"
    if factor:
        df=pd.read_csv(OLD/"runs.csv",float_precision="round_trip")
        df=df[df.method.isin((BASE,P2,P3))][SHARED].copy()
        prev=df.set_index(KEY+["method"])
        original=pd.read_csv(OLD/"prefix.csv").set_index(KEY)
    records,checks=[],[]
    for e in entries:
        for r in range(5):
            record=dict(iid=e["iid"],rep=r,group=e["group"],sla=e["sla"],workflow=e["workflow"])
            if factor:
                ref=original.loc[(e["iid"],r)]
                n,sha,ok,first=ref.checks,ref.sha,ref.feasible,ref["first"]
            for job in (ARMS if factor else ["paired"]):
                path=target(stage,e,r,job)
                assert path.name in complete["files"]
                with gzip.open(path,"rt",encoding="utf8") as f:
                    pack=json.load(f)
                if not factor:
                    a,b=pack["rows"]
                    n,sha=len(pack["trace"]),content_hash(pack["trace"])
                    ok,first=a["feasible"],a["first"]
                    assert a["method"]==BASE and b["method"]==P3
                for x in pack["rows"]:
                    assert x["rep"]==r and all(x[k]==v for k,v in e.items())
                    if factor:
                        assert x["method"]==job
                    assert x["solution"]==content_hash(x.pop("deployment"))
                    assert x["checks"]==n and x["prefix"]==sha and x["feasible"]==ok
                    assert x["first"]==first or (x["first"] is None and pd.isna(first))
                    assert np.isclose(sum(x[k] for k in PARTS),x["cost"],rtol=1e-11)
                    assert x["available"]==(x["guided"] if x["method"] in (L,P3) else 0)
                    assert x["best"]+x["better"]<=x["selected"]<=x["available"]
                    assert bool(x["available"])==(x["final_weight"] is not None)
                    if factor and job==P3:
                        old=prev.loc[(e["iid"],r,P3)]
                        for k in ("solution","steps","sha","extra","feasible","cost","guided","restarts",*PARTS):
                            assert x[k]==old[k],(k,x[k],old[k])
                    record[x["method"]+"_prefix"]=x["prefix"]
                    record[x["method"]+"_feasible"]=x["feasible"]
                    records.append(x)
            checks.append(dict(**record,checks=n,sha=sha,feasible=ok,first=first))
    new=pd.DataFrame(records)
    trace=pd.DataFrame(checks)
    if factor:
        # Preserve exactly the previously reported P3 values, including time.
        diag=new[new.method==P3][KEY+["method","seconds",*OPS]].rename(columns={"seconds":"replay_s"})
        prev_rows=df.merge(diag,how="left",on=KEY+["method"],validate="one_to_one")
        new=pd.concat([prev_rows,new[new.method!=P3][SHARED+OPS]],ignore_index=True)
    else:
        new=new[SHARED+OPS+["snapshot","hour","seed","seed_alns"]]
    assert len(new)==(4875 if factor else 1350)
    assert not new.duplicated(KEY+["method"]).any()
    for k in ["sha","feasible","first","offset"]:
        assert new.groupby(KEY)[k].nunique(dropna=False).eq(1).all()
    assert len(trace)==(975 if factor else 675)
    audit=dict(pairs=len(trace),feasible=int(trace.feasible.sum()),checks_per_arm=int(trace.checks.sum()),
        mismatches=0,wall_s=complete["wall_s"],p3_replayed=975 if factor else 0,
        script=file_hash(__file__),formal_runs=len(new))
    print(audit,flush=True)
    return new,trace,audit


def split(df):
    for g,group in df.groupby("group",sort=False):
        for sla,wf in product(("all","tight","medium","loose"),WORKFLOWS):
            part=group
            if sla!="all":
                part=part[part.sla==sla]
            if wf!="all":
                part=part[part.workflow==wf]
            yield dict(group=g,sla=sla,workflow=wf),part


def operator(x):
    valid=x[x.available>0]
    n=x.selected.sum()
    return dict(runs=len(x),activated=len(valid),available=int(x.available.sum()),selected=int(n),
        best=int(x.best.sum()),better=int(x.better.sum()),improvements=int((x.best+x.better).sum()),
        select_pct=100*n/x.available.sum() if x.available.sum() else np.nan,
        improvement_pct=100*(x.best.sum()+x.better.sum())/n if n else np.nan,
        weight_mean=valid.final_weight.mean(),weight_median=valid.final_weight.median(),
        weight_min=valid.final_weight.min(),weight_max=valid.final_weight.max())


def interaction(b,w):
    a=b[P2]
    cost=a.cost.where(a.feasible)
    z={k:100*(b[P3][k]-b[L][k]-b[S][k]+a[k])/cost for k in ["cost",*PARTS]}
    return bootstrap(pd.DataFrame(z),w)


def summarize(df,factor):
    methods,pairs,effects,ops=[],[],[],[]
    for ids,part in split(df):
        w=weights(part.iid.nunique())
        arms=FACTOR if factor else (BASE,P3)
        block={m:part[part.method==m].set_index(KEY).sort_index() for m in arms}
        for m,x in block.items():
            valid=x[x.feasible].groupby(level="iid")[["cost","extra",*PARTS]].mean()
            methods.append(dict(**ids,method=m,n=len(x),feasible=int(x.feasible.sum()),rate=100*x.feasible.mean(),
                   instances=len(valid),**valid.mean().to_dict(),mean_s=x.seconds.mean(),median_s=x.seconds.median(),
                   prune_s=x.prune_s.mean(),guided=int(x.guided.sum()),restarts=int(x.restarts.sum())))
            if m in (L,P3):
                ops.append(dict(**ids,method=m,**operator(x)))
        contrasts=[(BASE,m) for m in arms if m!=BASE]
        if factor:
            contrasts.extend([(P2,L),(P2,S),(P2,P3),(P3,L),(P3,S),(L,S)])
            effects.append(dict(**ids,**interaction(block,w)))
        for a,b in contrasts:
            out=comparison(block[a],block[b],w)
            assert out["losses"]==out["wins"]==0
            pairs.append(dict(**ids,base=a,new=b,more_expensive=bool(out["pct_lo"]>0),**out))
    tables=dict(runs=df,methods=pd.DataFrame(methods),pairs=pd.DataFrame(pairs),operators=pd.DataFrame(ops))
    if factor:
        tables["interaction"]=pd.DataFrame(effects)
    else:
        snap=df.copy()
        assert snap.groupby("snapshot").iid.nunique().eq(3).all() and snap.snapshot.nunique()==45
        snap["rep"]=snap.iid+"_"+snap.rep.astype(str)
        snap["iid"]=snap.snapshot
        # Cluster resampling, retaining the original equal-instance point estimand.
        a,b=[snap[snap.method==m].set_index(KEY).sort_index() for m in (BASE,P3)]
        gap=100*(b.cost-a.cost)/a.cost.where(a.feasible)
        dat=pd.DataFrame({"gap":gap.to_numpy(),"iid":a.index.get_level_values("rep").str.rsplit("_",n=1).str[0],
                          "snap":a.index.get_level_values("iid")})
        agg=dat.groupby(["snap","iid"]).gap.mean().groupby(level=0).agg(["sum","count"])
        w=weights(len(agg))
        sums=(w*agg["sum"].to_numpy()).sum(axis=1)
        n=(w*agg["count"].to_numpy()).sum(axis=1)
        lo,hi=np.percentile(sums[n>0]/n[n>0],[2.5,97.5])
        value=agg["sum"].sum()/agg["count"].sum()
        assert np.isclose(value,pairs[0]["pct"])
        tables["cluster"]=pd.DataFrame([dict(snapshots=len(agg),used=int((agg["count"]>0).sum()),
                                       pct=value,pct_lo=lo,pct_hi=hi)])
    return tables


def markdown(t,factor):
    text=["# "+("低分移除与重启引导分组表" if factor else "真实 medium 分组表"),
          "所有方法均用 R1。百分比为目标减对照，除以该对的对照成本，再按实例内共同可行重复取均值，最后在有效实例间等权。负值为降本。区间按实例整组 bootstrap 20,000 次，种子 2026。空组用 — 表示。分组结果为探索性描述。"]
    for g in (["small","medium60"] if factor else ["real_medium"]):
        text.append("## "+GROUPS[g])
        df=t["methods"].query("group==@g and workflow=='all' and sla=='all'")
        text.append(table("方法|可行 / 运行|成本|首副本|额外副本费|通信|预留|恢复|额外副本数|均秒|中位秒",
             [(z.method,f"{z.feasible}/{z.n}",*[f"{v:.4f}" for v in (z.cost,z.primary,z.backup,z.comm,z.reserve,z.recovery,z.extra,z.mean_s,z.median_s)]) for z in df.itertuples()]))
        p=t["pairs"].query("group==@g")
        comp=p.query("workflow=='all' and sla=='all'")
        text.append("### 总体分项贡献（百分点）")
        text.append(table("目标对对照|成本差及区间 (%)|首副本|额外副本|通信|预留|恢复",
            [(z.new+" 对 "+z.base,ci(z,3),*[fmt(v) for v in (z.primary_pp,z.backup_pp,z.comm_pp,z.reserve_pp,z.recovery_pp)]) for z in comp.itertuples()]))
        if factor:
            for base in (P2,P3):
                text.append("### 相对 "+base+" 的成本差及区间（%）与通信贡献（百分点）")
                lines=[]
                for (sla,wf),b in p[p.base==base].groupby(["sla","workflow"],sort=False):
                    x,y=b[b.new==L].iloc[0],b[b.new==S].iloc[0]
                    lines.append((sla,wf,f"{x.both} / {x.used}",ci(x,3),fmt(x.comm_pp) if x.used else "—",
                                  ci(y,3),fmt(y.comm_pp) if y.used else "—"))
                text.append(table("SLA|工作流|配对 / 实例|P2+L|通信|P2+S|通信",lines))
            text.append("### 两个入口的交互项（以 P2 总成本为分母，百分点）")
            text.append("交互项 = 100 × (P3 − P2+L 的成本 − P2+S 的成本 + P2) / P2。负值表示合用的成本低于两个单项差值相加后的预测。")
            text.append(table("SLA|工作流|实例|总成本交互项及区间|首副本|额外副本|通信|预留|恢复",
                [(z.sla,z.workflow,z.used,f"{fmt(z.cost)} [{fmt(z.cost_lo)}, {fmt(z.cost_hi)}]" if z.used else "—",
                  *[fmt(v) for v in (z.primary,z.backup,z.comm,z.reserve,z.recovery)]) for z in t["interaction"].query("group==@g").itertuples()]))
            text.append("### 分项贡献明细（百分点）")
            text.append(table("SLA|工作流|目标对对照|首副本|额外副本|通信|预留|恢复",
                [(z.sla,z.workflow,z.new+" 对 "+z.base,
                  *[fmt(v) for v in (z.primary_pp,z.backup_pp,z.comm_pp,z.reserve_pp,z.recovery_pp)]) for z in p.itertuples()
                 if z.base in (P2,P3) and z.new in (L,S,P3)]))
        else:
            m=t["methods"].query("method==@BASE").set_index(["sla","workflow"])
            n=t["methods"].query("method==@P3").set_index(["sla","workflow"])
            lines=[]
            for z in p.itertuples():
                a,b=m.loc[z.sla,z.workflow],n.loc[z.sla,z.workflow]
                lines.append((z.sla,z.workflow,f"{z.both}/{z.n}",f"{a.rate:.2f}%",z.used,ci(z,3),
                    *[fmt(v) if z.used else "—" for v in (z.primary_pp,z.backup_pp,z.comm_pp,z.reserve_pp,z.recovery_pp)],
                    f"{a.mean_s:.2f} / {b.mean_s:.2f}","**更贵**" if z.more_expensive else ""))
            text.append(table("SLA|工作流|可行 / 运行|可行率|有效实例|P3 对 ALNS+R1 (%)|首副本|额外副本|通信|预留|恢复|均秒 ALNS / P3|区间下界 > 0",lines))
        text.append("### low_gcn 实际选择与奖励")
        text.append("权重只统计启动该算子的运行。改进表示快速目标的 best 或 better 奖励，二者互斥。选择率以进入轮盘的步数为分母。")
        sub=t["operators"].query("group==@g")
        def val(v):
            return f"{v:.3f}" if pd.notna(v) else "—"
        text.append(table("SLA|工作流|方法|激活运行|可选步|选中|选择率 (%)|best|better|改进率 (%)|最终权重均值 / 中位数",
            [(z.sla,z.workflow,z.method,z.activated,z.available,z.selected,val(z.select_pct),z.best,z.better,
              val(z.improvement_pct),val(z.weight_mean)+" / "+val(z.weight_median)) for z in sub.itertuples()]))
    return "\n\n".join(text)+"\n"


def main(stage):
    df,trace,audit=read(stage)
    folder=OUT/"factor" if stage=="factor" else REAL
    folder.mkdir(exist_ok=True)
    trace.to_csv(folder/"prefix.csv",index=False)
    write_manifest(audit,folder/"audit.json")
    t=summarize(df,stage=="factor")
    for name,d in t.items():
        d.to_csv(folder/(name+".csv"),index=False)
    (folder/"TABLES_ZH.md").write_text(markdown(t,stage=="factor"),encoding="utf8")
    print(t["pairs"].query("workflow=='all' and sla=='all'")[["group","base","new","both","pct","pct_lo","pct_hi","comm_pp"]].round(4).to_string(index=False))


if __name__=="__main__":
    main(sys.argv[1])
