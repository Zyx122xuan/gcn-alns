"""Gated post-run analysis. No selection until both complete manifests verify."""
from itertools import combinations

import numpy as np
import pandas as pd

from scripts.v5_entries import (BASE,METHODS,STAGES,ALNS,OUT,ORIGINAL,PRUNE,PARTS,FIELDS,
    inputs,spec,verify,read_baseline,get_r1,load_json,dest,content_hash,write_manifest,file_hash,equal)
from scripts.v5_prune_report import bootstrap,comparison,weights,subsets,KEY
from scripts.v5_prune_tables import ci,fmt,table,select,LABEL


def read():
    assert not (OUT/"STOP.json").exists()
    entries=inputs()
    frozen=spec(entries)
    stages={stage:verify(stage,frozen) for stage in STAGES}
    files=load_json(ORIGINAL/"complete_paired.json")["files"]
    previous=load_json(PRUNE/"complete_R1.json")["files"]
    checks,rows,ablation=[],[],[]
    for e in entries:
        for r in range(5):
            base,phase,trace=read_baseline(e,r,files)
            digest=content_hash(trace)
            audit=dict(iid=e["iid"],group=e["group"],rep=r,checks=len(trace),sha=digest,
                       feasible=base["feasible"],first=base["first"])
            for stage,arms in STAGES.items():
                for arm in arms:
                    p=dest(e,arm,r)
                    assert p.name in stages[stage]["files"]
                    x=load_json(p)
                    assert x["method"]==arm and x["rep"]==r and all(x[k]==v for k,v in e.items())
                    assert x["prefix"]==digest and x["checks"]==len(trace)
                    assert x["solution"]==content_hash(x["deployment"])
                    assert all(x[k]==base[k] for k in ("first","offset","feasible"))
                    m=BASE if arm==ALNS else arm
                    if stage=="regression":
                        equal(base if arm==ALNS else phase,x,FIELDS)
                        new=get_r1(e,r,arm,previous)
                        assert new["solution"]==x["replay_r1"] and new["original"]==x["solution"]
                        old=x
                        secs=new["seconds"]
                        prune_s=new["prune_s"]
                        attempts=new["attempts"]
                        removed=new["deleted"]
                        no_s=old["seconds"]
                    else:
                        new=x
                        old=x["no_r1"]
                        assert old["solution"]==content_hash(old["deployment"])
                        assert x["offers"]==0
                        secs=x["seconds"]
                        prune_s=x["r1"]["seconds"]
                        attempts=x["r1"]["attempts"]
                        removed=x["r1"]["deleted"]
                        no_s=secs-prune_s
                    assert old["feasible"]==new["feasible"]==base["feasible"]
                    assert new["cost"]<=old["cost"] and old["extra"]-new["extra"]==removed
                    audit[arm+"_prefix"]=x["prefix"]
                    audit[arm+"_feasible"]=new["feasible"]
                    for src,into,duration in [(old,ablation,no_s),(new,rows,secs)]:
                        assert np.isclose(sum(src[k] for k in PARTS),src["cost"],rtol=1e-10)
                        into.append(dict(iid=e["iid"],group=e["group"],rep=r,load=e["load"],sla=e["sla"],
                            workflow=e["workflow"],sha=e["sha"],arm=arm,method=m,offset=x["offset"],
                            first=x["first"],guided=x["guided"],restarts=x["restarts"],seconds=duration,
                            attempts=attempts if into is rows else 0,deleted=removed if into is rows else 0,
                            prune_s=prune_s if into is rows else 0.,
                            **{k:src[k] for k in FIELDS}))
            checks.append(audit)
    a=pd.DataFrame(checks)
    df,off=map(pd.DataFrame,(rows,ablation))
    assert len(a)==975 and int(a.checks.sum())==195384
    for z in (df,off):
        assert len(z)==3900 and not z.duplicated(KEY+["method"]).any()
        assert z.pivot(index=KEY,columns="method",values="feasible").nunique(axis=1).eq(1).all()
    status=dict(pairs=len(a),checks_per_arm=int(a.checks.sum()),off_replays=1950,r1_replays=1950,
            new_runs=1950,feasible=int(a.feasible.sum()),mismatches=0,analysis=file_hash(__file__),
            wall_s={k:v["wall_s"] for k,v in stages.items()})
    return df,off,a,status


def choose(savings,costs):
    cutoff=savings["P3"]-.2
    eligible=[m for m in METHODS[1:] if savings[m]>=cutoff]
    winner=min(eligible,key=lambda m:(costs[m],METHODS.index(m)))
    return dict(medium_savings=savings,threshold=cutoff,eligible=eligible,
                small_mean_cost=costs,selected=winner)


def summarize(df,off):
    refs=pd.read_csv(PRUNE/"references.csv",float_precision="round_trip")
    assert len(refs)==195 and refs.iid.is_unique
    x=df.merge(refs[["iid","ref_cost","ref_extra",*["ref_"+k for k in PARTS]]],how="left",on="iid",validate="many_to_one")
    assert not (x.feasible & x.ref_cost.isna()).any()
    x["gap_pct"]=(100*(x.cost/x.ref_cost-1)).where(x.feasible)
    raw={m:off[off.method==m].set_index(KEY).sort_index() for m in METHODS}
    methods,pairs,gaps,abl=[],[],[],[]
    for ids,part in subsets(x):
        blocks={m:part[part.method==m].set_index(KEY).sort_index() for m in METHODS}
        w=weights(part.iid.nunique())
        for m,b in blocks.items():
            a=raw[m].loc[b.index]
            valid=b[b.feasible].groupby(level="iid")[["cost","extra",*PARTS]].mean()
            methods.append(dict(**ids,method=m,n=len(b),feasible=int(b.feasible.sum()),instances=len(valid),
                rate=100*b.feasible.mean(),**valid.mean().to_dict(),mean_s=b.seconds.mean(),median_s=b.seconds.median(),
                prune_s=b.prune_s.mean(),attempts=b.attempts.mean(),deleted=b.deleted.mean()))
            abl.append(dict(**ids,arm=m,off_mean_s=a.seconds.mean(),on_mean_s=b.seconds.mean(),
                off_cost=a[a.feasible].groupby(level="iid").cost.mean().mean(),
                on_cost=valid.cost.mean(),**comparison(a,b,w)))
            delta=dict(pct=b.gap_pct,extra_diff=(b.extra-b.ref_extra).where(b.feasible))
            for k in PARTS:
                delta[k+"_pp"]=100*(b[k]-b["ref_"+k]).where(b.feasible)/b.ref_cost
            gaps.append(dict(**ids,method=m,matched=int(b.feasible.sum()),**bootstrap(pd.DataFrame(delta),w)))
        for m,n in combinations(METHODS,2):
            pairs.append(dict(**ids,base=m,new=n,**comparison(blocks[m],blocks[n],w)))
    methods,pairs,gaps,abl=map(pd.DataFrame,(methods,pairs,gaps,abl))
    medium=select(pairs,"medium60")
    small=select(methods,"small").set_index("method")
    savings={z.new:-z.pct for z in medium.itertuples() if z.base==BASE}
    costs={m:float(small.loc[m,"cost"]) for m in METHODS[1:]}
    return dict(runs=x,no_r1=off,methods=methods,pairs=pairs,gaps=gaps,ablation=abl),choose(savings,costs)


def tables(t):
    m,p,r,ab=[t[k] for k in ("methods","pairs","gaps","ablation")]
    out=["# 引导入口逐组对照","各列均开启 R1。首列 ALNS+R1 为无引导基线。成本差为后者减前者，再除以前者总成本，负数表示节省。先对同一实例内有效重复平均，再给实例等权。括号为 20,000 次按实例整组 bootstrap 百分位 95% 区间。小样本组仅供描述。"]
    for g,title in LABEL.items():
        out.append("## "+title)
        out.append("### 总体成本、分项和时间")
        out.append(table("方法|可行 / 次|平均成本|首副本|额外副本费|通信|被动预留|恢复|额外副本数|均秒|中位秒|R1 毫秒",
            [(z.method,f"{z.feasible}/{z.n}",*[f"{v:.3f}" for v in (z.cost,z.primary,z.backup,z.comm,z.reserve,z.recovery,z.extra,z.mean_s,z.median_s,1000*z.prune_s)]) for z in select(m,g).itertuples()]))
        out.append("### 总体两两比较及成本贡献")
        out.append(table("前者 → 后者|配对 / 实例|差 (%)|首副本 pp|额外副本 pp|通信 pp|预留 pp|恢复 pp",
            [(z.base+" → "+z.new,f"{z.both} / {z.used}",ci(z,3),*[fmt(v) for v in (z.primary_pp,z.backup_pp,z.comm_pp,z.reserve_pp,z.recovery_pp)]) for z in select(p,g).itertuples()]))
        blocks=[(sla,wf) for sla in ("all","tight","medium","loose") for wf in ("all","Montage","LIGO","CyberShake","Epigenomics","SIPHT")]
        for name,pairs in [("各入口相对 ALNS+R1",[(BASE,a) for a in METHODS[1:]]),
                           ("入口间直接对照",list(combinations(METHODS[1:],2)))]:
            out.append("### "+name+"（%）")
            rows=[]
            for sla,wf in blocks:
                b=select(p,g,sla,wf).set_index(["base","new"])
                assert b.both.nunique()==1 and b.used.nunique()==1
                rows.append((sla,wf,f"{int(b.both.iloc[0])} / {int(b.used.iloc[0])}",*[ci(b.loc[k]) for k in pairs]))
            out.append(table("SLA|工作流|配对 / 实例|"+"|".join(y+" 对 "+x for x,y in pairs),rows))
        out.append("### 各组平均额外副本数 / 距已知最优差距（%）")
        rows=[]
        for sla,wf in blocks:
            z=select(m,g,sla,wf).set_index("method")
            b=select(r,g,sla,wf).set_index("method")
            rows.append((sla,wf,*[f"{z.loc[k,'extra']:.3f} / {fmt(b.loc[k,'pct'],2)}" if b.loc[k,'used'] else "—" for k in METHODS]))
        out.append(table("SLA|工作流|"+"|".join(METHODS),rows))
        out.append("### 无 R1 消融")
        out.append("比较同一入口开启 R1 相对关闭 R1 的成本变化。以无 R1 成本为分母。全部分组及分项见 [ablation.csv](ablation.csv)。")
        out.append(table("入口|无 R1 成本|有 R1 成本|相对差 (%)|成本降低 / 上升",
              [(z.arm.removesuffix("+R1"),f"{z.off_cost:.3f}",f"{z.on_cost:.3f}",ci(z),f"{z.cheaper} / {z.dearer}") for z in select(ab,g).itertuples()]))
    (OUT/"TABLES_ZH.md").write_text("\n\n".join(out)+"\n",encoding="utf8")


if __name__=="__main__":
    df,off,a,status=read()
    print(status,flush=True)
    a.to_csv(OUT/"prefix.csv",index=False)
    write_manifest(status,OUT/"audit.json")
    t,decision=summarize(df,off)
    for name,d in t.items():
        d.to_csv(OUT/(name+".csv"),index=False)
    tables(t)
    print(decision)
    write_manifest(decision,OUT/"selection.json")
