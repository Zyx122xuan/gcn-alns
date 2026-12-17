"""Audit all prefixes before computing removal-score contrasts."""
import sys
from itertools import product
import numpy as np
import pandas as pd
from scripts.removal_run import (BASE,L,C,R,P2,ROOT,WORK,ARMS,inputs,spec,get_pack,strip,audit,
    content_hash,load_json,file_hash,write_manifest,GROUPS,TAGS,reuse_p2)
from scripts.ccr_stats import W,KEY,SLA,WF,LABEL,NAMES,PARTS,comparison
from scripts.v5_supplement_report import operator
from scripts.v5_prune_tables import fmt,ci,table

L10="合成 medium · CCR 10 · loose"


def verify():
    es=inputs()
    meta=spec(es)
    done=load_json(ROOT/"complete.json")
    retained=load_json(ROOT/"reuse.json")
    assert done["spec"]==meta==retained["spec"] and done["reused"]==file_hash(ROOT/"reuse.json")
    assert retained["table"]==file_hash(ROOT/"reuse.csv")
    assert len(done["files"])==8475
    stamp=content_hash(meta)
    old=pd.read_csv(ROOT/"reuse.csv",float_precision="round_trip")
    assert len(old)==6150
    fresh=[]
    for e in es:
        for r in range(5):
            a=get_pack(WORK/f"ref_{e['iid']}_{r}.json.gz",retained["files"])
            digest=content_hash(a["trace"])
            assert digest==a["a"]["prefix"] and len(a["trace"])==a["a"]["checks"]
            for m in ([C,R] if reuse_p2(e) else [C,R,P2]):
                p=WORK/f"run_{e['iid']}_{r}_{m}.json.gz"
                pack=get_pack(p,done["files"])
                x=pack["row"]
                assert pack["stamp"]==stamp and x["method"]==m
                audit(x,a["a"],e,r,digest,len(a["trace"]))
                fresh.append(strip(x,e))
    assert sum(x["checks"] for x in fresh)==done["checks"]
    d=pd.concat([old,pd.DataFrame(fresh)],ignore_index=True)
    assert len(d)==14625 and not d.duplicated(KEY+["method"]).any()
    assert set(d.method)==set(ARMS)
    block=d.groupby(KEY)
    assert len(block)==2925 and block.size().eq(5).all()
    assert block[["first","prefix","feasible","offset","checks","sha"]].nunique(dropna=False).eq(1).all().all()
    assert d[d["first"].isna()].groupby(KEY).solution.nunique().eq(1).all()
    assert np.allclose(d[PARTS].sum(axis=1),d.cost,rtol=1e-10)
    d["terminal_only"]=d.feasible & d["first"].isna()
    active=d[d.method.isin([L,C,R])]
    assert active.available.eq(active.guided).all() and active.guided_restarts.eq(0).all()
    assert (active.best+active.better<=active.selected).all() and (active.selected<=active.available).all()
    assert (active.final_weight.notna()==(active.available>0)).all()
    d=d.sort_values(KEY+["method"])
    d.to_csv(ROOT/"runs.csv",index=False)
    ref=d[d.method==BASE]
    by_group=ref.groupby(["group","tag"]).agg(pairs=("iid","size"),checks=("checks","sum"),
        feasible=("feasible","sum"),terminal_only=("terminal_only","sum"))
    by_group.to_csv(ROOT/"verified.csv")
    checks=dict(groups=len(block),methods=5,checks_per_arm=int(ref.checks.sum()),new_checks=done["checks"],
        reused=len(old),new=len(fresh),feasible=int(ref.feasible.sum()),terminal_only=int(ref.terminal_only.sum()),
        mismatches=0,runs=file_hash(ROOT/"runs.csv"),manifest=file_hash(ROOT/"complete.json"),wall_s=done["wall_s"],
        analysis=file_hash(__file__))
    write_manifest(checks,ROOT/"audit.json")
    print(checks,flush=True)
    print(by_group.to_string())


def subsets(df):
    for g,t in product(GROUPS,TAGS):
        b=df[(df.group==g)&(df.tag==t)]
        for s,w in product(["all",*SLA],["all",*WF]):
            x=b
            if s!="all":
                x=x[x.sla==s]
            if w!="all":
                x=x[x.workflow==w]
            yield dict(group=g,tag=t,sla=s,workflow=w),x


def summarize(df):
    pairs,ops,methods=[],[],[]
    for ids,part in subsets(df):
        arms={m:part[part.method==m].set_index(KEY).sort_index() for m in ARMS}
        w=W(part.iid.nunique())
        for m,x in arms.items():
            if m in (L,C,R):
                ops.append(dict(**ids,method=m,**operator(x)))
            valid=x[x.feasible].groupby(level="iid")[["cost","extra",*PARTS]].mean()
            methods.append(dict(**ids,method=m,runs=len(x),ok=int(x.feasible.sum()),used=len(valid),
                rate=100*x.feasible.mean(),mean_s=x.seconds.mean(),median_s=x.seconds.median(),**valid.mean().to_dict()))
            for control in (BASE,L):
                if m==control:
                    continue
                a=arms[control]
                z=comparison(a,x,w)
                assert z["losses"]==z["wins"]==0
                pairs.append(dict(**ids,base=control,method=m,**z))
    return pd.DataFrame(pairs),pd.DataFrame(ops),pd.DataFrame(methods)


def val(x):
    return f"{x:.3f}" if pd.notna(x) else "—"


def data_tables(pair,ops,methods):
    lines=["### 末验可行性、单次耗时和成本均值"]
    lines.append(table("SLA|工作流|方法|可行次数|可行率|有效实例|平均成本|额外副本数|平均秒|中位秒",
        [(x.sla,x.workflow,x.method,f"{x.ok}/{x.runs}",f"{x.rate:.2f}%",x.used,
          val(x.cost),val(x.extra),val(x.mean_s),val(x.median_s)) for x in methods.itertuples()]))
    for base in [BASE,L]:
        lines.append("### 相对 "+base+" 的成本差和分项")
        lines.append(table("SLA|工作流|方法|配对 / 实例|差值 % [95% 区间]|首副本|额外副本费|通信费|预留|恢复|副本数差",
            [(x.sla,x.workflow,x.method,f"{x.both} / {x.used}",ci(x,3),
              *[fmt(v) for v in (x.primary_pp,x.backup_pp,x.comm_pp,x.reserve_pp,x.recovery_pp,x.extra_diff)])
              for x in pair[pair.base==base].itertuples()]))
    lines.append("### 该移除算子的实际选择与改进")
    lines.append(table("SLA|工作流|方法|激活运行|可选步|选中|选择率 %|最终权重均值 / 中位数|best|better|改进率 %",
        [(x.sla,x.workflow,x.method,x.activated,x.available,x.selected,val(x.select_pct),
          val(x.weight_mean)+" / "+val(x.weight_median),x.best,x.better,val(x.improvement_pct)) for x in ops.itertuples()]))
    return lines


def rendered(p,o,m):
    note="所有方法含 R1。方法减对照后除以对照成本，负值为方法节省。按共同可行重复在实例内取均值，再按有效实例等权，按实例整组 bootstrap 20,000 次。分项为相对对照总成本的百分点贡献，副本数差以个为单位。— 表示无有效样本。计时包含不可行运行。选择率以可选步为分母，最终权重只统计激活运行。best 和 better 是互斥的快速目标奖励。P2 与 ALNS 无此算子。"
    for mode in ("TABLES","OVERALL","LOOSE10"):
        title={"TABLES":"全部分组表","OVERALL":"六组总体表","LOOSE10":L10}[mode]
        lines=["# "+title,note]
        for g,t in product(GROUPS,TAGS):
            if mode=="LOOSE10" and (g,t)!=("medium60","c10x"):
                continue
            def select(z):
                sub=z[(z.group==g)&(z.tag==t)]
                if mode=="OVERALL":
                    return sub[(sub.sla=="all")&(sub.workflow=="all")]
                if mode=="LOOSE10":
                    return sub[sub.sla=="loose"]
                return sub
            lines.append("## "+LABEL[g]+" · "+NAMES[t])
            lines+=data_tables(select(p),select(o),select(m))
        (ROOT/(mode+"_ZH.md")).write_text("\n\n".join(lines)+"\n",encoding="utf8")


def main():
    info=load_json(ROOT/"audit.json")
    assert info["mismatches"]==0 and info["analysis"]==file_hash(__file__)
    assert info["runs"]==file_hash(ROOT/"runs.csv") and info["manifest"]==file_hash(ROOT/"complete.json")
    d=pd.read_csv(ROOT/"runs.csv",float_precision="round_trip")
    p,o,m=summarize(d)
    assert (len(p),len(o),len(m))==(1152,432,720)
    rendered(p,o,m)
    for k,t in [("pairs",p),("operators",o),("methods",m)]:
        t.to_csv(ROOT/(k+".csv"),index=False)
    print(p.query("sla=='all' and workflow=='all' and base==@L")[["group","tag","method","both","pct","pct_lo","pct_hi","comm_pp","backup_pp"]].round(4).to_string(index=False))


if __name__=="__main__":
    if sys.argv[1]=="audit":
        verify()
    elif sys.argv[1]=="report":
        main()
    else:
        raise SystemExit(2)
