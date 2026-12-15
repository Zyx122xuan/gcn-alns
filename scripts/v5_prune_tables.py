"""Markdown extracts of the preregistered six-method comparisons."""
import pandas as pd
from scripts.v5_prune import OUT, METHODS, ALNS, PHASE

LABEL={"small":"真实 small","medium60":"合成 medium"}
CONTRASTS=[(m,m+"+"+r) for m in (ALNS,PHASE) for r in ("R1","R2")]
CROSS=[(m+"+R1",m+"+R2") for m in (ALNS,PHASE)]+[(ALNS+s,PHASE+s) for s in ("","+R1","+R2")]


def fmt(x,n=3):
    if pd.isna(x):
        return "—"
    if abs(x)<.5*10**(-n):
        return "0"
    return f"{x:+.{n}f}".replace("-","−")


def ci(x,n=2):
    if not x.used:
        return "—"
    return f"{fmt(x.pct,n)} [{fmt(x.pct_lo,n)}, {fmt(x.pct_hi,n)}]"


def table(head,rows):
    return "\n".join(["|"+head+"|","|"+"---|"*(head.count("|")+1),
                      *("|"+"|".join(str(x) for x in row)+"|" for row in rows)])


def select(df,g,sla="all",wf="all"):
    return df[(df.group==g)&(df.sla==sla)&(df.workflow==wf)]


def render():
    m,p,r=[pd.read_csv(OUT/(name+".csv")) for name in ("methods","pairs","gaps")]
    assert (len(m),len(p),len(r))==(288,720,288)
    result=["# 六方法配对结果与分项","Phase 表示两阶段版。R1 为后处理，R2 在更新最优可行解时裁剪。负数表示表中后者成本更低。相对差为每对的差额除以前者总成本，再按实例等权。方括号给出按实例整组重采样 20,000 次的百分位 95% 区间。差距表统一用长预算参考成本为分母。— 表示没有可用配对。"]
    for g,title in LABEL.items():
        result.append("## "+title)
        a=select(m,g)
        gap=select(r,g).set_index("method")
        result.append("### 可行性、成本、额外副本和剩余差距")
        result.append(table("方法|可行运行|可行率|可行实例|平均成本|额外副本|参考配对 / 实例|距参考 (%)|优于参考次数",
            [(x.method,f"{x.feasible}/{x.n}",f"{x.rate:.2f}%",x.instances,f"{x.cost:.3f}",f"{x.extra:.3f}",
              f"{int(y.matched)} / {int(y.used)}",ci(y),int(y.below)) for x in a.itertuples() for y in [gap.loc[x.method]]]))
        result.append("### 开销")
        result.append("除总计列外，以全部运行为分母，未触发的运行也计入。验证耗时含调度和精确计费。R1 运行秒数为原实测加裁剪耗时，R2 为重新求解至独立末验的实测时间。R2 删除次数累计整个搜索。")
        result.append(table("方法|触发 / 次|试删验证 / 次|缓存命中 / 次|完整验证 / 次|删除 / 次|验证毫秒|裁剪毫秒|裁剪 P95 毫秒|运行均秒|运行中位秒",
            [(x.method,*[f"{v:.3f}" for v in (x.triggers_mean,x.attempts_mean,x.cache_hits_mean,x.full_mean,x.deleted_mean,
              1000*x.verify_s_mean,1000*x.prune_s_mean,1000*x.p95_prune_s,x.mean_s,x.median_s)]) for x in a.itertuples()]))
        result.append(table("方法|至少删一次的运行|试删总计|删除成功|不可行拒绝|成本未降拒绝",
           [(x.method,x.with_delete,int(x.attempts_total),int(x.deleted_total),int(x.infeasible_total),int(x.nondecreasing_total))
            for x in a.itertuples() if "+" in x.method]))
        result.append("### 成本分项")
        result.append("各方法按可行实例等权的原始成本均值。首副本和额外副本相加为计算费。")
        result.append(table("方法|首副本计算|额外副本计算|通信|被动预留|恢复",
            [(x.method,*[f"{v:.4f}" for v in (x.primary,x.backup,x.comm,x.reserve,x.recovery)]) for x in a.itertuples()]))
        result.append("下表列出所有两两比较。各项为对总成本差的百分点贡献。")
        result.append(table("前者 → 后者|共同可行|相对差 (%)|首副本|额外副本|通信|预留|恢复|副本数差",
            [(x.base+" → "+x.new,x.both,ci(x),*[fmt(v) for v in (x.primary_pp,x.backup_pp,x.comm_pp,x.reserve_pp,x.recovery_pp,x.extra_diff)])
             for x in select(p,g).itertuples()]))
        result.append("### 按 SLA、工作流及交叉组比较")
        blocks=[(sla,wf) for sla in ("all","tight","medium","loose") for wf in ("all","CyberShake","Epigenomics","LIGO","Montage","SIPHT")]
        for label,comparisons in [("两种裁剪各自相对原方法",CONTRASTS),("R2 对 R1 及两阶段版对相应 ALNS",CROSS)]:
            result.append("**"+label+"**（%）")
            rows=[]
            for sla,wf in blocks:
                b=select(p,g,sla,wf).set_index(["base","new"])
                assert b.both.nunique()==1 and b.used.nunique()==1
                rows.append((sla,wf,f"{int(b.both.iloc[0])} / {int(b.used.iloc[0])}",*[ci(b.loc[k]) for k in comparisons]))
            result.append(table("SLA|工作流|配对 / 实例|"+"|".join(b+" 对 "+a for a,b in comparisons),rows))
        result.append("### 各组距已知最优的剩余差距")
        rows=[]
        for sla,wf in blocks:
            b=select(r,g,sla,wf).set_index("method")
            rows.append((sla,wf,f"{int(b.matched.iloc[0])} / {int(b.used.iloc[0])}",*[fmt(b.loc[meth,"pct"],2) for meth in METHODS]))
        result.append(table("SLA|工作流|配对 / 实例|"+"|".join(METHODS),rows))
        result.append("上表为百分比点估计，分组区间与各分项见 [gaps.csv](gaps.csv)。")
    (OUT/"TABLES_ZH.md").write_text("\n\n".join(result)+"\n",encoding="utf8")


if __name__=="__main__":
    render()
