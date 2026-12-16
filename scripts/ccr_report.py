"""Full CCR tables and figure drawn from verified development records only."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FuncFormatter
from scripts.ccr_stats import OUT,GROUPS,P3,L,TAGS,NAMES,LABEL,load_json,file_hash
from scripts.v5_prune_tables import table,fmt,ci


def figure(points,pairs):
    families={font.name for font in fm.fontManager.ttflist}
    font=next((f for f in ("Microsoft YaHei","SimHei","Noto Sans CJK SC") if f in families),None)
    assert font
    plt.rcParams.update({"font.family":[font,"DejaVu Sans"],"axes.unicode_minus":False,
                         "pdf.fonttype":42,"font.size":10})
    fig,axs=plt.subplots(3,2,figsize=(14,12),sharex=True)
    fig.patch.set_facecolor("#f6f8fb")
    fig.subplots_adjust(top=.883,bottom=.12,hspace=.38,wspace=.14,left=.082,right=.965)
    fig.text(.042,.944,"通信强度与相对成本",weight="bold",fontsize=22,color="#102945")
    fig.text(.042,.912,"以 ALNS+R1 为基准   /   负值表示节省   /   每个点为一个实例在共同可行重复上的平均差",color="#395775",fontsize=12)
    for i,g in enumerate(GROUPS):
        both=points[points.group==g]
        for j,m in enumerate((P3,L)):
            ax=axs[i,j]
            color=("#006e77","#ab4c1e")[j]
            z=both[both.method==m]
            target=z.tag!="raw"
            ax.set_xscale("log")
            ax.set_yscale("symlog",linthresh=2,linscale=1.2)
            ax.set_xlim(1.8e-5,18)
            ax.set_facecolor("#ffffff")
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dce4eb",lw=.75)
            ax.grid(axis="x",color="#edf1f5",lw=.6)
            ax.axhline(0,lw=1.15,color="#51667d",ls="--")
            for edge in ax.spines.values():
                edge.set_visible(False)
            ax.tick_params(length=0,pad=5,colors="#445a70")
            ax.scatter(z[~target].ccr,z[~target].pct,s=14,c="#637790",alpha=.45,lw=0,rasterized=False)
            ax.scatter(z[target].ccr,z[target].pct,s=12,c=color,alpha=.25,lw=0)
            sub=pairs[(pairs.group==g)&(pairs.method==m)&(pairs.sla=="all")&(pairs.workflow=="all")]
            sub=sub.set_index("tag").reindex(TAGS[1:])
            xs=[.01,.1,.5,1,10]
            ax.plot(xs,sub.pct,color=color,lw=1.8)
            ax.vlines(xs,sub.pct_lo,sub.pct_hi,color="#152a41",lw=1.8,zorder=6)
            for v in (sub.pct_lo,sub.pct_hi):
                ax.scatter(xs,v,marker="_",color="#152a41",s=65,zorder=6)
            ax.scatter(xs,sub.pct,color=color,edgecolors="white",marker="D",lw=1,s=44,zorder=7)
            ax.set_title(LABEL[g]+"    /    "+m+"+R1",loc="left",fontweight="bold",pad=8,color=color)
            ax.set_xticks([.0001,.001,.01,.1,.5,1,10],["0.0001","0.001","0.01","0.1","0.5","1","10"])
            ax.tick_params(axis="x",labelbottom=True)
            ax.minorticks_off()
            ticks=np.array([-1000,-300,-100,-30,-10,-4,-2,0,2,4,10,30,100,300,1000,3000,10000,100000])
            lo=min(-2.3,both.pct.min()*1.3)
            hi=max(2.3,both.pct.max()*1.3)
            ax.set_ylim(lo,hi)
            ax.set_yticks(ticks[(ticks>=lo)&(ticks<=hi)])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}"))
            if j==0:
                ax.set_ylabel("成本差 (%)",color="#395775")
    fig.text(.5,.063,"静态 CCR（对数轴）",ha="center",fontsize=13,color="#102945")
    fig.text(.042,.025,"灰点为原始实例，彩点为放大实例。菱形与误差线为目标档均值和按实例重采样的 95% 区间。纵轴在 ±2% 内线性，外侧对数。连线仅辅助阅读。",fontsize=10,color="#395775")
    for ext in ("png","pdf"):
        fig.savefig(OUT/("CCR."+ext),dpi=190)
    plt.close(fig)


def show(x):
    return "—" if pd.isna(x) else f"{x:.3f}"


def tables(methods,pairs,matched,balanced):
    detail=["# CCR 开发结果分组表",
        "各组都启用 R1。差值为目标减 ALNS 后除以 ALNS 成本。成本差及区间为百分比，五项成本贡献为百分点，额外副本差为个数。所有可行次数三方相同。没有适用图的组省略，无共同可行配对以 — 表示。各组描述性区间均按原实例重采样 20,000 次。"]
    short=["# 各强度下的配对差",detail[1]]
    tight=["# tight 的额外副本与费用",detail[1],
        "末两列对同一实例和种子同时要求原档及目标档均可行，比较目标档相对 ALNS 的副本差与原档相对 ALNS 的副本差。"]
    lookup=methods.set_index(["group","tag","sla","workflow","method"])
    ref=matched.set_index(["group","tag","sla","workflow","method"])
    header="档|SLA|工作流|方法|可行 / 运行|可行率|有效实例|成本差与区间 %|首副本|额外副本|通信|预留|恢复|副本数差|均秒 ALNS / 方法"
    for g in GROUPS:
        head="## "+LABEL[g]
        for lines in (short,detail,tight):
            lines.append(head)
        rows=[]
        for tag in TAGS:
            b=pairs[(pairs.group==g)&(pairs.tag==tag)]
            if b.empty:
                continue
            data=[]
            for x in b.itertuples():
                line=(NAMES[tag],x.sla,x.workflow,x.method,f"{x.both}/{x.n}",f"{x.rate:.2f}%",x.used,
                      ci(x,3),*[fmt(y) for y in (x.primary_pp,x.backup_pp,x.comm_pp,x.reserve_pp,x.recovery_pp,x.extra_diff)],
                      f"{x.base_s:.2f} / {x.mean_s:.2f}")
                data.append(line)
                if x.sla==x.workflow=="all":
                    rows.append(line)
            detail.extend(["### "+NAMES[tag],table(header,data)])
        short.append(table(header,rows))
        extra=[]
        for x in pairs[(pairs.group==g)&(pairs.sla=="tight")].itertuples():
            key=(g,x.tag,"tight",x.workflow)
            a=lookup.loc[(*key,"ALNS+R1")]
            b=lookup.loc[(*key,x.method)]
            d=ref.loc[(*key,x.method)] if x.tag!="raw" else None
            def interval(v,lo,hi):
                return "—" if pd.isna(v) else f"{fmt(v)} [{fmt(lo)}, {fmt(hi)}]"
            extra.append((NAMES[x.tag],x.workflow,x.method,x.both,x.used,show(a.extra),show(b.extra),
                interval(x.extra_diff,x.extra_diff_lo,x.extra_diff_hi),fmt(x.backup_pp),
                "—" if d is None else int(d.both),"—" if d is None else interval(d.extra,d.extra_lo,d.extra_hi)))
        tight.append(table("档|工作流|方法|可行对|实例|ALNS 副本数|方法副本数|副本差及区间|副本费贡献|跨档配对|相对原档的差中差及区间",extra))
        b=balanced[balanced.group==g]
        short.extend(["### 固定实例及重复交集",table("交集|档|方法|配对|实例|成本差及区间 %|通信贡献|副本费贡献",
            [(x.panel,NAMES[x.tag],x.method,x.both,x.used,ci(x,3),fmt(x.comm),fmt(x.backup)) for x in b.itertuples()])])
    for name,lines in [("TABLES",detail),("OVERALL",short),("TIGHT",tight)]:
        (OUT/(name+"_ZH.md")).write_text("\n\n".join(lines)+"\n",encoding="utf8")


def main():
    audit=load_json(OUT/"audit.json")
    for k,v in audit["tables"].items():
        assert file_hash(OUT/(k+".csv"))==v
    def read(name):
        return pd.read_csv(OUT/(name+".csv"))
    tables(read("methods"),read("pairs"),read("matched"),read("balanced"))
    figure(read("points"),read("pairs"))


if __name__=="__main__":
    main()
