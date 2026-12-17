"""Descriptive annotation of adjacent target levels. No gating or new solver runs."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from scripts.ccr_stats import (BASE,L,P3,OUT,WF,GROUPS,LABEL,TAGS,NAMES,KEY,
    W,bootstrap,load_json,file_hash)
from scripts.v5_prune_tables import ci,table


def sequences(b):
    seq=[]
    for tag in TAGS[1:]+[None]:
        if tag in b.index and b.loc[tag,"pct_hi"]<0:
            seq.append(tag)
        else:
            if len(seq)>=2:
                yield seq
            seq=[]


def main():
    check=load_json(OUT/"audit.json")
    assert file_hash(OUT/"guided.csv")==check["data"]
    assert file_hash(OUT/"pairs.csv")==check["tables"]["pairs"]
    p=pd.read_csv(OUT/"pairs.csv")
    raw=pd.read_csv(OUT/"guided.csv",float_precision="round_trip")
    res=[]
    for (g,w,s,m),a in p[(p.sla=="all")|(p.workflow=="all")].groupby(["group","workflow","sla","method"]):
        a=a.set_index("tag")
        for tags in sequences(a):
            d=raw[(raw.group==g)&raw.tag.isin(tags)&raw.feasible]
            if s!="all":
                d=d[d.sla==s]
            if w!="all":
                d=d[d.workflow==w]
            b=d.pivot(index=["parent","rep","tag"],columns="method",values="cost")
            block=(100*(b[m]/b[BASE]-1)).unstack("tag").reindex(columns=tags).dropna()
            block.index.names=KEY
            for t in tags:
                x=a.loc[t]
                u=bootstrap(block[[t]].rename(columns={t:"pct"}),W(block.index.get_level_values(0).nunique()))
                res.append([LABEL[g],w if w!="all" else s,m," / ".join(NAMES[v] for v in tags),
                     NAMES[t],x.used,ci(x,3),len(block),u["used"],ci(pd.Series(u),3)])
    lines=["# 相邻目标档的节省与共同样本复核",
        "预注册的连续节省条件要求至少相邻两档的 95% 实例区间上界均小于零。三个规模的总体均未满足。下表扫描单一 SLA 或工作流的边际分组，最后三列只保留该段所有档都可行的同一批实例和重复。仅作探索，未校正多重比较。相邻档之间没有观测值。",table("数据|分组|方法|相邻档|目标档|有效实例|成本差 %|交集配对|交集实例|交集成本差 %",res)]
    (OUT/"SEGMENTS_ZH.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axs=plt.subplots(3,2,figsize=(11,11))
    fig.subplots_adjust(left=.16,right=.96,top=.86,bottom=.09,hspace=.27,wspace=.1)
    fig.patch.set_facecolor("#f5f7fa")
    fig.text(.04,.945,"哪些相邻 CCR 档的成本持续低于 ALNS+R1？",fontsize=19,weight="bold",color="#102945")
    fig.text(.04,.905,"全体实例均未形成连续节省区间。下图同时标出工作流和 SLA 分组中的局部结果。",fontsize=11,color="#395775")
    rows=["总体",*WF,"tight","medium","loose"]
    for i,g in enumerate(GROUPS):
        for j,m in enumerate([P3,L]):
            ax=axs[i,j]
            for y,label in enumerate(rows):
                s,w=(label if label in rows[-3:] else "all",label if label in WF else "all")
                b=p[(p.group==g)&(p.method==m)&(p.sla==s)&(p.workflow==w)].set_index("tag")
                chain=set(t for seg in sequences(b) for t in seg)
                for x,t in enumerate(TAGS[1:]):
                    valid=t in b.index and b.loc[t,"used"]>0
                    shade="#eef2f6"
                    text="—"
                    ink="#526c7c"
                    if valid:
                        shade="#ffffff"
                        text=f"{b.loc[t,'pct']:+.2f}"
                        if t in chain:
                            shade,ink="#006e77","white"
                        elif b.loc[t,"pct_hi"]<0:
                            shade,ink="#c8eae5","#125951"
                        elif b.loc[t,"pct_lo"]>0:
                            shade,ink="#fadfcf","#8c3411"
                    ax.add_patch(plt.Rectangle((x-.48,y-.48),.96,.96,facecolor=shade))
                    ax.text(x,y,text,ha="center",va="center",fontsize=9,color=ink,weight="bold" if t in chain else "normal")
            ax.set_xlim(-.5,4.5)
            ax.set_ylim(8.5,-.5)
            ax.set_xticks(range(5),[NAMES[t] for t in TAGS[1:]])
            ax.set_yticks(range(9),rows if not j else [""]*9)
            ax.xaxis.tick_top()
            ax.tick_params(length=0,labelsize=9,pad=3,colors="#395775")
            ax.set_facecolor("#e4eaf0")
            ax.axhline(5.5,color="#9fabba",lw=1)
            ax.axhline(.5,color="#9fabba",lw=1)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(LABEL[g]+"   /   "+m+"+R1",fontsize=12,loc="left",weight="bold",color="#102945")
    fig.text(.04,.046,"数值为成本差（%）。深绿为连续节省，浅绿为单档节省，橙色为增加，白色表示区间含零。横线表示无配对或不适用。",fontsize=10,color="#395775")
    fig.savefig(OUT/"segments.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
