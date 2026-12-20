"""Development-only S1-S9 feasibility prototype. No formal inputs or tests of hypotheses."""
from results.k_dev.audit import D,lines,csv_out,f
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from collections import defaultdict,Counter
from statistics import median
from bisect import bisect_right
import json

OUT = D/"prototype"
SEARCH = [*f.SEARCH, "A1","A2","A3","A4","A5","A6"]
GROUPS = f.GROUPS
SHORT = ["Real small","Real medium","Synthetic medium","Real large","Synthetic large"]
COLORS = dict(zip(SEARCH,["#09435c","#c55220","#238e83","#8559a5","#d1881e",
                          "#607597","#ae4f7e","#467a32","#885043","#1264b0"]))
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                     "grid.alpha":.18,"axes.axisbelow":True,"font.size":9})


def save(fig,name):
    fig.tight_layout(rect=(0,0,.99,.94))
    fig.savefig(OUT/(name+".png"),dpi=155,bbox_inches="tight")
    plt.close(fig)


def curves(data):
    rows = [r for r in data if r["method"] in SEARCH and r["c"]==2.]
    series = {}
    groups = defaultdict(list)
    for r in rows:
        key = r["iid"],r["offset"],r["method"]
        groups[r["group"],r["method"]].append(key)
        e = r["improvements"]
        series[key] = ([x["cpu"]/r["n"] for x in e],[x["cost"] for x in e],r)
    def at(key,t):
        cpu,cost,_ = series[key]
        idx = bisect_right(cpu,t)-1
        return cost[idx] if idx>=0 else None
    one,two,med = [],[],[]
    for (g,m),keys in groups.items():
        for c in f.RATES:
            for field in ("first_cpu","first_confirmed_cpu"):
                values = [series[k][2][field]/series[k][2]["n"] for k in keys if series[k][2][field] is not None]
                obs = sorted(v for v in values if v<=c)
                med.append(dict(group=g,method=m,c=c,clock=field,runs=len(keys),found=len(obs),
                                proportion=len(obs)/len(keys),median_found=median(obs) if obs else None,
                                median_all=obs[(len(keys)-1)//2] if 2*len(obs)>=len(keys) else None))
        times = {0.,*f.RATES}
        for k in keys:
            x = series[k][2]
            times.update(x[field]/x["n"] for field in ("first_cpu","first_confirmed_cpu")
                         if x[field] is not None and x[field]<=x["n"]*2)
        for t in sorted(times):
            count = sum(at(k,t) is not None for k in keys)
            confirmed = sum(series[k][2]["first_confirmed_cpu"] is not None and
                            series[k][2]["first_confirmed_cpu"]/series[k][2]["n"]<=t for k in keys)
            one.append(dict(group=g,method=m,t=t,runs=len(keys),found=count,share=count/len(keys),
                            confirmed=confirmed,confirmed_share=confirmed/len(keys)))
        for step in range(201):
            t = step/100
            ratios = defaultdict(list)
            for k in keys:
                ref = (*k[:2],f.vc.RC)
                if at(k,t) is not None and at(ref,t) is not None:
                    ratios[k[0]].append(at(k,t)/at(ref,2.))
            vals = [np.mean(v) for v in ratios.values()]
            two.append(dict(group=g,method=m,t=t,pairs=sum(map(len,ratios.values())),instances=len(vals),
                            ratio=np.mean(vals) if vals else None))
    csv_out(OUT/"S1.csv",one)
    csv_out(OUT/"S1_medians.csv",med)
    csv_out(OUT/"S2.csv",two)
    for filename,table,field,title in [
        ("S1",one,"share","Share with an exactly verified feasible candidate by discovery time"),
        ("S1_confirmed",one,"confirmed_share","Share by actual confirmation time, including post-search checks"),
        ("S2",two,"ratio","Best verified cost relative to RC at 2.0 on pairwise common support")]:
        fig,axes = plt.subplots(2,3,figsize=(12,6.2))
        fig.suptitle(title+"  |  Development only",fontsize=14)
        for ax,g,label in zip(axes.flat,GROUPS,SHORT):
            for m in SEARCH:
                subset = [v for v in table if v["group"]==g and v["method"]==m]
                if subset:
                    ax.step([v["t"] for v in subset],[v[field] for v in subset],where="post",
                            color=COLORS[m],label=m,lw=1.7 if m==f.vc.RC else 1.2)
            ax.set(title=label,xlabel="CPU seconds per task",xlim=(0,2))
            if field!="ratio":
                ax.set_ylim(-.02,1.04)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:
                if not any(v["pairs"] for v in table if v["group"]==g):
                    ax.text(.5,.65,"No common feasible pairs",transform=ax.transAxes,ha="center")
                ax.axhline(1,color="grey",lw=.75,ls="--")
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc="center",ncol=2,frameon=False)
        save(fig,filename)


def describe(df,keys,columns,name):
    rows = []
    for group,x in df.groupby(keys,sort=True):
        for field in columns:
            values = x[field].dropna()
            q = values.quantile([.25,.5,.75]).tolist()
            rows.append(dict(zip(keys,group),metric=field,n=len(values),missing=len(x)-len(values),
                             q1=q[0],median=q[1],q3=q[2]))
    csv_out(OUT/(name+".csv"),rows)


def distributions(df):
    x = df[df.solution.notna()].copy()
    x["span_ratio"] = x.c_base/x.deadline
    x["risk_ratio"] = x.r_max.astype(float)/x.r_eff.where(x.r_eff>0)
    x["active_share"] = x.active/x.n
    x["over"] = x.r_max.astype(float)>x.r_eff+1e-9
    x["scale"] = x.group.map(dict(zip(GROUPS,["small","medium","medium","large","large"])))
    describe(x,["method","group","sla","c"],["span_ratio","risk_ratio","margin","active_share",
                                             "replicas","extra",*f.PARTS],"S3")
    keys = ["method","scale","sla","c"]
    freq = x.groupby(keys+["worst_kind"]).size().unstack(fill_value=0).reindex(
        columns=["task","node","link"],fill_value=0)
    freq["total"] = freq.sum(axis=1)
    for k in ("task","node","link"):
        freq[k+"_share"] = freq[k]/freq.total
    freq.to_csv(OUT/"S4.csv",lineterminator="\n")
    raw = x[x.method.isin([*f.CONSTRUCT,*f.ra_repair.EVOLUTIONARY])]
    assert raw.method.nunique()==11
    describe(raw,["method","c"],["risk_ratio","span_ratio"],"S7")
    raw.groupby(["method","c"]).over.agg(["size","sum","mean"]).to_csv(OUT/"S7_exceed.csv",lineterminator="\n")
    view = x[(x.scale!="large") & (x.c==2.)]
    fig,axes = plt.subplots(1,3,figsize=(12,10),sharey=True)
    labels = sorted(view.method.unique())
    for ax,(metric,title) in zip(axes,[("active_share","Median active share"),("node","Node worst"),
                                        ("over","Recovery exceeded")]):
        values = view.assign(node=view.worst_kind=="node").groupby("method")[metric]
        series = values.median() if metric=="active_share" else values.mean()
        ax.barh(labels,series.reindex(labels),color="#14716b",height=.64)
        ax.set(title=title,xlim=(0,1))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Returned deployments at 2.0 CPU seconds per task  |  Development only")
    save(fig,"S3_S4_S7")


def ranks(df):
    x = df[(df.c==2.) & ~df.group.str.endswith("large") & ~df.method.isin(SEARCH[4:])]
    scores = []
    for iid,group in x.groupby("iid"):
        by = {}
        for m,sub in group.groupby("method"):
            vals = sub[sub.feasible].cost
            by[m] = (-sub.feasible.mean(),vals.mean() if len(vals) else float("inf"))
        assert len(by)==35
        ref = by[f.vc.RC]
        for m,v in by.items():
            rank = 1+sum(w<v for w in by.values())+(sum(w==v for w in by.values())-1)/2
            scores.append(dict(iid=iid,method=m,rate=-v[0],mean_cost=v[1] if v[0] else None,
                               win=int(v<ref),tie=int(v==ref),loss=int(v>ref),rank=rank))
    csv_out(OUT/"S8_cases.csv",scores)
    table = pd.DataFrame(scores).groupby("method").agg(
        wins=("win","sum"),ties=("tie","sum"),losses=("loss","sum"),mean_rank=("rank","mean"))
    assert np.all(table.wins+table.ties+table.losses==15) and abs(table.mean_rank.sum()-630)<1e-6
    table.sort_values("mean_rank").to_csv(OUT/"S8.csv",lineterminator="\n")
    fig,ax = plt.subplots(figsize=(9,8))
    table.sort_values("mean_rank",ascending=False)[["wins","ties","losses"]].plot.barh(
        ax=ax,stacked=True,color=["#12736b","#b1c5cd","#cc713a"],width=.68)
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1),frameon=False)
    ax.set(xlabel="Development instances",ylabel="",xlim=(0,15))
    fig.suptitle("Against RC at 2.0 CPU seconds per task  |  Development only")
    save(fig,"S8")


def checks():
    links = pd.read_csv(D/"S5_links.csv")
    forced = pd.read_csv(D/"S6_checks.csv")
    panel = {x["iid"]:("large" if x["group"].endswith("large") else "main")
             for x in json.loads((D/"lock.json").read_bytes())["cases"]}
    for frame in (links,forced):
        frame["panel"] = frame.iid.map(panel)
    keys = ["panel","method","c"]
    a = links.groupby(keys).agg(returns=("links","size"),scenarios=("links","sum"),
                                           violations=("violations","sum"),max_excess=("max_excess","max"))
    b = forced.groupby(keys).agg(feasible=("required","size"),required=("required","sum"),
                                            exceptions=("exceptions","sum"))
    a.to_csv(OUT/"S5.csv",lineterminator="\n")
    b.to_csv(OUT/"S6.csv",lineterminator="\n")
    fig,axes = plt.subplots(1,2,figsize=(9,3.9))
    for ax,table,column,title in [(axes[0],a,"violations","Link violations"),(axes[1],b,"exceptions","Passive exceptions")]:
        values = table.groupby(level=["c","panel"])[column].sum().unstack().reindex(columns=["main","large"])
        values.plot.bar(ax=ax,rot=0,color=["#126962","#d37d3d"],width=.68)
        for bars in ax.containers:
            ax.bar_label(bars)
        ax.legend(frameon=False,ncol=2)
        ax.set(title=title,xlabel="CPU seconds per task",ylim=(0,max(1,values.max().max()*1.5)))
    fig.suptitle("Offline checks  |  Development only")
    save(fig,"S5_S6")
    samples = pd.read_csv(D/"S9_calls.csv")
    describe(samples,["group","n"],["cpu","scenarios"],"S9")
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,key,title in zip(axes,["cpu","scenarios"],["CPU seconds","Scenarios"]):
        for group,label in zip(GROUPS,SHORT):
            subset = samples[samples.group==group]
            ax.scatter(subset.n,subset[key],s=10,alpha=.45,label=label)
        ax.set(xlabel="Tasks",ylabel=title,xscale="log")
        if key=="cpu":
            ax.set_yscale("symlog",linthresh=.02)
    axes[1].legend(fontsize=8,frameon=False)
    fig.suptitle("RC full verifier calls including overruns  |  Development only")
    save(fig,"S9")


def main():
    OUT.mkdir(exist_ok=True)
    rows = lines(D/"run/rows.jsonl")+lines(D/"ablation/rows.jsonl")
    assert len(rows)==3231
    curves(rows)
    df = pd.DataFrame(rows)
    distributions(df)
    ranks(df)
    checks()
    for i in range(1,10):
        assert len(pd.read_csv(OUT/f"S{i}.csv"))>0
    print("S1-S9",len(list(OUT.glob("*.png"))),"plots")


if __name__=="__main__":
    main()
