"""Aggregate whole-run profiles and recheck rejection summaries without new runs."""
from full_profile import G,read,write_csv,check,CATS
from collections import defaultdict,Counter
from statistics import median,mean
from probe import write_json


def profiles():
    top=[]
    shares=[]
    for stage in ("before","after"):
        rows=read(G/(stage+"_profile.csv"))
        runs=read(G/(stage+"_cpu.csv"))
        for dim in ["all","medium","large"]+[e["iid"] for e in runs]:
            entries=defaultdict(Counter)
            group=[r for r in runs if dim in ("all",r["scale"],r["iid"])]
            cpu=sum(float(r["cpu"]) for r in group)
            shares.append(dict(stage=stage,group=dim,cpu=cpu,iterations=sum(int(r["iterations"]) for r in group),
                               **{k:100*sum(float(r[k]) for r in group)/cpu for k in CATS}))
            for r in rows:
                if dim in ("all",r["scale"],r["iid"]):
                    for name in ("calls","self_s","cum_s"):
                        entries[r["file"],r["line"],r["function"]][name]+=float(r[name])
            for basis in ("cum_s","self_s"):
                for n,k in enumerate(sorted(entries,key=lambda x:-entries[x][basis])[:20],1):
                    top.append(dict(stage=stage,group=dim,basis=basis,rank=n,file=k[0],
                                    line=k[1],function=k[2],**entries[k]))
    write_csv(G/"top20.csv",top)
    write_csv(G/"distribution.csv",shares)


def diagnostic():
    raw=read(G/"certificates.csv")
    trials=read(G/"repairs.csv")
    baseline={r["iid"]:r for r in trials if r["kind"]=="reactive"}
    repairs=[r for r in trials if r["kind"]!="reactive"]
    check(len(raw)==30981 and len(baseline)==12 and len(repairs)==36,"coverage")
    keys=Counter()
    for r in raw:
        check(float(r["delay"])>float(r["r_eff"])+1e-9 and float(r["rmax"])>=float(r["delay"]),r)
        keys[r["iid"],r["key"]]+=1
    write_csv(G/"keys.csv",[dict(iid=i,key=k,hits=n,repeat=n-1) for (i,k),n in sorted(keys.items())])
    for e in read(G/"diagnosis.csv"):
        k=Counter({key:v for (i,key),v in keys.items() if i==e["iid"]})
        check(sum(k.values())==int(e["early"]) and sum(k.values())-len(k)==int(e["repeated"])
              and k[e["max_key"]]==int(e["max_hits"]),e)
    stats={}
    for name in ("all","initial","current","cheapest"):
        group=[x for x in repairs if name in ("all",x["kind"])]
        good=[x for x in group if x["feasible"]=="True"]
        diff=[100*(float(x["cost"])/float(baseline[x["iid"]]["cost"])-1) for x in good
              if baseline[x["iid"]]["feasible"]=="True"]
        stats[name]=dict(n=len(group),feasible=len(good),cpu=median(float(x["cpu"]) for x in group),
                         paired=len(diff),pct=mean(diff) if diff else None,
                         change=mean(float(x["change"]) for x in good) if good else None)
    stats.update(early=len(raw),repeated=len(raw)-len(keys),types=dict(Counter(x["kind"] for x in raw)),
                 median_error=median(float(x["error"]) for x in raw))
    write_json(G/"repair_summary.json",stats)
    print(stats)


if __name__=="__main__":
    profiles()
    diagnostic()
