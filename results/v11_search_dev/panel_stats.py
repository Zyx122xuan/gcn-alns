"""Paired instance-weighted bootstrap, two cluster definitions."""
from panel_run import G,RC,RA,EXACT,check,read,write_csv
from sample import OLD,DEST
from collections import defaultdict,Counter
from statistics import mean,median
import numpy as np

RATES=(.1,.5,2.)
GROUPS=("small","medium60","real_medium","all")


def index(paths,old):
    out={}
    for p in paths:
        for r in read(p):
            if r["method"] not in (RC,EXACT,RA):
                continue
            once=old and not r["c"]
            check(not once or r["method"]==RA,"once")
            for c in RATES if once else [float(r["c"])]:
                for rep in range(3) if once else [int(r["rep"])]:
                    k=r["iid"],r["method"],rep,c
                    check(k not in out and r["feasible"] in ("True","False"),k)
                    out[k]=dict(f=r["feasible"]=="True",cost=float(r["cost"]) if r["cost"] else None,
                                gen=int(r["generation"]) if r["generation"] else None)
    check(len(out)==6480,len(out))
    return out


def vector(i,idx):
    def pair(m,c):
        return [(idx[i,RC,r,c],idx[i,m,r,c]) for r in range(3)]
    def delta(m,c):
        return 100*mean(int(a["f"])-int(b["f"]) for a,b in pair(m,c))
    costs=[100*(a["cost"]-b["cost"])/b["cost"] for a,b in pair(RA,2.) if a["f"] and b["f"]]
    return [1,delta(RA,2.),mean(costs) if costs else 0.,int(bool(costs)),
            delta(EXACT,2.),delta(EXACT,.5),len(costs)]


def bootstrap(ids,idx,clusters):
    # Within each resampled cluster retain every instance, with all its reps.
    # Divide by the resampled instance count, not the number of clusters.
    keys=sorted({clusters[i] for i in ids})
    pos={k:j for j,k in enumerate(keys)}
    values=np.zeros((len(keys),7))
    for i in ids:
        values[pos[clusters[i]]]+=vector(i,idx)
    rng=np.random.default_rng(2026)
    draws=rng.integers(0,len(keys),size=(20000,len(keys)))
    w=np.zeros(draws.shape)
    np.add.at(w,(np.arange(20000)[:,None],draws),1.)
    samples=np.einsum("ij,jk->ik",w,values,optimize=False)
    total=values.sum(axis=0)
    result=dict(clusters=len(keys),common_instances=int(total[3]),common_runs=int(total[6]))
    for lab,j,d in (("ra_pp",1,0),("ra_pct",2,3),("exact2_pp",4,0),("exact05_pp",5,0)):
        ok=samples[:,d]>0
        means=samples[ok,j]/samples[ok,d]
        result[lab]=total[j]/total[d] if total[d] else None
        result[lab+"_low"],result[lab+"_high"]=np.percentile(means,[2.5,97.5]) if len(means) else (None,None)
        if d:
            result["valid_cost"]=int(ok.sum())
    return result


def main():
    panel=read(G/"panel.csv")
    clusters={x["iid"]:x["cluster"] for x in panel}
    counts=Counter(clusters.values())
    check(Counter(counts.values())=={1:80,2:11,3:46},"snapshots")
    rates,intervals,gens=[],[],[]
    for version,data in (("v1",index([OLD/"combined.csv",DEST/"runs.csv"],True)),
                         ("v11",index([G/"runs.csv"],False))):
        for name in GROUPS+("medium",):
            ids=sorted(x["iid"] for x in panel if name=="all" or x["group"]==name or
                       (name=="medium" and x["group"]!="small"))
            for method in (RC,EXACT,RA):
                for c in RATES:
                    rows=[data[i,method,r,c] for i in ids for r in range(3)]
                    rates.append(dict(version=version,group=name,method=method,c=c,n=len(rows),
                                      feasible=sum(x["f"] for x in rows),rate=mean(x["f"] for x in rows)))
                    if method==EXACT:
                        g=[x["gen"] for x in rows]
                        gens.append(dict(version=version,group=name,c=c,n=len(g),
                                         median=median(max(0,z) for z in g),
                                         init_incomplete=sum(z<0 for z in g),
                                         gen1_incomplete=sum(z<1 for z in g)))
            for unit,mapping in (("iid",{i:i for i in ids}),("combo",clusters)):
                intervals.append(dict(version=version,group=name,unit=unit,
                                      **bootstrap(ids,data,mapping)))
    write_csv(G/"feasibility.csv",rates)
    write_csv(G/"intervals.csv",intervals)
    write_csv(G/"generations.csv",gens)


if __name__=="__main__":
    main()
