"""Tabulate exact-matching v5 replays and persistent per-task replica origins."""
import pandas as pd
from scripts.v5_montage import OUT, SOURCES, ALNS, GCN, load_json, file_hash, Counter

KEY=["iid","rep"]
T=(0,1,10,25,50,100,200,500,900,1000)


def summarize():
    info=load_json(OUT/"complete.json")
    assert len(info["files"])==90 and info["script"]==file_hash("scripts/v5_montage.py")
    all_runs,events,origins,inits,points=[],[],[],[],[]
    for name,digest in info["files"].items():
        p=OUT/"runs"/name
        assert file_hash(p)==digest
        d=load_json(p)
        ident={k:d[k] for k in ["iid","rep","method"]}
        for k,init in d["init"].items():
            inits.append(dict(**ident,proposal=k,selected=d["selected"]==k,**init))
        source=Counter()
        for task,(stage,step,budget,risk,action) in d["out"].items():
            source[stage]+=1
            if stage!="initial":
                assert 0<step<=d["steps"] and risk>budget
            origins.append(dict(**ident,task=task,stage=stage,step=step,budget=budget,window=d["window"],
                                risk=risk,action=action,limited=budget is not None and budget+1e-9<d["window"],
                                squeezed=risk is not None and risk<=d["window"]))
        assert sum(source.values())==d["extra"]
        rec=d["records"]
        events.append(dict(**ident,**d["events"]))
        row=dict(**ident,selected=d["selected"],start=d["init"][d["selected"]]["extra"],final=d["extra"],
                 steps=d["steps"],feasible=d["feasible"],cost=d["cost"],backup=d["backup"],records=len(rec),
                 first_step=rec[0]["step"] if rec else None,first_extra=rec[0]["extra"] if rec else None,
                 **{k:source[k] for k in SOURCES})
        all_runs.append(row)
        assert len(d["timeline"])==d["steps"]+1
        for t in T:
            actual,extra,best,retained=d["timeline"][min(t,d["steps"])]
            assert actual==min(t,d["steps"])
            points.append(dict(**ident,t=t,actual=actual,current=extra,best=best,retained=retained))
    runs=pd.DataFrame(all_runs)
    assert len(runs)==90 and not runs.duplicated(KEY+["method"]).any()
    runs["paired"]=runs.groupby(KEY).feasible.transform("all")
    out=[]
    for label,rows in [("runs",runs),("origins",origins),("events",events),("inits",inits),("points",points)]:
        if label=="runs":
            df=runs
        else:
            df=pd.DataFrame(rows).merge(runs[KEY+["method","paired","feasible"]],on=KEY+["method"],validate="m:1")
        if label=="events":
            df=df.fillna(0)
        df.to_csv(OUT/(label+".csv"),index=False)
        if label=="points":
            for cohort,group in [("all",df),("paired",df[df.paired])]:
                for (m,t),s in group.groupby(["method","t"]):
                    out.append(dict(cohort=cohort,method=m,t=t,n=len(s),current=s.current.mean(),
                                best_n=s.best.count(),best=s.best.mean(),retained=s.retained.mean()))
    curves=pd.DataFrame(out)
    curves.to_csv(OUT/"curves.csv",index=False)
    print(runs.groupby(["method","selected"]).size())
    print(runs[runs.paired].groupby("method")[["start","first_step","first_extra","final","cost","backup","records",*SOURCES]].mean().round(3).to_string())
    print(curves.query("cohort=='paired'").round(2).to_string(index=False))


if __name__=="__main__":
    summarize()
