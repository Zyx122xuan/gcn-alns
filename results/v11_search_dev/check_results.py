"""Read-only coverage, event and cost checks."""
from panel_stats import *
from regress import same,file_hash
from panel_run import jobs
from full_profile import F,CONF
from pathlib import Path
import json


def main():
    inputs,tasks=jobs()
    dispatch=read(G/"dispatch.csv")
    key=lambda r:(r["iid"],r["method"],int(r["offset"]))
    check(len(tasks)==len(dispatch)==2160 and list(map(key,dispatch))==list(map(key,tasks)),"dispatch")
    check(file_hash(CONF)=="642454667a31f47283babe89d61251406ad1504a3d1b35f882aca6a4a8cda068","config")
    check(file_hash("config/frozen/rc_alns_v1.yaml")==
          "334a74a6c31819d71f889eb124bb5ab4c7c60ff981532d69c70dd244e4ef9376","frozen")
    for name,fields in (("trajectory",["iid","method","v1","v11","records"]),
                        ("construct",["iid","method","v1","v11","choices"]),
                        ("archive",["iid","seq","solution","feasible","cost","scenarios"]),
                        ("sample",["iid","method","line","draw","solution","feasible","cost","scenarios"])):
        def table(folder):
            return sorted(tuple(x[k] for k in fields) for x in read(folder/(name+".csv")))
        check(table(G)==table(F),name)
    data=read(G/"runs.csv")
    result={(*key(r),float(r["c"])):r for r in data}
    check(len(result)==len(data)==6480,"coverage")
    ref={}
    for path in (OLD/"combined.csv",DEST/"runs.csv"):
        for r in read(path):
            if r["method"]==RA:
                ref[r["iid"]]=r
    check(len(ref)==240,"RA references")
    seen=set()
    with (G/"panel.jsonl").open(encoding="utf8") as f:
        for line in f:
            j=json.loads(line)
            k=key(j)
            check(k not in seen and j["offset"]==300+j["rep"],k)
            seen.add(k)
            check(tuple(r["c"] for r in j["rows"])==RATES,k)
            h=j["history"]
            for r in j["rows"]:
                stored=result[(*k,r["c"])]
                for field,v in r.items():
                    same("" if v is None else str(v),stored[field],k,field)
                if j["method"]==RC:
                    events=[e["cost"] for a in h["rounds"] for e in a["events"] if e["cpu"]<=r["budget"]]
                    same(min(events,default=None),r["cost"],k,"RC event")
                    check(bool(events)==r["feasible"],k)
                if j["method"]==EXACT:
                    done=sum(ev[0]<=r["budget"] for ev in h["evaluations"])
                    gen=max((ev[1] for ev in h["generations"] if ev[0]<=r["budget"]),default=-1)
                    check(gen==r["generation"] and min(done,50)==r["initial_evals"] and
                          done==r["cache_hits"]+r["full_verifications"],k)
                    if not done:
                        check(not r["feasible"] and r["solution"] is None,k)
                if j["method"]==RA:
                    old=ref[j["iid"]]
                    for field in ("cost","solution","feasible","r_max","c_base"):
                        same(old[field],stored[field],k,field)
    check(seen==set(map(key,tasks)),"completed keys")
    for r in read(G/"feasibility.csv"):
        if r["version"]!="v11":
            continue
        group=r["group"]
        rows=[x for x in data if r["method"]==x["method"] and r["c"]==x["c"]
              and (group in ("all",x["group"]) or group=="medium" and x["group"]!="small")]
        check(len(rows)==int(r["n"]) and sum(x["feasible"]=="True" for x in rows)==int(r["feasible"]),r)
    print("PASS F identity, configuration, 2160 trajectories, 6480 cutoffs, RA, rates")


if __name__=="__main__":
    main()
