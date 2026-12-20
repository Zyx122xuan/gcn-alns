"""Rebuild comparisons from the two development baselines and the new journal."""
from regress import OUT,D,read,json,check,same,Path
from diag import L
from probe import RC,RA,EXACT,write_csv,write_json,np
from collections import defaultdict,Counter


def fit(rows,key):
    x=np.log([r["n"] for r in rows])
    y=np.log([r[key] for r in rows])
    k,b=np.polyfit(x,y,1)
    return dict(k=float(k),coef_ms=float(np.exp(b)),r2=float(1-((y-k*x-b)**2).sum()/((y-y.mean())**2).sum()))


def scale(records):
    orig={r["iid"]:r for r in read(D/"by_case.csv")}
    out=[]
    for j in records:
        if j["method"]!=RC:
            continue
        iid=j["iid"]
        e=orig[iid]
        old=json.loads((D/"measured"/(iid+".json")).read_bytes())
        a=[x for x in old["calls"] if not x["hit"]]
        b=j["calls"]
        h=j["history"]
        last=j["rows"][-1]
        check(last["c"]==2 and len(a)==int(e["calls"]),iid)
        # Match the diagnostic's inclusive timing of the final crossing call.
        sims=sum(r["ns"]*r["sim"]/r["cycles"] for r in b)
        n=sum(r["scenarios"] for r in b)
        failures=sum(r["partial"] for r in b)
        old_cost=min((r["cost"] for r in old["events"]),default=None)
        check(old["feasible"]==(old_cost is not None),iid)
        out.append(dict(iid=iid,source=j["source"],workflow=j["workflow"],sla=j["sla"],
            scale=j["scale"],n=int(e["tasks"]),cpu1=sum(x["cpu_ns"] for x in a)/1e9,
            cpu11=sum(x["ns"] for x in b)/1e9,ms1=float(e["ms"]),ms11=sims/1e6/n,
            scenarios1=int(e["scenarios"]),scenarios11=n,full1=len(a),full11=len(b)-failures,
            partial11=failures,iterations1=sum(x["iterations"] for x in old["rounds"]),
            iterations11=h["iterations"],feasible1=old["feasible"],feasible11=last["feasible"],
            cost1=old_cost,cost11=last["cost"],total1=old["cpu"],total11=h["cpu"]))
    check(len(out)==21,"scale")
    return sorted(out,key=lambda r:(r["n"],r["iid"]))


def tiers(records):
    old={(e["iid"],e["method"],float(e["c"])):e for e in read(L/"runs.csv")}
    out=[]
    for j in records:
        if j["scale"]!="large":
            continue
        for r in j["rows"]:
            k=(r["iid"],r["method"],r["c"])
            a=old.pop(k)
            check(int(a["offset"])==r["offset"]==400 and r["misses"]==r["early"]+r["full_verifications"],k)
            pair={q:r[q] for q in ("iid","source","workflow","sla","tasks","method","c")}
            for f in ("cpu","iterations","full_verifications","cache_hits","initial_complete",
                      "initial_evals","feasible","cost","generation","ra_accepted","solution"):
                pair[f+"1"]=a[f]
                pair[f+"11"]=r.get(f)
            out.append(dict(pair,early11=r["early"]))
    check(not old and len(out)==54,"large")
    return sorted(out,key=lambda r:(r["tasks"],r["iid"],r["method"],r["c"]))


def profile():
    totals=defaultdict(lambda:defaultdict(float))
    entries=read(OUT/"profile.csv")
    check(len({e["iid"] for e in entries})==3,"profile")
    for e in entries:
        row=totals[e["file"],e["line"],e["function"]]
        for k in ("calls","self_s","cum_s"):
            row[k]+=float(e[k])
    return sorted([dict(file=f,line=n,function=k,**row) for (f,n,k),row in totals.items()],
                  key=lambda x:-x["cum_s"])[:10]


def main():
    with (OUT/"journal.jsonl").open() as f:
        records=list(map(json.loads,f))
    s=scale(records)
    t=tiers(records)
    p=profile()
    write_csv(OUT/"scale.csv",s)
    write_csv(OUT/"large.csv",t)
    write_csv(OUT/"top10.csv",p)
    summary={}
    for size in ("medium","large"):
        g=[r for r in s if r["scale"]==size]
        summary[size]={}
        for v in ("1","11"):
            n=sum(x["scenarios"+v] for x in g)
            sums={k:sum(x[k+v] for x in g) for k in ("cpu","total","full","iterations","feasible")}
            summary[size][v]=dict(sums,n=n,partial=sum(x["partial11"] for x in g) if v=="11" else 0,
                ms=sum(x["ms"+v]*x["scenarios"+v] for x in g)/n)
        print(size,summary[size])
    summary["fit"]={v:fit(s,"ms"+v) for v in ("1","11")}
    print(summary["fit"])
    write_json(OUT/"summary.json",summary)


if __name__=="__main__":
    main()
