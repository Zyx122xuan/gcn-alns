"""Compare only common deterministic prefixes, never wall-time cutoffs."""
import struct
from diag import *


def same(x,y):
    if type(x)==float:
        return struct.pack(">d",x)==struct.pack(">d",y)
    return x==y


def audit(e,old):
    iid=e["iid"]
    j,z=[json.loads((D/f/(iid+".json")).read_bytes()) for f in ("measured","reference")]
    check(j["iid"]==z["iid"]==iid and file_hash(e["path"])==e["sha"],iid)
    info=dict(iid=iid,scale=e["scale"],tasks=e["tasks"],cpu=j["cpu"],reference_cpu=z["cpu"],
              requests=len(j["calls"]),reference_requests=len(z["calls"]),
              common_requests=min(len(j["calls"]),len(z["calls"])),events=len(j["events"]),
              reference_events=len(z["events"]),common_events=min(len(j["events"]),len(z["events"])),
              measured_miss=sum(not x["hit"] for x in j["calls"]),
              reference_miss=sum(not x["hit"] for x in z["calls"]))
    common=0
    for x,y in zip(j["calls"],z["calls"]):
        for k,v in y.items():
            check(same(x[k],v),"request",iid,x["seq"],k,x[k],v)
        common+=int(not x["hit"])
    info["common_miss"]=common
    for x,y in zip(j["events"],z["events"]):
        check(all(same(v,x[k]) for k,v in y.items()),"event",iid,x,y)
    complete=0
    for x,y in zip(j["rounds"],z["rounds"]):
        check(x["seed"]==y["seed"],"seed",iid)
        if x["completed"] and y["completed"]:
            check(x==y,"complete deployment",iid)
            complete+=1
    info["complete_rounds"]=complete
    for r in (j,z):
        check(sum(x["misses"]+x["hits"] for x in r["rounds"])==len(r["calls"]),iid)
        check(bool(r["events"])==r["feasible"],"final feasibility",iid)
        if r["events"]:
            best=min(r["events"],key=lambda x:x["cost"])
            check(best["solution"]==r["solution"],"final incumbent",iid)
        if iid not in old:
            continue
        hist=old[iid]
        refs=[(a["k"],b) for a in hist["rounds"] for b in a["events"]]
        aligned=list(zip(r["events"],refs))
        for x,(k,y) in aligned:
            check(x["rnd"]==k and x["step"]==y["step"] and same(x["cost"],y["cost"]),"history",iid)
        n=0
        for b in hist["rows"]:
            if not b["solution"]:
                continue
            matches=[x for x,_ in aligned if x["rnd"]==b["best_round"] and same(x["cost"],b["cost"])]
            if not matches:
                continue
            t=r["calls"][matches[0]["seq"]]
            check(t["feasible"]==b["feasible"] and t["solution"]==b["solution"] and
                  same(t["r_max"],b["r_max"]) and same(t["c_base"],b["c_base"]),"history endpoint",iid)
            n+=1
        misses=[x for x in r["calls"] if not x["hit"]]
        prev=[x for x in hist["calls"] if x["stage"]=="search"]
        for x,y in zip(misses,prev):
            check(x["faults"]==y["faults"],"history faults",iid)
        if r is j:
            info.update(old_miss=len(prev),old_events=len(refs),old_common_events=len(aligned),
                        old_endpoints=n,old_common_miss=min(len(prev),len(misses)))
    return info


if __name__=="__main__":
    check(not (D/"STOP.json").exists() and (D/"execution.json").exists(),"not complete")
    old=archive()
    rows=[audit(x,old) for x in read(D/"panel.csv") if x["scale"]!="small"]
    for k in ("requests","reference_requests","common_requests","events","reference_events",
              "common_events","measured_miss","reference_miss","common_miss","complete_rounds",
              "old_events","old_common_events","old_miss","old_common_miss","old_endpoints"):
        print(k,sum(x.get(k,0) for x in rows))
    write_csv(D/"prefix_audit.csv",rows)
