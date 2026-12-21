"""Offline K2 audit. Run from the root with python -B -m results.k2_dev.audit [run|ablation]."""
import sys
import json
from collections import Counter,defaultdict
from results.k2_dev.main import D,K,locked,f
from results.k_dev.audit import read_log,lines,csv_out,events,instance,CFG,Solution
from scripts import run_ablation as a

CALLS = "verify_cpu_early_scenarios"
FINAL = ("solution","feasible","cost","c_base","r_max","extra",*f.PARTS,
         "deadline","r_eff","margin","worst_kind","worst_key","scenario_stats",
         "active","passive","replicas","final_scenarios")


def match(left,right,tag):
    if f.encode(left)!=f.encode(right):
        raise AssertionError(tag)


def endpoints(row):
    return [row[k] for k in FINAL]


def compare(old,new):
    job = old["job"]
    assert new["job"]==job and old["ok"] and new["ok"]
    tag = (job["case"]["iid"],job["base"],job["offset"])
    u,v = (r["history"] for r in (old,new))
    report = dict(iid=tag[0],method=tag[1],offset=tag[2],complete=0,rounds=0,events=0,
                  calls=0,same=0,shift=0,old_rounds=len(u["rounds"]),new_rounds=len(v["rounds"]))
    for h in (u,v):
        assert all(r["completed"] for r in h["rounds"][:-1])
        assert sum(r["misses"] for r in h["rounds"])==len(h[CALLS])
    # Timing alone may end a budgeted trajectory between any two observations.
    # Only A5 can end the entire run naturally before the last cutoff.
    done = [tag[1]=="A5" and h["rounds"][-1]["completed"] for h in (u,v)]
    report["complete"] = int(all(done))
    starts = [0,0]
    for i,(x,y) in enumerate(zip(u["rounds"],v["rounds"])):
        assert x["seed"]==y["seed"] and x["k"]==y["k"]==i+1
        if x["completed"] and y["completed"]:
            report["rounds"]+=1
            assert all(x[k]==y[k] for k in ("hits","misses","iterations","feasible"))
            if tag[1]=="A1":
                match(u["a1"][i],v["a1"][i],(tag,"A1",i))
        for left,right in ((x,y),(y,x)):
            if left["completed"]:
                assert left["hits"]>=right["hits"] and left["misses"]>=right["misses"]
                assert left["iterations"]>=right["iterations"] and len(left["events"])>=len(right["events"])
        ne = min(len(x["events"]),len(y["events"]))
        def seq(r):
            return [(e["step"],e["cost"]) for e in r["events"][:ne]]
        match(seq(x),seq(y),(tag,"events",i))
        report["events"]+=ne
        nc = min(x["misses"],y["misses"])
        def checks(h,start):
            return [c[1:] for c in h[CALLS][start:start+nc]]
        match(checks(u,starts[0]),checks(v,starts[1]),(tag,"checks",i))
        report["calls"]+=nc
        starts[0]+=x["misses"]
        starts[1]+=y["misses"]
    for h,other in ((u,v),(v,u)):
        if len(h["rounds"])<len(other["rounds"]):
            assert tag[1]!="A5" and h["rounds"][-1]["end"]>=new["rows"][-1]["budget"]
    def incumbent(h,t):
        return [(e["round"],e["step"],e["cost"]) for e in h["incumbents"] if e["cpu"]<=t]
    for x,y in zip(old["rows"],new["rows"],strict=True):
        assert x["budget"]==y["budget"] and x["c"]==y["c"]
        if incumbent(u,x["budget"])==incumbent(v,y["budget"]) or (all(done) and x["c"]==2.):
            match(endpoints(x),endpoints(y),(tag,"incumbent",x["c"]))
            if x["solution"]:
                match(old["deployments"][x["deployment_id"]],new["deployments"][y["deployment_id"]],
                      (tag,"ordered deployment",x["c"]))
        if f.encode(endpoints(x))==f.encode(endpoints(y)):
            report["same"]+=1
        else:
            report["shift"]+=1
    return report


def check_trace(obj):
    job = obj["job"]
    hist = obj["history"]
    spans = hist["r1_spans"]
    by_seed = {r["seed"]:r for r in hist["rounds"]}
    prior = 0.
    for span in spans:
        r = by_seed[span["seed"]]
        assert prior<=span["start"]<=span["end"]<=r["end"] and r["start"]<=span["start"]
        prior = span["end"]
        assert span["calls"]==len(span["trials"]) and span["removed"]==sum(d for _,d in span["trials"])
        prev = span["start"]
        for t,deleted in span["trials"]:
            assert prev<=t<=span["end"] and deleted in (0,1)
            prev = t
    if job["base"]=="A2":
        assert not spans
    if job["base"]=="A7":
        assert not any(s["calls"] for s in spans)
    timer = f.Calls()
    timer.log = hist[CALLS]
    for x in obj["rows"]:
        assert not x["failed"] and set(f.COLUMNS)<=x.keys() and x["offset"]==job["offset"]
        assert x["method"]==job["base"] and x["sha"]==job["case"]["sha"]
        assert x["budget"]==round(x["n"]*x["c"],9)
        events(x)
        copy = x.copy()
        timer.attach(copy)
        assert x==copy
        cut = x["budget"]
        attempts = sum(t<=cut for s in spans for t,_ in s["trials"])
        removed = sum(d for s in spans for t,d in s["trials"] if t<=cut)
        cpu = sum(min(cut,s["end"])-min(cut,s["start"]) for s in spans)
        assert (x["r1_calls"],x["r1_removed"],x["r1_cpu"])==(attempts,removed,cpu)
        assert 0<=removed<=attempts and 0<=cpu<=cut
        if x["solution"] is None:
            assert not x["feasible"] and x["deployment_id"] is None
            continue
        dep = obj["deployments"][x["deployment_id"]]
        assert f.content_hash(dep)==x["solution"]
        assert all(x[k] is not None for k in FINAL)
        assert x["active"]==sum(dep["mode"].values()) and x["passive"]==x["n"]-x["active"]
        assert x["replicas"]==sum(map(len,dep["placement"].values()))==x["n"]+x["extra"]
        if job["base"]=="A7":
            assert x["active"]==x["extra"]==0 and len(dep["placement"])==x["n"]
            assert all(len(v)==1 for v in dep["placement"].values()) and not any(dep["mode"].values())
            inst = instance(job["case"]["path"],x["sha"])
            sol = Solution(**{k:{int(i):item for i,item in field.items()} for k,field in dep.items()})
            finals = f.Finals()
            result = finals(inst,sol,CFG)
            finals.attach([result])
            match(endpoints(x),endpoints(f.json_safe(result)),("A7 offline",x["iid"],x["c"]))


def audit(name):
    cases,reg = locked()
    root,prev = D/name,K/name
    if name=="run":
        expected = [j for j in f.dispatch(cases) if j["base"]==f.vc.RC]
    else:
        expected = a.dispatch(cases)
        reg["ablations"] = a.identity()
        assert reg["ablations"]==json.loads((D/"variants.json").read_bytes())
    dispatch = json.loads((root/"dispatch.json").read_bytes())
    jobs = dispatch["jobs"]
    assert jobs==expected and reg==dispatch["identity"]
    summary = json.loads((root/"summary.json").read_bytes())
    assert summary["crashes"]==summary["failed"]==0 and summary["jobs"]==len(jobs)
    oldjobs = json.loads((prev/"dispatch.json").read_bytes())["jobs"]
    refs = {f.content_hash(j):i for i,j in enumerate(oldjobs)}
    oldsha = {x["index"]:x["sha"] for x in lines(prev/"journal.jsonl")}
    rows = defaultdict(list)
    for x in lines(root/"rows.jsonl"):
        rows[x["index"]].append(x)
    journal = lines(root/"journal.jsonl")
    assert sorted(r["index"] for r in journal)==sorted(rows)==list(range(len(jobs)))
    checks = []
    stats = Counter()
    for r in journal:
        i = r["index"]
        j = jobs[i]
        assert r["ok"] and r["attempt"]==1 and f.file_hash(root/f"attempts/{i:05d}-1.json.gz")==r["sha"]
        obj = read_log(root,i)
        assert j==obj["job"] and obj["ok"] and obj["attempt"]==1
        assert rows[i]==[dict(x,index=i,attempt=1) for x in obj["rows"]]
        assert [x["c"] for x in rows[i]]==list(f.RATES)
        check_trace(obj)
        stats["rows"]+=len(rows[i])
        stats["deployed"]+=sum(x["solution"] is not None for x in rows[i])
        if j["base"]=="A7":
            assert not j["case"]["group"].endswith("large")
            stats["a7_runs"]+=1
            stats["a7_verified"]+=sum(x["solution"] is not None for x in rows[i])
            continue
        k = refs[f.content_hash(j)]
        assert f.file_hash(prev/f"attempts/{k:05d}-1.json.gz")==oldsha[k]
        checks.append(compare(read_log(prev,k),obj))
    for key in ("complete","rounds","events","calls","same","shift"):
        stats[key] = sum(row[key] for row in checks)
    stats["compared"] = len(checks)
    assert stats["compared"]==(51 if name=="run" else 282)
    assert stats["a7_runs"]==(0 if name=="run" else 45)
    assert summary["rows"]==stats["rows"]==3*len(jobs)
    csv_out(D/(name+"_comparison.csv"),checks)
    f.save(D/(name+"_audit.json"),dict(stats))
    print(name,dict(stats))


if __name__=="__main__":
    for name in sys.argv[1:] or ("run","ablation"):
        assert name in ("run","ablation")
        audit(name)
