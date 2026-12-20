"""Check every row and independently reconstruct every distinct ordered deployment."""
from results.k_dev.main import D,locked,OLD,compare
from scripts import run_ablation as a, run_formal as f
from gcnalns.core.model import Solution
from gcnalns.core.dag import topological_order
from gcnalns.core.fault_set import build_fault_set
from results.scale_diag_dev.links_offline import Replay
import json
import gzip
import csv
import time
from collections import Counter,defaultdict
from functools import lru_cache
from unittest.mock import patch

CFG = f.load_config(f.CONF)


def lines(path):
    with path.open(encoding="utf8") as file:
        return [json.loads(line) for line in file]


def csv_out(path,rows,keys=None):
    with path.open("w",encoding="utf8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=keys or list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(None)
def instance(path,sha):
    raw = f.Path(path).read_bytes()
    assert f.sha(raw)==sha
    inst = f.instance_from_dict(json.loads(raw))
    fac = f.get_factory(inst,CFG)
    f.compute_structural(inst.workflow,inst.continuum,CFG,fac)
    return inst


def forced(inst):
    wf = inst.workflow
    order = topological_order(wf)
    p = {i:min(f.exec_time(inst,i,k) for k in inst.continuum.nodes) for i in order}
    eft,tail = {},{}
    for i in order:
        eft[i] = max((eft[j] for j in wf.predecessors(i)),default=0.)+p[i]
    for i in reversed(order):
        tail[i] = max((p[j]+tail[j] for j in wf.successors(i)),default=0.)
    rc = CFG["recovery"]
    return [i for i in order if eft[i]+rc["delta_detect"]+rc["delta_replan"]+p[i]+tail[i]>inst.deadline]


def replay(task):
    key,case,dep = task
    start = time.process_time()
    inst = instance(case["path"],case["sha"])
    sol = Solution(**{k:{int(i):v for i,v in items.items()} for k,items in dep.items()})
    assert set(sol.placement)==set(inst.workflow.tasks) and all(sol.placement.values())
    calls = f.Finals()
    snapshots = []
    original = f.bp.verify
    def observe(*args,**kwargs):
        result = original(*args,**kwargs)
        snapshots.append((args[4],result))
        return result
    with patch.object(f.bp,"verify",observe):
        row = calls(inst,sol,CFG).copy()
    calls.attach([row])
    for k in ("final_cpu","final_wall","final_verify_cpu","deployment_id"):
        row.pop(k)
    (base,v), = snapshots
    fac = f.get_factory(inst,CFG)
    offline = Replay(inst,sol,base,fac,CFG)
    total,bad,excess = 0,0,0.
    for fault in build_fault_set(inst,sol,base):
        if fault.kind!="link":
            continue
        i,j,k,l = fault.i,fault.j,fault.k,fault.l
        size = inst.workflow.data.get((i,j),0.)
        fp,kp = offline.effective[i]
        t = base.finish[i,k]+fac.comm_delay(k,l,size)
        records = [(node,kp,fp,t,CFG["recovery"]["delta_link_rec"],fp+fac.comm_delay(kp,node,size))
                   for node in sol.replicas(j)]
        _,_,delta,_ = offline.arrivals(i,j,k,l,records)
        delay = v.per_fault[fault.label()]
        total += 1
        bad += delay>delta+1e-9
        excess = max(excess,delay-delta)
    assert total==len(v.by_kind["link"])
    return key,f.json_safe(row),dict(links=total,violations=bad,max_excess=excess),time.process_time()-start


def read_log(directory,i):
    with gzip.open(directory/f"attempts/{i:05d}-1.json.gz") as stream:
        return json.load(stream)


def events(row):
    if row["offset"] is None:
        assert row["improvements"] is None
        return
    es = row["improvements"]
    assert isinstance(es,list) and row["event_source"]
    assert row["first_cpu"]==(es[0]["cpu"] if es else None)
    assert row["first_confirmed_cpu"]==(es[0].get("confirmed_cpu",es[0]["cpu"]) if es else None)
    assert all(0<=e["cpu"]<=row["budget"] and e["cost"]>=0 for e in es)
    assert all(u["cpu"]<=v["cpu"] and u["cost"]>v["cost"] for u,v in zip(es,es[1:]))
    if row["method"] in (f.vc.RC,*a.v11.CHANGES):
        assert row["feasible"]==bool(es) and row["cost"]==(es[-1]["cost"] if es else None)


def check_run(name,cases,unique,records,checks):
    directory = D/name
    jobs = json.loads((directory/"dispatch.json").read_bytes())["jobs"]
    main = name=="run"
    assert jobs==(f.dispatch(cases) if main else a.dispatch(cases))
    summary = json.loads((directory/"summary.json").read_bytes())
    assert summary["crashes"]==summary["failed"]==0
    rows = defaultdict(list)
    for row in lines(directory/"rows.jsonl"):
        rows[row["index"]].append(row)
    journal = lines(directory/"journal.jsonl")
    assert len(journal)==len(rows)==len(jobs)==summary["jobs"]
    assert sum(map(len,rows.values()))==summary["rows"]==(2385 if main else 846)
    old = {f.content_hash(job):i for i,job in enumerate(json.loads((OLD/"dispatch.json").read_bytes())["jobs"])}
    stats = Counter()
    samples = []
    for j in journal:
        i = j["index"]
        job = jobs[i]
        case = job["case"]
        assert j["sha"]==f.file_hash(directory/f"attempts/{i:05d}-1.json.gz")
        obj = read_log(directory,i)
        assert obj["ok"] and j["attempt"]==1 and obj["job"]==job
        assert rows[i]==[dict(r,index=i,attempt=1) for r in obj["rows"]]
        labels = f.labels(job) if main else [job["base"]]
        assert Counter((x["method"],x["c"]) for x in rows[i])==Counter((m,c) for m in labels for c in f.RATES)
        hist = obj["history"]
        if main and job["base"]!="Full-Proactive":
            checks.append(compare(read_log(OLD,old[f.content_hash(job)]),obj))
        calls = hist["verify_cpu_early_scenarios"]
        stats["calls"]+=len(calls)
        stats["diagnostics"]+=len(hist["diagnostic_cpu_early_scenarios"])
        if job["base"]==f.vc.RC:
            for k,(cpu,early,n) in enumerate(calls):
                if not early:
                    samples.append(dict(index=i,call=k,iid=case["iid"],group=case["group"],n=case["n"],
                                        offset=job["offset"],cpu=cpu,scenarios=n))
        if job["base"]=="A1":
            for t,r in zip(hist["a1"],hist["rounds"],strict=True):
                assert t["search_calls"]==0 and t["end_requests"]<=1
                assert t["end_calls"]+t["r1_calls"]==r["misses"]
                assert not t["r1_requests"] or t["end_feasible"]
                assert not t["end_requests"] or (t["estimate_updates"] and t.get("natural"))
                stats["rounds"]+=1
                stats.update({k:t[k] for k in ("search_calls","end_calls","end_requests","r1_calls","r1_requests","estimate_updates")})
                stats["natural"]+=int(t.get("natural",False))
        cursor = 0
        for x in rows[i]:
            assert set(f.COLUMNS)<=x.keys() and x["sha"]==case["sha"] and not x["failed"]
            events(x)
            assert all(x[k]>=0 for k in ("full_cpu","full_scenarios","early_cpu","full_verifications",
                                         "early_rejections","iterations","final_cpu","wall","cpu","cache_hits"))
            if x["shared_from_c"] is None:
                timer = f.Calls()
                timer.log = calls
                z = x.copy()
                timer.attach(z,cursor)
                assert z==x
                if x["method"].endswith("+R1") or case["group"].endswith("_large") and x["offset"] is None:
                    cursor += x["full_verifications"]+x["early_rejections"]
            stats["rows_checked"]+=1
            if not x["solution"]:
                assert x["deployment_id"] is None and not x["feasible"] and x["cost"] is None
                stats["empty"]+=1
                continue
            assert x["active"]+x["passive"]==x["n"] and x["replicas"]==x["n"]+x["extra"]
            assert x["final_verify_cpu"]>=0 and set(x["scenario_stats"])=={"task","node","link"}
            assert sum(s["count"] for s in x["scenario_stats"].values())==x["final_scenarios"]
            dep = obj["deployments"][x["deployment_id"]]
            assert f.content_hash(dep)==x["solution"]
            key = f.sha(f.encode([case["sha"],dep]))
            unique[key] = (key,case,dep)
            records.append((name,x,key))
            stats["deployments"]+=1
            if x["method"]=="Full-Proactive" and x["c"]==2.:
                stats["fp_active"]+=x["active"]
                stats["fp_tasks"]+=x["n"]
    if main:
        csv_out(D/"S9_calls.csv",samples)
    return dict(stats)


def main():
    cases,_ = locked()
    assert a.identity()==json.loads((D/"variants.json").read_bytes())
    unique,records,checks = {},[],[]
    stats = {name:check_run(name,cases,unique,records,checks) for name in ("run","ablation")}
    assert len(checks)==328 and checks==lines(D/"prefix.jsonl")
    required = {r["iid"]:forced(instance(r["path"],r["sha"])) for r in cases}
    csv_out(D/"S6_tasks.csv",[dict(iid=k,n=len(v),tasks=json.dumps(v)) for k,v in required.items()])
    actual = {}
    with f.mp.Pool(f.WORKERS) as pool:
        for key,metrics,links,cpu in pool.imap_unordered(replay,sorted(unique.values(),key=lambda t:-t[1]["n"])):
            actual[key] = metrics,links,cpu
    checks5,checks6 = [],[]
    for name,x,key in records:
        metrics,links,_ = actual[key]
        for field,value in metrics.items():
            assert f.encode(value)==f.encode(x[field]), (name,x["index"],x["method"],x["c"],field,value,x[field])
        desc = dict(run=name,**{k:x[k] for k in ("index","iid","method","offset","c","solution")})
        checks5.append(dict(desc,**links))
        if x["feasible"]:
            tasks = required[x["iid"]]
            modes = unique[key][2]["mode"]
            exceptions = [i for i in tasks if not modes.get(str(i),False)]
            checks6.append(dict(desc,required=len(tasks),exceptions=len(exceptions),tasks=json.dumps(exceptions)))
    csv_out(D/"S5_links.csv",checks5)
    csv_out(D/"S6_checks.csv",checks6)
    csv_out(D/"S6_exceptions.csv",[r for r in checks6 if r["exceptions"]],list(checks6[0]))
    stats.update(unique=len(unique),verified=len(records),offline_cpu=sum(x[2] for x in actual.values()),
                 links=sum(r["links"] for r in checks5),feasible_checked=len(checks6))
    f.save(D/"audit.json",stats)
    print(stats,flush=True)


if __name__=="__main__":
    main()
