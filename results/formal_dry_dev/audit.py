"""Check the retained development run without rescheduling or re-evaluating."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts import run_formal as r

D = r.DEV
RUN = D/"run"


def csv_rows(path):
    with open(path,encoding="utf8") as f:
        return list(csv.DictReader(f))


def lines(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def verify_job(job, obj, rows):
    assert job==obj["job"] and obj["ok"] and obj["attempt"]==1
    entry,base = job["case"],job["base"]
    assert len(rows)==len(obj["rows"])
    assert Counter((x["method"],x["c"]) for x in rows)==Counter(
        (label,c) for label in r.labels(job) for c in r.RATES)
    hist = obj["history"]
    if base==r.vc.RC:
        assert hist["ticks"]==entry["n"]*20 and hist["changes"][0][0]==1
        assert hist["all_full"]+hist["all_early"]==sum(v["misses"] for v in hist["rounds"])
        assert all(a["cost"]>b["cost"] for a,b in zip(hist["incumbents"],hist["incumbents"][1:]))
    for x,y in zip(rows,obj["rows"]):
        assert x==dict(y,index=x["index"],attempt=1)
        assert set(r.COLUMNS)<=x.keys() and not x["failed"]
        assert all(x[k]==entry[k] for k in ("group","iid","sha","n","workflow","sla"))
        assert x["offset"]==job["offset"] and type(x["feasible"]) is bool
        assert all(x[k]>=0 for k in ("iterations","cpu","wall","full_verifications",
                    "early_rejections","cache_hits","final_cpu","final_wall"))
        if x["offset"] is None:
            assert x["paired_offsets"]==list(r.OFFSETS) and x["budget"] is None
            assert x["shared_from_c"]==(None if x["c"]==0.1 else 0.1)
        else:
            assert x["paired_offsets"]==[x["offset"]] and x["rep"]==x["offset"]-200
            assert x["budget"]==round(x["n"]*x["c"],9)
            assert x["search_cpu"]>=0 and x["search_wall"]>=0 and x["search_overrun"]>=0
        if x["solution"] is None:
            assert not x["feasible"] and x["cost"] is None and base in (r.vc.RC,r.vc.EXACT)
        else:
            assert all(x[k] is not None for k in (*r.PARTS,"cost","r_max","c_base"))
            assert x["solution"]==r.content_hash(obj["deployments"][x["solution"]])
        if base==r.vc.EXACT:
            assert x["generation"]>=-1 and x["initial_complete"]==(x["generation"]>=0)
            assert x["initial_evals"]==min(50,sum(e[0]<=x["budget"] for e in hist["evaluations"]))
            assert x["initial_evals"] or (x["solution"] is None and not x["feasible"])
            assert x["early_rejections"]==0
        if base==r.vc.RC:
            best=next((v for v in reversed(hist["incumbents"]) if v["cpu"]<=x["budget"]),None)
            assert x["cost"]==(best["cost"] if best else None)
            assert x["full_verifications"]<=hist["all_full"]
            assert x["early_rejections"]<=hist["all_early"]
        if "+RA" in x["method"]:
            assert x["ra_calls"]>=1 and x["ra_reason"] and x["ra_cpu"]>=0 and x["ra_wall"]>=0
            if base in r.ra_repair.EVOLUTIONARY:
                extra=x["search_cpu"]>=x["budget"]
                assert extra==x["extra_granted"]
                assert x["ra_limit"]==(1. if extra else x["budget"]-x["search_cpu"])
                assert x["extra_ra_cpu"]==(x["ra_cpu"] if extra else 0.)
        if x["method"].endswith("+R1"):
            assert x["r1_calls"]>=x["r1_removed"]>=0 and x["r1_cpu"]>=0 and x["r1_wall"]>=0
    if job["offset"] is None:
        for m in r.labels(job):
            assert len({(v["solution"],v["feasible"],v["cost"]) for v in rows if v["method"]==m})==1


def compare(rows):
    old=csv_rows("results/v11_search_dev/runs.csv")
    methods=(r.vc.RC,r.vc.EXACT,r.vc.RA)
    lookup={(x["iid"],x["method"],int(x["offset"]),float(x["c"])):x for x in old}
    assert len(lookup)==6480
    def matches(pairs):
        return dict(pairs=len(pairs),
            deployment=sum(a["solution"]==(b["solution"] or None) for a,b in pairs),
            feasible=sum(a["feasible"]==(b["feasible"]=="True") for a,b in pairs),
            cost_pairs=sum(a["cost"] is not None and bool(b["cost"]) for a,b in pairs),
            cost=sum(a["cost"] is not None and bool(b["cost"]) and
                     float(a["cost"]).hex()==float(b["cost"]).hex() for a,b in pairs))
    result={}
    for m in methods:
        sub=[x for x in rows if x["method"]==m and not x["group"].endswith("_large")]
        pairs=[]
        for a in sub:
            for offset in a["paired_offsets"]:
                b=lookup.get((a["iid"],m,offset,a["c"]))
                if b is not None:
                    pairs.append((a,b))
        result[m]=matches(pairs)
        if m==r.vc.RA:
            result["deterministic_extra"]=matches([(a,lookup[a["iid"],m,offset,a["c"]])
                                                    for a in sub for offset in (300,301,302)])
    result["G_offsets"]=sorted({int(b["offset"]) for b in old})
    return result


def main():
    cases,identity=r.locked(D/"lock.json")
    jobs=r.dispatch(cases)
    dispatch=json.loads((RUN/"dispatch.json").read_bytes())
    assert dispatch["jobs"]==jobs and dispatch["identity"]==identity and dispatch["workers"]==26
    summary=json.loads((RUN/"summary.json").read_bytes())
    journal=lines(RUN/"journal.jsonl")
    table=lines(RUN/"rows.jsonl")
    assert len(jobs)==len(journal)==summary["jobs"]==328 and summary["crashes"]==summary["failed"]==0
    assert len(table)==summary["rows"]==2244
    assert len({(x["iid"],x["method"],x["offset"],x["c"]) for x in table})==2244
    by=defaultdict(list)
    counts=defaultdict(Counter)
    for x in table:
        by[x["index"]].append(x)
        counts[x["iid"]][x["method"]]+=1
    for e in cases:
        large=e["group"].endswith("_large")
        assert len(counts[e["iid"]])==(10 if large else 32)
        assert sum(counts[e["iid"]].values())==(42 if large else 144)
    groups=defaultdict(Counter)
    for a in sorted(journal,key=lambda x:x["index"]):
        i=a["index"]
        path=RUN/"attempts"/f"{i:05d}-1.json.gz"
        assert a["ok"] and a["exitcode"]==0 and r.file_hash(path)==a["sha"]
        with gzip.open(path,"rb") as stream:
            obj=json.load(stream)
        verify_job(jobs[i],obj,by[i])
        counts_g=groups[jobs[i]["case"]["group"]]
        counts_g.update(jobs=1,rows=len(by[i]),cpu=obj["job_cpu"],method_cpu=obj["method_cpu"])
    # Use the actual rehearsal sizes. One copy of the development per-job
    # mean for each construction, three for search, all variants incremental.
    for m in csv_rows("results/prereg_draft_v3/methods.csv"):
        if m["panel"] not in ("main","large"):
            continue
        group=m["source"]
        copies=int(m["copies"])
        if m["panel"]=="large":
            group+="_large"
            copies//=15
        else:
            copies=copies*5//(135 if group=="small" else 60)
        groups[group].update(v3= copies*float(m["seconds"]),dev=copies*float(m["dev_seconds"]))
    summary.update(comparison=compare(table),groups=groups,
        v3=sum(x["v3"] for x in groups.values()),dev=sum(x["dev"] for x in groups.values()),
        method_cpu=sum(x["method_cpu"] for x in groups.values()),
        verified=len(table),with_deployment=sum(x["solution"] is not None for x in table),
        extra_grants=sum(bool(x["extra_granted"]) for x in table if x["method"].endswith("+RA")),
        empty_exact=sum(x["method"]==r.vc.EXACT and x["initial_evals"]==0 for x in table),
        rc_full=sum(x["full_verifications"] for x in table if x["method"]==r.vc.RC and x["c"]==2),
        rc_early=sum(x["early_rejections"] for x in table if x["method"]==r.vc.RC and x["c"]==2))
    print(json.dumps(summary,indent=2))
    (D/"audit.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
