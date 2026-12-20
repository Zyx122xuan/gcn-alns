"""Run from repository root via python -B -m results.k_dev.main."""
from scripts import run_formal as f
from pathlib import Path
import gzip
import json
import multiprocessing as mp
from unittest.mock import patch

D = Path("results/k_dev")
OLD = f.DEV / "run"


def locked():
    original = f.DEV/"lock.json"
    assert f.file_hash(original) == "a475491fec02e3838aeee1c340f215c22e28a9f7afc3ce804c7065e307b2c1de"
    obj = json.loads(original.read_bytes())
    obj["identity"] = f.code_id()
    assert obj == json.loads((D/"lock.json").read_bytes())
    with patch.object(f,"DEV",D):
        return f.locked(D/"lock.json")


def endpoint(x):
    return [x[k] for k in ("solution","feasible","cost","c_base","r_max",*f.PARTS)]


def compare(old, new):
    job = old["job"]
    assert job == new["job"] and new["ok"] and old["ok"]
    base = job["base"]
    a,b = [x["history"] for x in (old,new)]
    av,bv = old["rows"],new["rows"]
    assert [(x["method"],x["c"]) for x in av]==[(x["method"],x["c"]) for x in bv]
    stats = dict(base=base,iid=job["case"]["iid"],offset=job["offset"],equal=0,drift=0)
    def prefix(u,v,end1,end2):
        n = min(len(u),len(v))
        assert f.encode(u[:n])==f.encode(v[:n]), (base,"prefix",n)
        assert not (len(u)<len(v) and end1 or len(v)<len(u) and end2), "natural short side"
        return [n,len(u),len(v)]
    if base==f.vc.RC:
        def events(h):
            return [(r["k"],r["seed"],e["step"],e["cost"]) for r in h["rounds"] for e in r["events"]]
        stats["events"]=prefix(events(a),events(b),False,False)
        for r,s in zip(a["rounds"],b["rounds"]):
            assert (r["k"],r["seed"])==(s["k"],s["seed"])
            if r["completed"] and s["completed"]:
                assert all(r[k]==s[k] for k in ("iterations","hits","misses","feasible"))
                assert len(r["events"])==len(s["events"])
    elif base==f.vc.EXACT:
        for k in ("picks_cpu_eval_initial_objective_feasible_bestgen","generations","evaluations"):
            u,v = [[e[1:] for e in h[k]] for h in (a,b)]
            stats[k]=prefix(u,v,av[-1]["generation"]==60,bv[-1]["generation"]==60)
    elif job["offset"] is not None:
        u,v = [[(e["generation"],e["best_generation"],e["cost"],e["feasible"])
                for e in h["events"]] for h in (a,b)]
        stats["events"]=prefix(u,v,av[-1]["completed"],bv[-1]["completed"])
    for x,y in zip(av,bv,strict=True):
        same = f.encode(endpoint(x))==f.encode(endpoint(y))
        stats["equal" if same else "drift"]+=1
        if job["offset"] is None:
            assert same, (base,endpoint(x),endpoint(y))
        elif base==f.vc.RC:
            def state(x,h):
                return [(e["round"],e["step"],e["cost"]) for e in h["incumbents"] if e["cpu"]<=x["budget"]]
            if state(x,a)==state(y,b):
                assert same, (base,x["c"])
        elif base==f.vc.EXACT:
            if x["generation"]==y["generation"] and x["initial_evals"]==y["initial_evals"]:
                assert same, (base,x["c"])
        elif x["best_generation"]==y["best_generation"] and (
                x["method"]==base or "budget" not in (x["ra_reason"],y["ra_reason"])):
            assert same, (base,x["c"])
    return stats


def main():
    cases,identity = locked()
    jobs = f.dispatch(cases)
    assert len(jobs)==345
    indexes = {f.content_hash(j):i for i,j in enumerate(json.loads((OLD/"dispatch.json").read_bytes())["jobs"])}
    assert len(indexes)==328
    read = f.read_attempt
    def guard(path,job,attempt,exitcode):
        result = read(path,job,attempt,exitcode)
        if result["ok"] and job["base"]!="Full-Proactive":
            i = indexes[f.content_hash(job)]
            with gzip.open(OLD/f"attempts/{i:05d}-1.json.gz") as file:
                summary = compare(json.load(file),result)
            with (D/"prefix.jsonl").open("ab") as file:
                file.write(f.encode(summary)+b"\n")
        return result
    try:
        with patch.object(f,"read_attempt",guard):
            f.execute(jobs,D/"run",identity)
    except BaseException:
        for child in mp.active_children():
            child.terminate()
        raise

if __name__=="__main__":
    main()
