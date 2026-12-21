"""Development checks and incremental cost of A7. No formal panel access."""
import json
import csv
from statistics import mean,median
from collections import defaultdict
from results.k2_dev.main import f,D,K,locked
from results.k_dev.audit import csv_out,lines
from results.k_dev.estimate import TARGETS


def estimate():
    cases,_ = locked()
    jobs = json.loads((D/"ablation/dispatch.json").read_bytes())["jobs"]
    costs = defaultdict(list)
    for j in lines(D/"ablation/journal.jsonl"):
        job = jobs[j["index"]]
        if job["base"]=="A7":
            costs[job["case"]["group"]].append(j["job_cpu"])
    a7 = []
    for group,values in sorted(costs.items()):
        count,n = TARGETS[group]
        dev_n = mean(x["n"] for x in cases if x["group"]==group)
        assert len(values)==15 and "large" not in group
        a7.append(dict(group=group,dev_n=dev_n,target=n,jobs=len(values),cpu=sum(values),
                       projected_jobs=3*count,hours=mean(values)*3*count*n/dev_n/3600))
    assert len(a7)==3
    csv_out(D/"a7_hours.csv",a7)
    with (K/"hours.csv").open(encoding="utf8") as stream:
        ref = list(csv.DictReader(stream))
    table = []
    for label,row in zip(["main","large","ablation_main","ablation_large"],ref):
        part = dict(scope=label,jobs=int(row["jobs"]),cpu=float(row["cpu"]),
                    projected_jobs=int(row["projected_jobs"]),hours=float(row["hours"]))
        if label=="ablation_main":
            for key in ("jobs","cpu","projected_jobs","hours"):
                part[key]+=sum(x[key] for x in a7)
        part["wall80"] = part["hours"]/20.8
        table.append(part)
    table.append(dict(scope="total",**{k:sum(x[k] for x in table) for k in list(table[0])[1:]}))
    assert [x["projected_jobs"] for x in table]==[5355,450,5355,180,11340]
    csv_out(D/"hours.csv",table)
    print("Increment",sum(x["hours"] for x in a7),"updated",table[-1])


def by_sla(rows):
    def index(method):
        return {(x["iid"],x["offset"],x["c"]):x for x in rows
                if x["method"]==method and not x["group"].endswith("large")}
    rc,passive = index(f.vc.RC),index("A7")
    assert rc.keys()==passive.keys() and len(rc)==135
    table = []
    for c in f.RATES:
        for sla in ("all","tight","medium","loose"):
            keys = [k for k in sorted(rc) if k[2]==c and (sla=="all" or rc[k]["sla"]==sla)]
            assert len(keys)==(45 if sla=="all" else 15)
            out = dict(c=c,sla=sla,runs=len(keys))
            for name,group in [("rc",rc),("a7",passive)]:
                costs = [group[k]["cost"] for k in keys if group[k]["feasible"]]
                it = [group[k]["iterations"] for k in keys]
                out.update({name+"_feasible":len(costs),name+"_pct":100*len(costs)/len(keys),
                            name+"_median_cost":median(costs) if costs else None,
                            name+"_iterations":sum(it),name+"_median_iterations":median(it),
                            name+"_active":sum(group[k]["active"] or 0 for k in keys)})
            deltas = defaultdict(list)
            for k in keys:
                assert rc[k]["sha"]==passive[k]["sha"]
                if rc[k]["feasible"] and passive[k]["feasible"]:
                    deltas[k[0]].append(100*(rc[k]["cost"]-passive[k]["cost"])/passive[k]["cost"])
            out.update(pp_rc_minus_a7=out["rc_pct"]-out["a7_pct"],common_pairs=sum(map(len,deltas.values())),
                       common_cases=len(deltas),paired_cost_pct=mean(map(mean,deltas.values())) if deltas else None)
            table.append(out)
    csv_out(D/"sla.csv",table)


def r1(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[("large" if r["group"].endswith("large") else "main",r["method"],r["c"])].append(r)
    result = []
    for (panel,method,c),part in sorted(groups.items()):
        result.append(dict(panel=panel,method=method,c=c,runs=len(part),
                           with_trials=sum(bool(x["r1_calls"]) for x in part),
                           with_deletions=sum(bool(x["r1_removed"]) for x in part),
                           **{k:sum(x[k] for x in part) for k in ("r1_calls","r1_removed","r1_cpu")}))
    csv_out(D/"r1.csv",result)


if __name__=="__main__":
    rows = lines(D/"run/rows.jsonl")+lines(D/"ablation/rows.jsonl")
    assert len(rows)==1134
    by_sla(rows)
    r1(rows)
    estimate()
