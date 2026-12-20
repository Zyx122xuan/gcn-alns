"""Development timings only. One job counted once across methods/labels/cutoffs."""
from results.k_dev.audit import D,lines,csv_out,locked,f
from collections import defaultdict
from statistics import mean,median
import json

TARGETS = dict(zip(f.GROUPS,[(135,51.),(60,99.4),(60,100.),(15,993.),(15,500.)]))


def estimate():
    cases,_ = locked()
    table,details = [],[]
    for run in ("run","ablation"):
        folder = D/run
        jobs = json.loads((folder/"dispatch.json").read_bytes())["jobs"]
        by = defaultdict(list)
        for entry in lines(folder/"journal.jsonl"):
            job = jobs[entry["index"]]
            by[job["case"]["group"],job["base"]].append(entry["job_cpu"])
        for (group,method),cpu in sorted(by.items()):
            n,target = TARGETS[group]
            dev = [r["n"] for r in cases if r["group"]==group]
            repeats = 1 if method in f.CONSTRUCT else 3
            assert len(cpu)==len(dev)*repeats
            hours = mean(cpu)*n*repeats*target/mean(dev)/3600
            details.append(dict(run=run,panel="large" if group.endswith("large") else "main",
                                group=group,method=method,jobs=len(cpu),cpu=sum(cpu),n=mean(dev),target=target,
                                projected_jobs=n*repeats,hours=hours))
        for panel in ("main","large"):
            part = [r for r in details if r["run"]==run and r["panel"]==panel]
            hours = sum(r["hours"] for r in part)
            table.append(dict(run=run,panel=panel,jobs=sum(r["jobs"] for r in part),
                              cpu=sum(r["cpu"] for r in part),projected_jobs=sum(r["projected_jobs"] for r in part),
                              hours=hours,wall80=hours/20.8))
    table.append(dict(run="all",panel="all",**{k:sum(r[k] for r in table) for k in table[0]
                                              if k not in ("run","panel")}))
    assert [r["projected_jobs"] for r in table]==[5355,450,4590,180,10575]
    csv_out(D/"hours.csv",table)
    csv_out(D/"methods.csv",details)
    return table


def sanity():
    groups = defaultdict(list)
    for row in lines(D/"ablation/rows.jsonl"):
        groups["large" if row["group"].endswith("large") else "main",row["method"],row["c"]].append(row)
    result = []
    for (panel,method,c),rows in sorted(groups.items()):
        costs = [r["cost"] for r in rows if r["feasible"]]
        result.append(dict(panel=panel,method=method,c=c,n=len(rows),feasible=len(costs),rate=len(costs)/len(rows),
                           median_cost=median(costs) if costs else None,
                           **{k:sum(x[k] for x in rows) for k in ("iterations","full_verifications","early_rejections")}))
    csv_out(D/"sanity.csv",result)
    return result


if __name__=="__main__":
    print(estimate())
    print(sanity())
