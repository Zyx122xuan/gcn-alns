"""Paired fixed-deployment timing audit. Does not run a scheduling algorithm."""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
import multiprocessing as mp
import time
import t0_env as env
from t0_env import require, ROOT, HERE, recovery_ct as ct
from gcnalns.config import load_config
from gcnalns.core.fault_set import build_fault_set
from gcnalns.core.recovery import effective_budget, verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from results.v2_dev import panel_run as dev
from results.v23_dev.verify_v23 import restore, verify_final, unique_object

SOURCE = ROOT / "results/v23_dev/panel.jsonl.gz"
OLD = load_config(dev.V12_CONFIG)
NEW = ct.with_critical_times(OLD)
EPS = 1e-9
LABELS = ("F0", "F1", "F2", "F3")


def jobs():
    require(env.digest(SOURCE.read_bytes()) ==
            "488d970327b3570c8a5582c2a6c18f599cc7c90b7e3098d7aaf2fe155bdc7436", "input checksum")
    panel = {x["iid"]: x for x in dev.read_panel()}
    expected = {(iid, off) for iid in panel for off in (960, 961, 962)}
    out = []
    with gzip.open(SOURCE, "rt", encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line, object_pairs_hook=unique_object)
            j = r["job"]
            if j["method"] != "V2.2-floor":
                continue
            key = j["iid"], j["offset"]
            expected.remove(key)
            require(all(j[k]==v for k,v in panel[key[0]].items()) and j["rho"] is None, "metadata")
            x = r["rows"][-1]
            require(x["c"]==2 and x["feasible"], "missing c=2 deployment")
            out.append((j, x, r["deployments"][x["solution"]]))
    require(not expected and len(out)==720, "pair coverage")
    return sorted(out, key=lambda t:(t[0]["iid"], t[0]["offset"]))


def audit(job):
    j, row, payload = job
    sol = restore(payload)
    require(dev.deployment(sol)==row["solution"], "deployment hash")
    inst = load_instance(ROOT / j["path"], OLD)
    old = verify_final(inst, sol, OLD)
    require(all(abs(row[k]-v)<=EPS for k,v in old.items()), "old model mismatch")
    fac = get_factory(inst, NEW)
    b = compute_schedule(inst, sol, fac, NEW)
    require(abs(b.cmax-old["c_base"])<=EPS, "base changed")
    limit = effective_budget(inst, b.cmax)
    deadline = b.cmax+limit
    c = ct.Context(inst, sol, b, fac, NEW)
    counts = Counter()
    issues = []
    base_worst = {"link": b.cmax, "task": b.cmax}
    direct = {}
    def compare(a, bval, label):
        counts["fast_slow_checks"] += 1
        if not (a==bval or abs(a-bval)<=EPS):
            counts["fast_slow_mismatches"] += 1
            if len(issues)<3:
                issues.append([str(label), a, bval])
    for f in build_fault_set(inst, sol, b):
        if f.kind == "node":
            continue
        s = ct.simulate(c, f, ct.replay)
        compare(ct.simulate(c, f), s, f.label())
        direct[f.label()] = s
        base_worst[f.kind] = max(base_worst[f.kind], s)
        counts[f.kind+"_objects"] += 1
    # Only node timing varies across F0-F3, all use the new recovery semantics.
    starts = set(b.start.values())
    witness = None
    gap = -math.inf
    node_worst = dict.fromkeys(LABELS, b.cmax)
    for k in sorted(c.hosted):
        finish = {b.finish[i,k] for i in c.hosted[k]}
        first = min(c.starts[k])
        last = max(finish)
        grid = finish | {s for s in starts if s<=last+EPS}
        extra = {last*q/100 for q in range(101)}
        # Probe either side of true event boundaries, plus one midpoint per interval.
        ordered = sorted(grid | {0.0, last})
        for x,y in zip(ordered, ordered[1:]):
            if y>x:
                delta = min((y-x)/4, max(1e-7, max(abs(x),abs(y))*1e-10))
                extra.update((x+delta, (x+y)/2, y-delta))
        fast = {t:ct.replay_fast(c,t,node=k) for t in sorted(grid | extra)}
        slow = {t:ct.replay(c,t,node=k) for t in sorted(grid)}
        for t,end in slow.items():
            compare(fast[t],end,(k,t))
        counts["nodes"] += 1
        counts["F1_points"] += len(finish)
        counts["F2_points"] += len(grid)
        counts["F3_points"] += len(fast)
        ends = [slow[first], max(slow[t] for t in finish), max(slow.values()), max(fast.values())]
        # Check the API used in the package as well as replaying individual times.
        require(max(fast[t] for t in grid)==ct.simulate_all_times(c,k), "API grid")
        direct[f"node(n{k})"] = ends[1]
        for key,val in zip(LABELS,ends):
            node_worst[key] = max(node_worst[key],val)
        if ends[2]>ends[1]+EPS:
            counts["node_F2_worse"] += 1
            inside = max(v for t,v in slow.items() if t>=first)
            counts["node_F2_worse_from_first"] += int(inside>ends[1]+EPS)
            counts["node_F2_cross"] += int(ends[1]<=deadline+EPS<ends[2])
            if ends[2]-ends[1]>gap:
                gap = ends[2]-ends[1]
                witness = dict(node=k, first=first, last=last,
                               f1_time=max(sorted(finish),key=slow.get), f1=ends[1],
                               f2_time=max(slow,key=slow.get), f2=ends[2],
                               worst_from_first=inside)
        counts["node_F3_worse"] += int(ends[3]>ends[2]+EPS)
    result = verify(inst, sol, fac, NEW, b)
    require(set(direct)==set(result.per_fault_cmax), "fault objects differ")
    for key,val in direct.items():
        compare(result.per_fault_cmax[key],val,"API "+key)
    worst = {key:max(val,*base_worst.values()) for key,val in node_worst.items()}
    ok = {key:val<=deadline+EPS for key,val in worst.items()}
    counts["F1_api_decision_differences"] += int(ok["F1"]!=bool(result.feasible))
    return dict(iid=j["iid"], offset=j["offset"], group=j["group"], sla=j["sla"],
                deployment=row["solution"], c_base=b.cmax, R_eff=limit, old_R_max=old["r_max"],
                deadline=inst.deadline, max_allowed=deadline, task_link=base_worst,
                node_cmax=node_worst, worst_cmax=worst, ok=ok, counts=counts, issues=issues,
                witness=witness)


def summarize(rows):
    totals = Counter()
    for r in rows:
        totals.update(r["counts"])
    summarize_group = lambda group: {k:sum(x["ok"][k] for x in group) for k in LABELS}
    groups = {}
    for field in ("group", "sla", "offset"):
        for name in sorted(set(x[field] for x in rows)):
            subset = [x for x in rows if x[field]==name]
            groups[str(name)] = dict(n=len(subset),passed=summarize_group(subset))
    diffs = {}
    for a,b in (("F0","F1"),("F1","F2"),("F2","F3")):
        diffs[a+"_"+b] = dict(lost=sum(x["ok"][a] and not x["ok"][b] for x in rows),
                               gained=sum(x["ok"][b] and not x["ok"][a] for x in rows),
                               worse=sum(x["worst_cmax"][b]>x["worst_cmax"][a]+EPS for x in rows))
    return dict(jobs=len(rows), instances=len(set(x["iid"] for x in rows)),
                unique_placements_by_instance=len(set((x["iid"],x["deployment"]) for x in rows)),
                old_checked=len(rows), passed=summarize_group(rows), groups=groups, changes=diffs,
                with_worse_node=sum(x["witness"] is not None for x in rows),
                with_crossing_node=sum(x["counts"].get("node_F2_cross",0)>0 for x in rows),
                with_worse_node_from_first=sum(x["counts"].get("node_F2_worse_from_first",0)>0 for x in rows),
                checks=dict(sorted(totals.items())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=16)
    args = parser.parse_args()
    started = time.monotonic()
    cases = jobs()
    rows = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(audit,cases),1):
            rows.append(r)
            if n%80==0:
                print(n, "records", round(time.monotonic()-started,1), "seconds",flush=True)
    rows.sort(key=lambda x:(x["iid"],x["offset"]))
    summary = summarize(rows)
    env.save("timing.json", summary)
    with (HERE / "timing_rows.jsonl").open("w",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n")
    print(json.dumps(summary,ensure_ascii=False))


if __name__=="__main__":
    main()
