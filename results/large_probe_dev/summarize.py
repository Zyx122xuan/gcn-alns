"""Summarize completed development records only, without running a scheduler."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

OUT = Path("results/large_probe_dev")
RC, EXACT, RA = METHODS = ("RC-ALNS-B", "RA-MOMA-exact", "Reactive-Only+RA")
CONSTRUCT = ("HEFT", "PEFT", "Reactive-Only", "Critical-Path Backup",
             "Criticality-Based Hybrid", "Reliability-Aware", "RECR-D", "HFWPF")
GROUPS = ("synthetic", "real")
RATES = (0.1, 0.5, 2.0)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    with Path(p).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT/name).open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for x in rows for k in x)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def checked():
    meta = json.loads((OUT/"execution.json").read_bytes())
    assert meta["jobs"] == 18 and not meta["errors"] and meta["workers"] == 26
    assert meta["panel_sha"] == sha(OUT/"panel.csv") and meta["script_sha"] == sha(OUT/"probe.py")
    cases = {e["iid"]:e for e in read(OUT/"panel.csv")}
    assert Counter((e["source"],e["sla"]) for e in cases.values()) == {
        (g,s):1 for g in GROUPS for s in ("tight","medium","loose")}
    for e in cases.values():
        p = Path(e["path"])
        assert p.parent in (OUT/"inputs", Path("data/instances/large")) and sha(p) == e["sha"]
    jobs = [json.loads(line) for line in (OUT/"journal.jsonl").read_text().splitlines()]
    assert len(jobs) == 18 and {(j["iid"],j["method"]) for j in jobs} == {
        (i,m) for i in cases for m in METHODS}
    jobs.sort(key=lambda j:(list(cases).index(j["iid"]), METHODS.index(j["method"])))
    runs, calls = [], []
    for j in jobs:
        e = cases[j["iid"]]
        m = j["method"]
        assert j["offset"] == 400 and j["rep"] == 0 and int(e["tasks"]) == j["tasks"]
        assert [r["c"] for r in j["rows"]] == list(RATES)
        info = {k:j[k] for k in ("source","workflow","sla","iid","tasks","method","rep","offset")}
        for n,x in enumerate(j["calls"], 1):
            assert x["faults"] == x["task"] + x["node"] + x["link"] > 0
            assert x["cpu"] >= 0 and x["wall"] > 0
            calls.append(dict(info, seq=n, **x))
        internal = [x for x in j["calls"] if x["stage"] != "final"]
        finals = [x for x in j["calls"] if x["stage"] == "final"]
        assert len(finals) == (1 if m == RA else sum(r["solution"] is not None for r in j["rows"]))
        if m == RA:
            assert len({r["solution"] for r in j["rows"]}) == 1
            assert len(internal) == j["rows"][0]["full_verifications"]
        else:
            assert [r["full_verifications"] for r in j["rows"]] == sorted(r["full_verifications"] for r in j["rows"])
            assert j["rows"][-1]["full_verifications"] <= len(internal)
        if m == EXACT:
            assert len(internal) == j["evaluations"][-1][2] if j["evaluations"] else not internal
        idx = 0
        for r in j["rows"]:
            assert not r["feasible"] or (r["solution"] and r["cost"] is not None)
            lim = r["budget"]
            if m != RA:
                assert lim == round(r["c"] * j["tasks"],9)
            if m == EXACT:
                gen = max([g for t,g,_ in j["generations"] if t<=lim],default=-1)
                assert gen == r["generation"] and (gen>=0) == r["initial_complete"]
                assert r["initial_evals"] == min(50,sum(t<=lim for t,_,_ in j["evaluations"]))
            if m == RC:
                events = [(ev["cost"],a["k"]) for a in j["rounds"] for ev in a["events"] if ev["cpu"]<=lim]
                assert (r["cost"], r["best_round"]) == min(events,default=(None,None))
            f = None
            if r["solution"]:
                f = finals[idx]
                idx += int(m != RA)
            runs.append(dict(info, **r, overrun=None if lim is None else max(0.,r["cpu"]-lim),
                             final_faults=f["faults"] if f else None,
                             final_verify_cpu=f["cpu"] if f else None))
    return meta, cases, jobs, runs, calls


def verifications(calls):
    stats = []
    for g in ("all", *GROUPS):
        for method in ("all", *METHODS):
            for stage in ("internal", "final", "all"):
                xs = [x for x in calls if g in ("all",x["source"]) and method in ("all",x["method"])
                      and (stage=="all" or (stage=="final") == (x["stage"]=="final"))]
                if not xs:
                    continue
                row = dict(source=g,method=method,stage=stage,n=len(xs))
                for k in ("cpu","wall","faults"):
                    data = [x[k] for x in xs]
                    row.update({k+"_min":min(data), k+"_median":median(data), k+"_max":max(data)})
                stats.append(row)
    return stats


def historical():
    # Only the prior medium60 development construction records and DAG edge counts.
    v2 = Path("results/budget_v2_dev/runs.csv")
    v5 = Path("results/real_v1/v5/medium60/inputs.json")
    assert sha(v2) == "0966f6d4e96ae1a21d7b5a776a3e68bb95117df7d81bc12b015f331976801d1b"
    assert sha(v5) == "1c2be7a95e749ff4a5d66da01717c09fe6180c1ae8b0d1c5f4946d3eef9b264b"
    tmp = {}
    for r in json.loads(v5.read_bytes())["entries"]:
        path = v5.parent/"instances"/(r["iid"]+".json")
        assert r["iid"].startswith("v5_") and path.parent == v5.parent/"instances" and sha(path)==r["sha"]
        obj = json.loads(path.read_bytes())
        assert obj["meta"]["role"]=="train" and len(obj["nodes"])==150
        tmp[r["iid"]] = len(obj["edges"])
    old = [x for x in read(v2) if x["group"]=="medium60" and not x["rep"] and not x["c"]]
    prior = {}
    for name in CONSTRUCT:
        xs = [x for x in old if x["method"] == name+"+RA"]
        assert len(xs) == len(tmp) == 60 and {x["iid"] for x in xs} == set(tmp)
        prior[name+"+RA"] = {k:mean(float(x[k]) for x in xs) for k in ("ra_calls","search_cpu")}
    return prior,mean(tmp.values())


def estimate(cases, jobs):
    prior,edges = historical()
    # Estimate the extra OCT loop from edge count * squared node count.
    oct_unit = (prior["PEFT+RA"]["search_cpu"] - prior[RA]["search_cpu"]) / (edges * 150**2)
    estimates = []
    for g in GROUPS:
        subset = [j for j in jobs if j["source"]==g]
        for m in METHODS:
            data = [j for j in subset if j["method"]==m]
            estimates.append(dict(source=g,method=m,basis="probe",cpu_each=mean(j["job_cpu"] for j in data),
                                  nominal=mean(j["rows"][-1]["budget"] or 0 for j in data),
                                  method_cpu=mean(j["rows"][-1]["cpu"] for j in data),
                                  final_cpu=mean(sum(r["final_cpu"] for r in
                                      (j["rows"][:1] if m==RA else j["rows"])) for j in data)))
        reactive = [j for j in subset if j["method"]==RA]
        verify_times = [x["cpu"] for j in reactive for x in j["calls"] if x["stage"]=="repair"]
        v = mean(verify_times)
        final = mean(j["rows"][0]["final_cpu"] for j in reactive)
        other = mean(j["job_cpu"] for j in reactive) - sum(verify_times)/3 - final
        assert other >= -0.1
        e = mean(int(cases[j["iid"]]["edges"]) for j in reactive)
        for m,values in prior.items():
            if m==RA:
                continue
            oct_cpu = oct_unit * e * 500**2 if m=="PEFT+RA" else 0.
            repair = v * values["ra_calls"]
            estimates.append(dict(source=g,method=m,basis="medium60_proxy",cpu_each=other+oct_cpu+repair+final,
                                  mean_calls=values["ra_calls"],verify_cpu=v,repair_proxy=repair,
                                  oct_proxy=oct_cpu,other_cpu=other,final_cpu=final))
    totals = []
    for repeats in (3,1):
        for factor in (1.,0.5,2.):
            hours = Counter()
            for x in estimates:
                m = x["method"]
                copies = 15 * (3 if m in (RC,EXACT) else repeats)
                cost = x["cpu_each"] + (factor-1)*x.get("repair_proxy",0.)
                key = "search" if m in (RC,EXACT) else ("reactive" if m==RA else "other7")
                hours[key] += cost * copies / 3600
            total = sum(hours.values())
            totals.append(dict(construction_repeats=repeats,repair_factor=factor,
                               jobs=180+30*8*repeats,**hours,cpu_h=total,
                               ideal_wall_h=total/26,wall80_h=total/(26*.80)))
    return estimates,totals


def main():
    meta, cases, jobs, runs, calls = checked()
    stats = verifications(calls)
    estimates, totals = estimate(cases,jobs)
    write("runs.csv",runs)
    write("verification_calls.csv",calls)
    write("verification_summary.csv",stats)
    write("estimate_methods.csv",estimates)
    write("estimate.csv",totals)
    print(len(jobs),len(runs),len(calls),meta["wall"])
    print(totals)


if __name__ == "__main__":
    main()
