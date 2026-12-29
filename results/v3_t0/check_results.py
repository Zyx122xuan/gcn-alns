"""Check T0 result files against each other; export a compact one-row-per-deployment CSV."""
from collections import Counter
import csv
import io
import json
from pathlib import Path
from t0_env import HERE, ROOT, ZIP_SHA, REC, OVERLAY, digest, require, save
from time_audit import summarize, jobs, LABELS


def read(file):
    return json.loads((HERE / file).read_bytes())


def check():
    rows=[json.loads(line) for line in (HERE/"timing_rows.jsonl").read_bytes().splitlines()]
    totals=read("timing.json")
    require(totals==summarize(rows),"timing summary")
    require([(r["iid"],r["offset"],r["deployment"]) for r in rows]==
            [(j["iid"],j["offset"],x["solution"]) for j,x,_ in jobs()],"source coverage")
    flips=read("flips.json")
    flipped={(x["iid"],x["offset"]):x for x in flips["cases"]}
    require(set(flipped)=={(r["iid"],r["offset"]) for r in rows if r["ok"]["F1"] and not r["ok"]["F2"]},
            "flip IDs")
    require(all(all(abs(q["end"]-q["oracle"])<=1e-9 for q in r["probes"])
                for r in flipped.values()),"reference discrepancy")
    for r in rows:
        require(not r["issues"] and not r["counts"].get("fast_slow_mismatches",0)
                and not r["counts"].get("F1_api_decision_differences",0),"replay mismatch")
        for k in LABELS:
            bound=min(r["deadline"],r["max_allowed"])
            require((r["worst_cmax"][k]<=bound+1e-9)==r["ok"][k],"SLA")
    out=io.StringIO()
    writer=csv.writer(out,lineterminator="\n")
    writer.writerow(["iid","offset","group","sla","solution","C0","D","effective_completion_limit",
                     "old_R_max",*[f"{k}_R_max" for k in LABELS],*[f"{k}_pass" for k in LABELS],
                     "flip_node","flip_time_left","flip_excess","flip_interior_confirmed"])
    for r in rows:
        a=flipped.get((r["iid"],r["offset"]),{})
        writer.writerow([r[key] for key in ("iid","offset","group","sla","deployment","c_base",
                                            "deadline","max_allowed","old_R_max")]
                        +[r["worst_cmax"][k]-r["c_base"] for k in LABELS]
                        +[int(r["ok"][k]) for k in LABELS]
                        +[a.get(k) for k in ("node","peak_time","over","interior_miss")])
    (HERE/"deployments.csv").write_bytes(out.getvalue().encode("utf-8-sig"))
    reg=read("regressions.json")
    require(not reg["changed_existing"] and len(reg["added"])==10
            and set(reg["added"].values())=={"passed"},"test suite")
    require(not read("counterexample.json")["F2_pass"] and read("counterexample.json")["F1_pass"],
            "micro example")
    require(read("operators.json")["package_sha256"]==ZIP_SHA,"operator version")
    require(read("links.json")["archived"]["archive_sha256"]==digest(
        (ROOT/"results/v23_dev/panel.jsonl.gz").read_bytes()),"link version")
    require(not read("reference.json")["mismatch_counts"],"fixed reference mismatch")
    categories=Counter()
    for r in rows:
        t=r["max_allowed"]+1e-9
        failures=[name for name,end in r["task_link"].items() if end>t]
        if r["node_cmax"]["F1"]>t:
            failures.append("node")
        categories["+".join(failures) or "pass"]+=1
    inputs={name:digest((ROOT/name).read_bytes()) for name in
            ("results/v11_search_dev/panel.csv","results/v23_dev/panel.jsonl.gz",
             "config/frozen/rc_alns_v12_r3.yaml","config/dev/rc_alns_v2.yaml",
             "src/gcnalns/core/fault_set.py","src/gcnalns/reproductions/ra_moma_faithful.py")}
    inputs[REC+" (LF)"]=digest((ROOT/REC).read_bytes().replace(b"\r\n",b"\n"))
    inputs[REC+" (overlay)"]=digest((OVERLAY/REC).read_bytes())
    save("checks.json",dict(source_files_sha256=inputs,package_sha256=ZIP_SHA,
                            verified_rows=len(rows),F1_by_failure=categories,flip_probes=flips["probes"],
                            regression_counts={k:Counter(reg[k]["cases"].values())
                                               for k in ("old","overlay")}))
    print("Artifacts agree. This is an integrity check, not approval for T1.",totals["passed"],categories)


if __name__=="__main__":
    check()
