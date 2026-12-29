"""Post-hoc descriptions of audited T1 histories. No decision or changes to search."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import gzip
import json
import statistics as stats
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from results.v3_dev.analyze_t1 import (BA, CAND, FLOOR, RA, OFFSETS, inputs, read_records,
                                        unique_object, require)


def load(directory):
    sets = inputs()
    path = directory / "panel.jsonl.gz"
    _, audit = read_records(path, directory / "audit.json", sets["full"])
    jobs = {}
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            x = json.loads(line, object_pairs_hook=unique_object)
            j = x["job"]
            key = j["method"], j["iid"], j["offset"]
            # Compact histories after reading. The BA round ends with its cheapest event.
            h = x.pop("history")
            if "rounds" in x:
                seed = x["rounds"][0]
                require(seed["mode"] == "ba_heft", "wrong round")
                x["start_ba"] = h[0][2] if seed["events"] else None
                x["end_ba"] = h[seed["events"]-1][2] if seed["events"] else None
            x.pop("deployments")
            x.pop("r1_history", None)
            jobs[key] = x
    return sets, jobs, audit["panel_sha256"]


def describe(ids, jobs):
    out = {}
    seeds = [(i,j) for i in sorted(ids) for j in OFFSETS]
    ba = {i:jobs[BA,i,OFFSETS[0]] for i in ids}
    out["ba_failed"] = sorted(i for i in ids if ba[i]["start_ba"] is None)
    out["ba_cpu_median_with_r1"] = stats.median(r["cpu"] for r in ba.values())
    out["methods"] = {}
    for m in (CAND, FLOOR, *RA):
        group = [jobs[m,i,j] for i,j in seeds]
        wins = [r["rows"][-1] for r in group if r["rows"][-1]["feasible"]]
        x = dict(jobs=len(group), feasible=len(wins),
                 search_cpu_median=stats.median(r["cpu"] for r in group),
                 seconds_to_winner_median=stats.median(r["found_cpu"] for r in wins),
                 no_active=sum(r["active"]==0 for r in wins),
                 active_tasks_median=stats.median(r["active"] for r in wins))
        if m in RA:
            x.update(free_r1_cpu_median=stats.median(r["r1_stats"][-1]["cpu"] for r in group),
                     timed_r1_completed=sum(r["r1_stats"][2]["complete"] for r in group),
                     evaluations_median=stats.median(r["evaluations"] for r in group))
        else:
            x.update(first_ba_exact_match=0, last_ba_exact_match=0, seed_feasible=0,
                     improved_on_ba_r1=0, retained_ba_r1=0, recovered_from_ba_failure=0)
            for r in group:
                b = ba[r["job"]["iid"]]
                w = r["rows"][-1]
                for pos, key in (("start_ba","first_ba_exact_match"), ("end_ba","last_ba_exact_match")):
                    x[key] += int(r[pos] == b[pos] and r[pos] is not None)
                if r["end_ba"] is not None:
                    x["seed_feasible"] += 1
                    x["retained_ba_r1"] += int(r["end_ba"] == w["solution"])
                if b["r1_rows"][-1]["feasible"]:
                    x["improved_on_ba_r1"] += int(w["feasible"] and
                                              w["cost"] < b["r1_rows"][-1]["cost"]-1e-9)
                elif w["feasible"]:
                    x["recovered_from_ba_failure"] += 1
        out["methods"][m] = x
    costs = defaultdict(list)
    for i,j in seeds:
        a,b = (jobs[m,i,j]["rows"][-1] for m in (CAND,FLOOR))
        if a["feasible"] and b["feasible"]:
            costs[i].append(100*(a["cost"]/b["cost"]-1))
    per_id = [stats.fmean(v) for v in costs.values()]
    out["vs_floor"] = dict(instances=len(per_id), median_pct=stats.median(per_id),
                           mean_pct=stats.fmean(per_id), cheaper=sum(x < -1e-9 for x in per_id),
                           costlier=sum(x > 1e-9 for x in per_id),
                           tied=sum(abs(x) <= 1e-9 for x in per_id))
    return out


def export(path, sets, jobs):
    """One row per paired offset. BA observations are repeated, never independent."""
    fields = {"v3": (CAND, "rows"), "v22": (FLOOR, "rows"),
              "f50_r1": (RA[0], "r1_rows"), "f150_r1": (RA[1], "r1_rows"),
              "f50_free": (RA[0], "bonus_row"), "f150_free": (RA[1], "bonus_row"),
              "ba_r1": (BA, "r1_rows")}
    with path.open("x", encoding="utf8", newline="") as f:
        writer = None
        for i, meta in sorted(sets["full"].items()):
            for o in OFFSETS:
                row = dict(iid=i, group=meta["group"], sla=meta["sla"], n=meta["n"],
                           decision=int(i in sets["decision"]), disjoint=int(i in sets["disjoint"]),
                           offset=o, cluster=meta["cluster"])
                for label, (m, key) in fields.items():
                    observation = jobs[m, i, OFFSETS[0] if m == BA else o][key]
                    x = observation if key == "bonus_row" else observation[-1]
                    row[label+"_ok"] = int(x["feasible"])
                    row[label+"_cost"] = x["cost"]
                    if label in ("v3", "v22"):
                        row[label+"_active"] = x.get("active")
                        row[label+"_found_cpu"] = x.get("found_cpu")
                        row[label+"_solution"] = x.get("solution")
                    elif label == "ba_r1":
                        row[label+"_solution"] = x.get("solution")
                    if label != "v3":
                        row["v3_vs_"+label+"_pct"] = (
                            100*(row["v3_cost"]-x["cost"])/x["cost"]
                            if row["v3_ok"] and x["feasible"] else None)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    sets, jobs, digest = load(a.directory)
    if a.csv:
        export(a.csv, sets, jobs)
    out = dict(panel_sha256=digest, post_hoc=True, c=2.,
               cohorts={k:describe(sets[k], jobs) for k in ("decision", "full")})
    with a.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
