"""Apply Task U's rule unchanged to fast evaluations and archived BA-HEFT prices."""
import csv
import io
import json
from pathlib import Path
from statistics import fmean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from results.f43_dev.ramoma_fast import run as pilot
from results.f43_dev.baseline_pilot import analyze as original
from gcnalns.utils.provenance import file_hash

METHODS = (*original.RA, *original.ARMS)


def read():
    pilot.task_u_plan()  # verify the pinned U manifest and audit before using the denominators
    old, _, previous = original.read()
    assert previous["plan_sha256"] == pilot.TASK_U_MANIFEST_SHA256
    ref = [r for r in old if r["method"] == original.BEST]
    assert len(ref) == len({r["iid"] for r in ref}) == 30
    assert all(r["slow_feasible"] and r["cost"] == r["nominal_cost"] > 0 for r in ref)
    prior = {(r["iid"], r["method"], r["seed"]): r for r in old if r["method"] in METHODS}
    plan = json.loads(pilot.MANIFEST.read_bytes())
    audit = json.loads((HERE / "audit.json").read_bytes())
    assert audit["plan_sha256"] == file_hash(pilot.MANIFEST)
    assert audit["search_fast"] and not audit["audit_fast"] and not audit["feasibility_only"]
    assert len(audit["rows"]) == 240 and audit["jobs"] == 120
    assert all(file_hash(HERE / "raw" / name) == sha for name, sha in audit["raw_sha256"].items())
    rows, control = [], []
    for record in audit["rows"]:
        r = record.copy()
        r.update(r.pop("ra"))
        j = r["job"]
        assert r["fast"] and r["external_retry"] == "file"
        old_row = prior.pop((r["iid"], r["method"], r["seed"]))
        assert old_row["job"] == r["task_u_index"] == plan["task_u_indices"][j]
        assert all(old_row[k] == r[k] for k in ("size", "sla", "n", "D", "W", "limit",
                                              "pop_size", "intensify_size"))
        r.update(raw=f"raw/{j:03d}.json.gz", old_generation=old_row["generation"],
                 old_eval_mean_cpu_s=old_row["eval_mean_cpu_s"], old_cost=old_row["cost"],
                 old_evaluations=old_row["evaluations"])
        rows.append(r)
        control.append(old_row)
    assert not prior
    return control, rows, ref, audit


def compare(control, rows):
    for size in ("all", *original.SIZES):
        for tier in ("all", *original.TIERS):
            for method in METHODS:
                def subset(records):
                    return [r for r in records if r["method"] == method and
                            size in ("all", r["size"]) and tier in ("all", r["sla"])]
                old, new = subset(control), subset(rows)
                assert len(old) == len(new) > 0
                before, after = original.diagnostics(old), original.diagnostics(new)
                row = dict(size=size, sla=tier, method=method, external_retry="file",
                           runs=len(new), old_mean_generations=fmean(r["generation"] for r in old),
                           mean_generations=fmean(r["generation"] for r in new),
                           old_ms_per_evaluation=1000 * before["eval_mean_cpu_s"],
                           ms_per_evaluation=1000 * after["eval_mean_cpu_s"])
                row["generation_factor"] = (row["mean_generations"] / row["old_mean_generations"]
                                            if row["old_mean_generations"] else None)
                row["evaluation_speedup"] = row["old_ms_per_evaluation"] / row["ms_per_evaluation"]
                for prefix, group, diag in (("old_", old, before), ("", new, after)):
                    combined = dict(original.summarize(group), **diag)
                    row.update({prefix+k: v for k, v in combined.items() if k not in ("runs", "iterations")})
                yield row


def save(name, data):
    path = HERE / name
    if path.exists():
        assert path.read_text(encoding="utf8") == data
    else:
        path.write_text(data, encoding="utf8", newline="\n")


def table(name, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    save(name, buf.getvalue())


def main():
    assert __debug__
    old, rows, ref, audit = read()
    # The comparator is the original U function, with only the RA rows replaced.
    previous = original.select(old + ref)
    assert previous["selected"] == "RA-MOMA-F50+R1"
    decision = original.select(rows + ref)
    decision.update(model="f4.3", external_retry="file", fast=True,
                    plan_sha256=audit["plan_sha256"], task_u_audit_sha256=pilot.TASK_U_AUDIT_SHA256,
                    reference=original.BEST, supersedes=previous["selected"],
                    old_ratios=previous["equal_weight_ratio"])
    summary = list(compare(old, rows))
    table("runs.csv", rows)
    table("comparison.csv", summary)
    save("selection.json", json.dumps(decision, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in decision.items() if k != "details"})
    for r in summary:
        if r["sla"] == "all":
            print(r["size"], r["method"], r["feasible"], "/", r["runs"],
                  "generations", r["old_mean_generations"], r["mean_generations"],
                  "ms", r["old_ms_per_evaluation"], r["ms_per_evaluation"])


if __name__ == "__main__":
    main()
