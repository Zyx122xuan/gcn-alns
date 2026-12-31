"""Rebuild the 240 Task V finals using the two-sided slow reference transition."""
import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from results.f43_dev.ramoma_fast import run as pilot
from results.f43_dev.baseline_pilot import offline_audit as audit_u
from gcnalns.utils.provenance import file_hash, json_safe


def audit_job(args):
    j, digest = args
    plan = json.loads(pilot.MANIFEST.read_bytes())
    item = pilot.read_job(j, plan, digest)
    job, cpu = item["job"], item["job_cpu_s"]
    assert job["method"] in pilot.RA and math.isfinite(cpu) and cpu >= 0
    assert item["job_wall_s"] >= 0
    prior = pilot.task_u_plan()
    assert prior["jobs"][item["task_u_index"]] == job
    base, inst, cfg = pilot.load_case(plan, job)
    raw, branch = item["rows"]
    audit_u.check_ra(raw, branch, cpu)
    rows = []
    for row in (raw, branch):
        assert all(row[k] == v for k, v in base.items() if k != "method")
        assert 0 <= row["cpu_s"] <= cpu + 1e-9
        # The U audit rebuilds Solution from the stored mappings, calls
        # verify_f4(fast=False, feasibility_only=False) and recomputes billing.
        record = audit_u.replay(inst, cfg, j, row, policy=None)
        record.update(task_u_index=item["task_u_index"], fast=True, ra=row["ra"])
        rows.append(record)
    path = pilot.jobfile(j)
    return path.name, file_hash(path), cpu, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=28, choices=range(1, 30))
    args = parser.parse_args()
    assert __debug__
    plan = json.loads(pilot.MANIFEST.read_bytes())
    digest = file_hash(pilot.MANIFEST)
    assert all(plan[k] == v for k, v in pilot.make_plan().items() if k not in ("python", "numpy"))
    jobs = list(range(len(plan["jobs"])))
    assert set((HERE / "raw").iterdir()) == {pilot.jobfile(j) for j in jobs}
    hashes, rows, total = {}, [], 0.
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for name, sha, cpu, pair in pool.imap(audit_job, [(j, digest) for j in jobs]):
            hashes[name] = sha
            rows.extend(pair)
            total += cpu
            if len(hashes) % 20 == 0:
                print("Audited", len(hashes), "jobs", flush=True)
    assert len(hashes) == 120 and len(rows) == len({
        (r["iid"], r["method"], r["seed"]) for r in rows}) == 240
    assert file_hash(pilot.MANIFEST) == digest and pilot.versions() == plan["code"]
    assert all(file_hash(HERE / "raw" / name) == sha for name, sha in hashes.items())
    report = dict(model="f4.3", external_retry="file", search_fast=True, audit_fast=False,
                  feasibility_only=False, commit=plan["commit"], plan_sha256=digest,
                  config_hash=plan["config_hash"], raw_sha256=hashes, jobs=len(hashes),
                  physical_cpu_s=total, row_count=len(rows),
                  verified=sum(r["slow_feasible"] is not None for r in rows),
                  feasible=sum(r["feasible"] for r in rows),
                  events=sum(r["events"] or 0 for r in rows),
                  log_events=sum(r["log_events"] for r in rows), rows=rows)
    path = HERE / "audit.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == json_safe(report)
    else:
        path.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n",
                        encoding="utf8", newline="\n")
    print({k: v for k, v in report.items() if k not in ("rows", "raw_sha256")})


if __name__ == "__main__":
    main()
