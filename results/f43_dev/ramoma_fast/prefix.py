"""Replay archived evaluation prefixes with the fast RA-MOMA objective."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from results.f43_dev.ramoma_fast import run as pilot
from gcnalns.experiments.budget_panel import Cutoff
from gcnalns.utils.provenance import content_hash, file_hash, json_safe

U = pilot.task_u
# Task U job index, registered in-budget count, extra objective finishing after cutoff.
CASES = ((4, 754, 1), (11, 1813, 0), (100, 1360, 1), (236, 2572, 0))


class PrefixRA(U.ObservedRA):
    """Stop before the first extra evaluation, keeping the inherited CPU cap."""

    def _objectives(self, sol):
        if self.evaluations >= self.stop_after:
            raise Cutoff
        return super()._objectives(sol)


def compare(case):
    j, n, extra = case
    plan = pilot.task_u_plan()
    audit = json.loads((U.HERE / "audit.json").read_bytes())
    path = U.jobfile(j)
    digest = file_hash(path)
    assert digest == audit["raw_sha256"][path.name]
    item = U.read_job(j, plan, pilot.TASK_U_MANIFEST_SHA256)
    job, old = item["job"], item["rows"][0]
    records = old["eval_log"]
    assert old["ra"]["evaluations"] == n and len(records) == n + extra
    assert all((r[0] <= old["limit"]) == (k < n) for k, r in enumerate(records))
    assert all(e["step"] <= n for e in old["log"])
    base, inst, cfg = pilot.load_case(plan, job)
    pop, local = pilot.RA[job["method"]]
    solver = PrefixRA(cfg, seed=job["seed"], pop_size=pop, intensify_size=local)
    assert solver.fast is True
    solver.stop_after = len(records)
    solver.schedule(inst)
    assert solver.clock.limits[-1] == base["limit"] == old["limit"]
    assert len(solver.eval_log) == solver.evaluations == len(records), (j, solver.evaluations)

    # Only logical observations are compared. CPU timestamps are machine-dependent.
    flags = []
    for k, (original, fresh) in enumerate(zip(records, solver.eval_log, strict=True), 1):
        pair = list(fresh[2:])
        assert original[2:] == pair, (j, "invalid/feasible", k, original[2:], pair)
        flags.append(pair)
    events = [e for e in solver.events if e[4] <= n]
    assert len(old["log"]) == len(events), (j, "event count", len(old["log"]), len(events))
    journal = []
    for original, e in zip(old["log"], events, strict=True):
        entry = U.event(e, stage="search")
        entry.pop("cpu")
        assert entry == {k: v for k, v in original.items() if k != "cpu"}, (j, original, entry)
        journal.append(entry)
    # Intermediate deployments were archived by their canonical SHA-256. The
    # final deployment was also saved in full, including billing iteration order.
    last = json_safe(U.deployment(events[-1][3])) if events else None
    assert json.dumps(last) == json.dumps(old["solution"]), (j, "deployment")
    assert (events[-1][2] if events else None) == old["cost"]
    return dict(task_u_index=j, **job, external_retry=base["external_retry"], fast=True,
                raw_sha256=digest, evaluations=n, invalid=sum(p[0] for p in flags[:n]),
                feasible=sum(p[1] for p in flags[:n]), flags_sha256=content_hash(flags[:n]),
                extra_flags_after_old_limit=flags[n:], events=journal,
                final_layout=old["layout"], final_cost=old["cost"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    spec = pilot.make_plan(prefix_only=True)
    assert all(j in spec["task_u_indices"] for j, _, _ in CASES)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        cases = pool.map(compare, CASES)
    assert spec["code"] == pilot.versions(prefix_only=True)
    report = dict(task_u_manifest_sha256=pilot.TASK_U_MANIFEST_SHA256,
                  task_u_audit_sha256=pilot.TASK_U_AUDIT_SHA256,
                  config_hash=spec["config_hash"], code_sha256=content_hash(spec["code"]),
                  model="f4.3", fast=True, external_retry="file", matched=True,
                  evaluations=sum(c["evaluations"] for c in cases),
                  extra_evaluations=sum(len(c["extra_flags_after_old_limit"]) for c in cases),
                  events=sum(len(c["events"]) for c in cases), cases=cases)
    out = HERE / "prefix.json"
    if out.exists():
        assert json.loads(out.read_bytes()) == report, "Existing prefix check differs"
    else:
        with out.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}))


if __name__ == "__main__":
    main()
