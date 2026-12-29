"""Post-run diagnostics only. Reconstruct the deterministic initial deployment,
compare it to each log, and summarize paired outcomes. No search or selection.
Run from anywhere with python -B results/v23_dev/analysis/check_evidence.py.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
sys.path.insert(0, str(DATA.parents[1]))
from results.v23_dev.panel_run_v23 import ROOT, load_config, load_instance, pr, file_hash
from results.v23_dev.verify_v23 import verify_final, require, unique_object
from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.algorithms.rc_alns_b_v12 import round_seed
from gcnalns.config import Config


def initial_deployment(case):
    base = load_config(pr.V12_CONFIG)
    cfg = Config(dict(base.data, verifier_impl="v1", verifier_e1=False))
    inst = load_instance(ROOT / case["path"], cfg)
    sol = ba_heft(inst, cfg)
    x = pr.independent_exact(inst, sol, cfg)
    if not x["feasible"]:
        return dict(feasible=False, c_base=x["c_base"], deadline=inst.deadline,
                    r_max=x["r_max"], r_eff=x["r_eff"])
    price = verify_final(inst, sol, cfg)["cost"]
    return dict(feasible=True, price=price, active=pr.active_count(sol))


def main():
    source = DATA / "panel.jsonl.gz"
    execution = json.loads((DATA / "panel_execution.json").read_bytes())
    audit = json.loads((DATA / "audit.json").read_bytes())
    require(audit["passed"] and file_hash(source) == audit["panel_sha256"]
            == execution["panel_sha256"], "audit mismatch")
    baseline, candidate = execution["methods"]
    cases = {case["iid"]: case for case in pr.read_panel()}
    expected = {(i, o, m) for i in cases for o in execution["offsets"] for m in execution["methods"]}
    seeds = {iid: initial_deployment(case) for iid, case in cases.items()}
    paired, first_modes = defaultdict(dict), defaultdict(Counter)
    losses, rounds, cpu = [], 0, 0.0
    with gzip.open(source, "rt", encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line, object_pairs_hook=unique_object)
            job, history = r["job"], r["history"]
            iid, o, m = job["iid"], job["offset"], job["method"]
            expected.remove((iid, o, m))
            require(job["sha"] == cases[iid]["sha"] and r["cpu"] >= 2*r["n"], "input or budget")
            cpu += r["job_cpu"]
            ba, initial = history[0], seeds[iid]
            require(ba["mode"] == "ba_heft" and ba["seed"] == o
                    and bool(ba["events"]) == initial["feasible"], "initial eligibility")
            if initial["feasible"]:
                t, value, active = ba["events"][0]
                require(t <= r["rows"][0]["budget"] and abs(value-initial["price"]) <= 1e-9
                        and active == initial["active"], "first event mismatch")
            j, k = 0, 0
            for h in history[1:]:
                rounds += 1
                if h["mode"] == "find":
                    j += 1
                    require(k == 0 and h["seed"] == round_seed(iid, o, j), "find seed")
                else:
                    k += 1
                    require(h["mode"] == ("hybrid" if k % 2 else "passive")
                            and h["seed"] == round_seed(iid, o, k), "improve seed")
            require(all(v["step"] % 50 == 0 for v in r["reviews"]), "review off segment")
            for row in r["rows"]:
                c = row["c"]
                paired[c, iid, o][m] = row
                first = next((h for h in history if h["events"] and
                              h["events"][0][0] <= row["budget"]), None)
                first_modes[m, c][first["mode"] if first else "missing"] += 1
                if not row["feasible"]:
                    losses.append((iid, o, m, c))
    require(not expected and abs(cpu/3600 - execution["job_cpu_hours"]) < 1e-9, "missing jobs or CPU")
    counts = defaultdict(Counter)
    for (c, iid, o), methods in paired.items():
        a, b = methods[baseline], methods[candidate]
        if not (a["feasible"] and b["feasible"]):
            continue
        difference = b["cost"] - a["cost"]
        outcome = "cheaper" if difference < -1e-9 else "costlier" if difference > 1e-9 else "tie"
        counts[c][outcome] += 1
        counts[c]["same_deployment"] += int(a["solution"] == b["solution"])
        if b["mode"] == "review":
            counts[c]["review_"+outcome] += 1
    print("Verified post-initialization round seeds and modes", rounds)
    print("Feasible initial deployments", sum(x["feasible"] for x in seeds.values()), "/", len(seeds))
    print("Failed initial deployments", {i: x for i, x in seeds.items() if not x["feasible"]})
    print("Budget misses", sorted(losses))
    for key in sorted(first_modes):
        print("First feasible event", key, dict(first_modes[key]))
    for c in sorted(counts):
        print("Paired costs", c, dict(counts[c]))


if __name__ == "__main__":
    main()
