"""Finish only the missing development trajectories after the prefix-rule revision."""
import csv
import json
import os

from .run_budget_v2b import OUT, RATES, batch, check, file_hash, jobs, verify_inputs, write_json


ROOT = OUT / "shuffled"
PANEL = ROOT / "panel"
EXTRA = ROOT / "supplement"
PINNED = {
    PANEL / "runs.csv": "58cea16a526b4f45a6e1b46af6b447f0978a6c739b17641c2f95d1f3b1765ee2",
    PANEL / "rounds.jsonl": "8025c6e7018907104fb56baf7c67a7c1da85d6a054e934767cb2ffcfa41c12eb",
    OUT / "STOP.json": "88f41389f31ae5d1e6ce04da23542e437c9f4c5f2c5781b2fafecbcef3d4b8db",
}


def retained():
    for path, sha in PINNED.items():
        check(file_hash(path) == sha, "preserved batch", path)
    with (PANEL / "rounds.jsonl").open(encoding="utf8") as f:
        ids = [(r["iid"], r["rep"]) for r in map(json.loads, f)]
    with (PANEL / "runs.csv").open(encoding="utf8") as f:
        actual = [(r["iid"], int(r["rep"]), float(r["c"])) for r in csv.DictReader(f)]
    check(len(ids) == len(set(ids)) == 582 and
          actual == [(i, r, c) for i, r in ids for c in RATES], "incomplete prefix")
    return set(ids)


def main():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        check(os.environ.get(var) == "1", var)
    verify_inputs()
    done = retained()
    todo = [j for j in jobs() if (j[0]["iid"], j[1]) not in done]
    check(len(todo) == 3, "expected three missing trajectories")
    cap = json.loads((ROOT / "calibration.json").read_bytes())["workers"]
    prior = json.loads((OUT / "STOP.json").read_bytes())
    refs = {(prior["iid"], prior["rep"]): (prior["new_events"], prior["first_complete"])}
    try:
        batch(EXTRA, todo, min(cap, len(todo)), refs)
    except RuntimeError as exc:
        write_json(EXTRA / "STOP.json", exc.args[0])
        raise
    retained()


if __name__ == "__main__":
    main()
