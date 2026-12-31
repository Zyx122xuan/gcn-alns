"""Read-only control checks on Task W dry logs. Compare complete rounds only."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

DRY = Path(__file__).resolve().parent / "dry"
CONTROLS = ("V3.3", "A1", "A2", "A3", "A4", "A5")
COUNTERS = ("wide_joint_moves", "scarcity_attempts", "chain_attempts", "group_moves",
            "regression", "resets", "early_r1_calls")


def proof():
    data = (DRY / "manifest.json").read_bytes()
    plan = json.loads(data)
    audit = json.loads((DRY / "audit.json").read_bytes())
    assert sha256(data).hexdigest() == audit["plan_sha256"]
    assert plan["panel"] == "dry" and plan["seeds"] == [1901]
    trace = defaultdict(dict)
    totals = {k: Counter() for k in CONTROLS}
    for index, job in enumerate(plan["jobs"]):
        method = job["method"]
        if method not in CONTROLS:
            continue
        name = f"{index:04d}.json.gz"
        encoded = (DRY / "raw" / name).read_bytes()
        assert sha256(encoded).hexdigest() == audit["raw_sha256"][name]
        item = json.loads(gzip.decompress(encoded))
        assert item["job"] == job and item["plan_sha256"] == audit["plan_sha256"]
        row, = item["rows"]
        assert row["method"] == method and row["seed"] == 1901
        rounds = row["meta"]["v33"]["rounds"]
        for k in COUNTERS:
            totals[method][k] += sum(r.get(k, 0) for r in rounds)
        assert row["v3"]["joint"] == (method != "A1")
        assert row["v3"]["feedback"] == (method != "A4")
        assert row["policy"]["enabled"] == (method != "A5")
        if len(rounds) >= 4 and all(r["completed"] for r in rounds[:4]):
            events = [[e[k] for k in ("round", "step", "stage", "layout")] for e in row["log"]
                      if e["round"] < 4]
            digest = sha256(json.dumps(events, separators=(",", ":")).encode()).hexdigest()
            trace[job["iid"]][method] = dict(job=index, events=len(events), trace_sha256=digest,
                resets=sum(r.get("resets", 0) for r in rounds[:4]))
    for method in ("A1", "A2"):
        assert totals[method]["scarcity_attempts"] == totals[method]["chain_attempts"] == 0
    assert totals["A1"]["wide_joint_moves"] == totals["A3"]["group_moves"] == 0
    assert all(totals["A5"][k] == 0 for k in ("regression", "resets", "early_r1_calls"))
    assert all(totals["V3.3"][k] > 0 for k in COUNTERS)
    complete = {}
    for iid, rows in sorted(trace.items()):
        if set(rows) == set(CONTROLS):
            changed = [m for m in CONTROLS[1:] if rows[m]["trace_sha256"] != rows["V3.3"]["trace_sha256"]]
            complete[iid] = dict(changed=changed, traces=rows)
    assert any(len(x["changed"]) == 5 for x in complete.values())
    return dict(seed=1901, plan_sha256=audit["plan_sha256"], counters=totals,
                complete_four_round_prefixes=complete)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    result = proof()
    print(json.dumps(result, indent=2, ensure_ascii=False))
