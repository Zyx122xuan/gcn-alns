"""Read-only checks of Task X source tables and the packaged development record.

Run from the W repository root. Does not draw any subgraphs or run any method.
"""
from collections import Counter
import json
from pathlib import Path
import sys

if not __debug__:
    raise SystemExit("Run without -O")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(Path.cwd() / "src")]
import small_opt_reference as ref

W = Path("results/f43_formal")
cases = json.loads((W / "lock.json").read_bytes())["cases"]
parents = [r for r in cases if r["g"] == 0 and r["load"] == "medium" and r["sla"] == "tight"]
assert len(parents) == 13 and {r["w"] for r in parents} == set(range(13))
for row in parents:
    x, digest, ids, reads = ref._small_source(row["path"])
    assert digest == row["sha"] and len(ids) == len(reads) == row["n"]
    assert all(row[k] == x["meta"][k] for k in ("w", "g", "load", "role"))
    assert x["meta"]["sla_scenario"] == "tight"
print("Read-only W source tables checked:", len(parents))

dry = json.loads((W / "dry" / "lock.json").read_bytes())
sources = [r["iid"] for r in dry["cases"] if r["sla"] == "tight"]
assert dry["kind"] == "dry" and len(sources) == 5
data = json.loads((HERE / "development_checks.json").read_bytes())
groups = Counter()
slow = 0
observed = set()
for j, row in enumerate(data["results"]):
    assert row["slot"] == j and row["source"] == sources[j % 20 // 4]
    assert row["n"] == 4 + j % 4 // 2 and row["sla"] == ("medium", "loose")[j % 2]
    attempt, = row["attempts"]
    assert attempt["seed"] == 138000000 + j % 20 + 1000 * (j // 20)
    if "draw_error" in attempt:
        groups["draw_error"] += 1
        continue
    key = (row["source"], tuple(attempt["tasks"]), tuple(attempt["nodes"]), row["sla"])
    observed.add(key)
    a, b = attempt["strong"], attempt.get("weak")
    for mode, result in ((True, a), (False, b)):
        if result is None:
            continue
        stats = result["stats"]
        assert stats["strong"] == mode and stats["status"] in ("optimal", "infeasible", "timeout")
        assert (stats["cpu_s"] >= data["cpu_limit_per_mode"]) == (stats["status"] == "timeout")
        if result["price"] is not None:
            assert result["slow_check"] and stats["status"] != "infeasible"
            slow += 1
        else:
            assert stats["status"] != "optimal"
    if a["stats"]["status"] == "timeout":
        assert b is None
        groups["strong_timeout"] += 1
        continue
    assert b is not None
    if b["price"] is not None:
        assert a["price"] is not None and a["price"] <= b["price"]
    if b["stats"]["status"] == "timeout":
        groups["weak_timeout"] += 1
        continue
    assert a["price"] == b["price"] and a["stats"]["status"] == b["stats"]["status"]
    groups["paired"] += 1
    groups[(row["n"], row["sla"])] += 1
assert groups["paired"] == data["pairs"] >= 20
print("Distinct development cases:", len(observed))
print("Recorded successful slow checks:", slow)
print("Comparisons:", dict(groups))
