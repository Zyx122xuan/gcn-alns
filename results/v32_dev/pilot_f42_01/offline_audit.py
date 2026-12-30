"""Independently audit saved pilot decisions. No scheduler or analysis driver is run."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT / "results/v31_dev/pilot_f42_01"
sys.path.insert(0, str(ROOT / "src"))

from gcnalns.config import load_f42_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.fault_set import build_fault_set
from gcnalns.core.model import Solution
from gcnalns.core.recovery_f4 import EPS, verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_to_dict, load_instance
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import content_hash, file_hash, json_safe

RULES = {"r1", "cheap", "after", "best3", "lf"}
SEEDS = {"v3": "r1", "v31": "best3", "v32": "best3"}


def read(path):
    return json.loads(path.read_bytes())


def manifest(cfg):
    plan = read(HERE / "manifest.json")
    old = read(PRIOR / "manifest.json")
    assert plan["previous_sha"] == file_hash(PRIOR / "manifest.json")
    for key in ("inputs", "rates", "target", "python", "config_hash"):
        assert plan[key] == old[key], key
    assert plan["python"] == platform.python_version()
    assert plan["methods"] == {**old["methods"], "v32": "RC-ALNS-v3.2"}
    assert plan["config_hash"] == content_hash(cfg.data)
    assert cfg.get("recovery.model") == "f4" and cfg.get("f4.revision") == "4.2"
    assert plan["rates"] == [.1, .5, 2.] and len(plan["inputs"]) == 22
    expected = old["jobs"] + [dict(j, method="v32") for j in old["jobs"] if j["method"] == "v31"]
    assert len(plan["jobs"]) == 118
    assert Counter(map(content_hash, expected)) == Counter(map(content_hash, plan["jobs"]))
    for name, sha in plan["code"].items():
        assert file_hash(ROOT / name) == sha, name
    for name, sha in old["code"].items():
        if name.startswith("src/") and not name.endswith(("/registry.py", "/experiments/runner.py")):
            assert plan["code"][name] == sha, name
    return plan


def read_rows(plan):
    raw = HERE / "raw"
    expected = {f"{idx:03d}.json" for idx in range(len(plan["jobs"]))}
    actual = {p.name for p in raw.glob("*.json")}
    assert actual == expected, ("missing", sorted(expected - actual), "extra", sorted(actual - expected))
    rows = defaultdict(dict)
    for idx, job in enumerate(plan["jobs"]):
        batch = read(raw / f"{idx:03d}.json")
        methods = RULES if job["method"] == "rules" else {job["method"]}
        assert len(batch) == len(methods) and {r["method"] for r in batch} == methods, idx
        for r in batch:
            i, m, s = r["iid"], r["method"], r["seed"]
            assert (i, s, r["name"]) == (job["iid"], job["seed"], plan["methods"][m]), idx
            assert (m, s) not in rows[i], (i, m, s)
            rows[i][m, s] = r
    assert rows.keys() == plan["inputs"].keys() and sum(map(len, rows.values())) == 206
    return rows


def timeline(r, group, sipht):
    """Rebuild budget checkpoints and the first-round winner from the raw journal."""
    m, n, final = r["method"], r["n"], r["final"]
    assert final["feasible"] == (final["cost"] is not None)
    if m != "lf":
        assert r["limit"] == 2 * n
    assert ("initial" in r) == ("initial_solution" in r)
    if m in RULES:
        label = "longest_first" if m == "lf" else "ba_rules"
        assert r["meta"][label]["cost"] == final["cost"]
        assert "initial" not in r and "log" not in r
        return
    log = r["log"]
    assert bool(log) == final["feasible"]
    assert all(0 <= e["cpu"] <= min(r["limit"], r["cpu_s"]) and math.isfinite(e["cost"]) for e in log)
    for a, b in zip(log, log[1:]):
        assert a["cpu"] <= b["cpu"] and a["round"] <= b["round"]
        assert a["round"] != b["round"] or a["cost"] > b["cost"]
    if sipht:
        placements = r["event_placements"]
        assert placements.keys() == {e["layout"] for e in log}
        assert all(content_hash(obj) == key for key, obj in placements.items())
    assert set(r["checkpoints"]) == {"0.5", "2.0"}
    for rate, saved in r["checkpoints"].items():
        best = min((e for e in log if e["cpu"] <= float(rate)*n), key=lambda e: e["cost"], default=None)
        if best is None:
            assert saved is None
            continue
        assert saved["feasible"] and saved["best_round"] == best["round"]
        assert all(saved[k] == best[k] for k in ("cpu", "step", "layout", "cost", "backups"))
        if rate == "2.0":
            assert all(saved[k] == value for k, value in final.items())
    if m == "lfsearch":
        assert "initial" not in r and all(e["round"] == 0 for e in log)
        return
    rounds = r["rounds"]
    assert rounds[0]["mode"] == "ba_heft"
    counts = Counter(e["round"] for e in log)
    for idx, row in enumerate(rounds):
        assert (idx, counts[idx]) == (row["index"], row["records"])
    for e in log:
        rr = rounds[e["round"]]
        assert rr["start"] <= e["cpu"] <= rr["end"]
    initial = r.get("initial")
    seed = group[SEEDS[m], 970]["final"]
    assert initial == (seed if seed["feasible"] else None)
    assert bool(counts[0]) == (initial is not None)
    if initial:
        last = log[counts[0]-1]
        assert all(initial[k] == last[k] for k in ("cost", "layout", "backups"))
    if m in ("v31", "v32"):
        report = r["meta"][m]
        assert report["seed_cost"] == seed["cost"] and report["cost"] == final["cost"]
        assert report["budget_cpu_s"] == r["limit"] and report["search_iterations"] == r["iterations"]
        winner = min(log, key=lambda e: e["cost"], default=None)
        assert report["winning_round"] == (winner["round"] if winner else None)


def replay(inst, cfg, fac, row, phase, slow):
    obj = row["solution" if phase == "final" else "initial_solution"]
    sol = Solution(**{k: {int(i): v for i, v in pairs.items()} for k, pairs in obj.items()})
    saved = row[phase]
    assert content_hash(obj) == saved["layout"] and sum(sol.mode.values()) == saved["backups"]
    res = verify_f4(inst, sol, fac, cfg, feasibility_only=False, fast=True)
    assert (res.feasible, res.c_base, res.c_worst, res.r_max, res.events, res.n_faults) == (
        saved["feasible"], float(saved["nominal"]), float(saved["cmax"]), float(saved["delay"]),
        saved["events"], saved["objects"])
    if slow:
        reference = verify_f4(inst, sol, fac, cfg, feasibility_only=False, fast=False)
        for key in ("feasible", "c_base", "c_worst", "r_max", "events", "n_faults",
                    "per_fault_cmax", "per_fault", "witnesses"):
            assert getattr(reference, key) == getattr(res, key), key
    proof = dict(method=row["method"], seed=row["seed"], phase=phase, feasible=res.feasible,
                 slow_checked=slow, layout=saved["layout"], cost=saved["cost"],
                 events=res.events, objects=res.n_faults, witnesses=res.witnesses)
    if not sol.placement:
        assert not res.feasible and row["meta"]["ba_rules"]["status"] == "seed_infeasible"
        return dict(proof, status="seed_infeasible", D_violations=None, W_violations=None)
    base = compute_schedule(inst, sol, fac, cfg)
    assert base.cmax == res.c_base
    if res.feasible:
        price = compute_cost(inst, sol, base, fac, cfg)
        assert (price.total, price.compute, price.comm, price.storage) == tuple(
            saved[key] for key in ("cost", "compute", "comm", "storage"))
    else:
        assert saved["cost"] is None
    faults = {f.label(): f for f in build_fault_set(inst, sol, base)}
    assert len(faults) == res.n_faults and faults.keys() == res.per_fault.keys() == res.per_fault_cmax.keys()
    vd = Counter(faults[k].kind for k, v in res.per_fault_cmax.items() if v > inst.deadline + EPS)
    vw = Counter(faults[k].kind for k, v in res.per_fault.items() if v > inst.recovery_window + EPS)
    assert res.feasible == (not vd and not vw and base.cmax <= inst.deadline + EPS)
    if vd and "completion" in res.witnesses:
        f = faults[res.witnesses["completion"]["fault"]]
        if f.kind == "external":
            proof["external"] = dict(input_index=f.i, task=f.j, worker=f.l,
                size_mb=inst.meta["f4"]["external"][str(f.j)][f.i]["mb"],
                downstream_sources=Counter(k for (p, _, _), k in base.input_sources.items() if p == f.j))
    return dict(proof, D_violations=vd, W_violations=vw)


def audit(iid, desc, group, prior, cfg):
    path = ROOT / desc["path"]
    assert file_hash(path) == desc["sha"]
    inst = load_instance(path, cfg)
    fac = get_factory(inst, cfg)
    doc = instance_to_dict(inst)
    model = doc["meta"]["f4"]
    assert (inst.iid, inst.meta["role"], model["revision"], model["sla"]["tier"]) == (
        iid, "train", "4.2", desc["sla"])
    fingerprint = content_hash([doc[k] for k in ("nodes", "tasks", "edges", "data")] +
                               [model[k] for k in ("external", "resident_mem", "output_mb")])
    assert fingerprint == prior["data_hash_excluding_sla"], iid
    sipht = desc["family"] == "SIPHT" and desc["size"] == "small"
    costs = [group[k, 970]["final"]["cost"] for k in ("r1", "cheap", "after")]
    assert group["best3", 970]["final"]["cost"] == min((v for v in costs if v is not None), default=None)
    proofs = []
    for (m, s), row in group.items():
        try:
            assert row["n"] == desc["n"] == inst.workflow.num_tasks
            assert row["sla"] == model["sla"] and row["input_kind"] == model["provenance"]["files"]
            timeline(row, group, sipht)
            proofs.append(replay(inst, cfg, fac, row, "final", sipht))
            if "initial" in row:
                proofs.append(replay(inst, cfg, fac, row, "initial", False))
        except AssertionError as exc:
            raise AssertionError((iid, m, s, *exc.args)) from exc
    return dict(data_hash_excluding_sla=fingerprint, audits=proofs)


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization so all checks are active")
    cfg = load_f42_config()
    plan = manifest(cfg)
    rows = read_rows(plan)
    prior = read(PRIOR / "audit.json")
    result = {i: audit(i, desc, rows[i], prior[i], cfg) for i, desc in plan["inputs"].items()}
    assert len({result[plan["target"].replace("tight", t)]["data_hash_excluding_sla"]
                for t in ("tight", "medium", "loose")}) == 1
    proofs = [p for group in result.values() for p in group["audits"]]
    phases = Counter(p["phase"] for p in proofs)
    slow = sum(p["slow_checked"] for p in proofs)
    assert phases["final"] == 206 and slow == 27
    output = HERE / "audit.json"
    if output.exists():
        assert read(output) == json_safe(result), "Existing audit differs"
    else:
        with output.open("x", encoding="utf8") as stream:
            json.dump(json_safe(result), stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    print("inputs", len(rows), "jobs", len(plan["jobs"]), dict(phases), "SIPHT slow", slow,
          "journal entries", sum(len(r.get("log", [])) for g in rows.values() for r in g.values()))


if __name__ == "__main__":
    main()
