"""Task U 1.4. Recheck all archived finals, nominal values and random deployments."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
import random

from dev import HERE, ROOT, cases, config, save

from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms.placement import PlacementLoad
from gcnalns.algorithms.v32_profile import RecoveryProfile
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery_f4 import verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_to_dict, load_instance
from gcnalns.data.links import get_factory
from gcnalns.experiments.check_fast_f42 import check_plan
from gcnalns.utils.provenance import content_hash, file_hash, json_safe

ARCHIVES = {"v32": ROOT / "results/v32_dev/pilot_f42_01",
            "check": ROOT / "results/v33_dev/check_f42_02"}


def archives(panel):
    rows = defaultdict(list)
    for name, path in ARCHIVES.items():
        plan = json.loads((path / "manifest.json").read_bytes())
        assert len(plan["inputs"]) == (22 if name == "v32" else 27)
        for iid, item in plan["inputs"].items():
            assert panel[iid]["sha"] == item["sha"]
        hashes = json.loads((path / "audit.json").read_bytes()).get("raw_sha256")
        for j, job in enumerate(plan["jobs"]):
            file = path / "raw" / f"{j:03d}.json"
            if name == "check":
                file = file.with_suffix(".json.gz")
                assert file_hash(file) == hashes[file.name]
                group = json.loads(gzip.decompress(file.read_bytes()))
            else:
                group = json.loads(file.read_bytes())
            for r in group:
                assert r["iid"] == job["iid"] and r["seed"] == job["seed"]
                assert job["method"] in ("rules", r["method"])
                rows[r["iid"]].append((name, j, r["method"], r["seed"], r["sla"],
                                       r["solution"], r["final"]))
    return rows


def replay(inst, cfg, raw):
    sol = Solution(**{k: {int(i): v for i, v in m.items()} for k, m in raw.items()})
    fac = get_factory(inst, cfg)
    r = verify_f4(inst, sol, fac, cfg, fast=True)
    assert not r.screened
    result = dict(feasible=r.feasible, nominal=r.c_base, cmax=r.c_worst, delay=r.r_max,
                  backups=sum(sol.mode.values()), objects=r.n_faults, events=r.events,
                  layout=content_hash(raw), cost=None)
    if r.feasible:
        p = compute_cost(inst, sol, compute_schedule(inst, sol, fac, cfg), fac, cfg)
        result.update(cost=p.total, compute=p.compute, comm=p.comm, storage=p.storage)
    return json_safe(result)


def nominal_and_archive(args):
    case, control, rows = args
    cfg, old = config(), config("request")
    inst = load_instance(case["path"], cfg)
    prev = load_instance(case["path"], old)
    sla = inst.meta["f4"]["sla"]
    assert sla == control["sla"] == prev.meta["f4"]["sla"], inst.iid
    assert (inst.deadline, inst.recovery_window) == (sla["deadline_s"], sla["task_delay_s"])
    doc = instance_to_dict(inst)
    multi = [item for group in doc["meta"]["f4"]["external"].values()
             for item in group if "files_bytes" in item]
    if not multi:
        assert content_hash(doc) == control["sha256"], inst.iid

    saved = []
    for name, j, method, seed, stored_sla, raw, final in rows:
        assert sla == stored_sla
        r = replay(prev, old, raw)
        assert r == final, (inst.iid, name, j, method, r, final)
        entry = dict(archive=name, job=j, method=method, seed=seed, external_retry="request",
                     matched=content_hash(r))
        saved.append(entry)
        if name == "check" and case["group"] == "medium60":
            assert inst.workflow.num_tasks == 100
            other = replay(inst, cfg, raw)
            assert other == r, (inst.iid, name, j, method, other, r)
            saved.append(dict(entry, external_retry="file", matched=content_hash(other)))

    result = dict(iid=inst.iid, external_retry="file", group=case["group"], multi=len(multi),
                  sla_matched=True, finals=saved)
    if case["group"] == "small":
        fac = get_factory(inst, cfg)
        for backup, key in [(False, "single"), (True, "full")]:
            sol = ba_heft(inst, cfg, backup=backup)
            base = compute_schedule(inst, sol, fac, cfg)
            price = compute_cost(inst, sol, base, fac, cfg)
            assert price.as_dict() == control[key], (inst.iid, key)
            result[key] = price.total
        if case["workflow"] == "CyberShake" and case["sla"] == "tight":
            witness = RecoveryProfile(inst, cfg).deadline_witness()
            r = verify_f4(inst, sol, fac, cfg, fast=False)
            ratio = r.c_worst / sla["t_ref"]
            assert witness is None and r.feasible and 1.43 <= ratio <= 1.49, (
                inst.iid, witness, r.feasible, ratio)
            result["cyber"] = dict(witness=witness, feasible=r.feasible, worst=r.c_worst,
                                   t_ref=sla["t_ref"], ratio=ratio, delay=r.r_max)
    return result


def random_solution(inst, cfg, rng):
    nodes = inst.continuum.nodes
    tasks = list(inst.workflow.tasks)
    load = PlacementLoad(inst)
    sol = Solution()
    rng.shuffle(tasks)
    for i in tasks:
        choices = [k for k in nodes if load.fits(i, k)]
        k = rng.choice(choices)
        sol.placement[i] = [k]
        load.add(i, k)
        if rng.random() < .5:
            other = [q for q in choices if nodes[q].fault_domain != nodes[k].fault_domain]
            if other:
                q = rng.choice(other)
                sol.placement[i].append(q)
                load.add(i, q)
        sol.mode[i] = len(sol.placement[i]) == 2
    sol.order = topo_node_order(inst, sol, cfg)
    return sol


def synthetic(seed, rng):
    tiers = ("cloud", "edge", "device")
    nodes = {k: Node(k, rng.uniform(.5, 3.), 10., 20., 0., 0., .01, 1., tiers[k % 3],
                     str(k), cpu_util=0., mem_util=0.) for k in range(6)}
    n = rng.randint(4, 10)
    tasks = {i: Task(i, rng.uniform(.1, 20.), ranku=n-i) for i in range(n)}
    edges = {(a, b): rng.choice([0., rng.uniform(.1, 5.)])
             for a in tasks for b in tasks if a < b and rng.random() < .3}
    wf = Workflow("random", tasks, list(edges), edges)
    external = {}
    for i in tasks:
        # Group the 1-5 files by tier, preserving order within each tier.
        groups = defaultdict(list)
        for _ in range(rng.randint(2 if i == 0 else 1, 5)):
            tier = rng.choice(tiers) if i else tiers[seed % 3]
            groups[tier].append(rng.randint(1, 2_000_000_000))
        external[str(i)] = [dict(layer=tier, mb=sum(files) / 1e6,
                                 **(dict(files_bytes=files) if len(files) > 1 else {}))
                            for tier, files in groups.items()]
    fields = dict(revision="4.2", external=external, output_mb={str(i): 5. for i in tasks},
                  resident_mem={str(i): .1 for i in tasks})
    return Instance(f"synthetic-{seed}", wf, Continuum(nodes, {}), 300., 80., {"f4": fields})


def differential(args):
    case, seed0 = args
    cfg = config()
    records = []
    if case:
        inst = load_instance(case["path"], cfg)
    for seed in range(seed0, seed0 + 10):
        rng = random.Random(seed)
        if not case:
            inst = synthetic(seed, rng)
        sol = random_solution(inst, cfg, rng)
        report = check_plan(inst, sol, cfg)
        end = report["worst_completion_s"]
        assert math.isfinite(end) and report["exact_match"]
        shuffled = 0
        for sources in inst.meta["f4"]["external"].values():
            for item in sources:
                if "files_bytes" not in item:
                    continue
                files = item["files_bytes"]
                before = files.copy()
                rng.shuffle(files)
                if before == files:
                    files.append(files.pop(0))
                shuffled += int(before != files)
        after = verify_f4(inst, sol, get_factory(inst, cfg), cfg, fast=True)
        delta = abs(after.c_worst - end)
        assert delta <= 1e-9, (inst.iid, seed, end, after.c_worst)
        records.append(dict(iid=inst.iid, dax=inst.meta.get("file", "synthetic"), seed=seed,
                            external_retry="file", layout=report["placement_sha256"],
                            events=report["events"], cmax=end, delay=report["worst_task_delay_s"],
                            shuffled=shuffled, delta=delta))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    assert __debug__ and 1 <= args.workers <= 29
    panel = cases()
    control = json.loads((HERE / "reference_f42.json").read_bytes())
    assert panel.keys() == control.keys()
    rows = archives(panel)
    jobs = [(r, control[i], rows[i]) for i, r in sorted(panel.items())]
    random_jobs = []
    families = sorted({r["workflow"] for r in panel.values() if r["group"] == "small"})
    for idx, family in enumerate(families):
        group = [r for r, _, _ in jobs if r["workflow"] == family and r["group"] == "small"]
        for j in range(20):
            random_jobs.append((group[j], 430000 + 200*idx + 10*j))
    random_jobs.extend((None, 431000 + 10*j) for j in range(50))
    random.Random(43).shuffle(random_jobs)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        checks = list(pool.map(nominal_and_archive, jobs))
        count = Counter((e["archive"], e["external_retry"]) for r in checks for e in r["finals"])
        assert count == {("v32", "request"): 206, ("check", "request"): 630, ("check", "file"): 450}
        assert sum(any(e["external_retry"] == "file" for e in r["finals"]) for r in checks) == 15
        cyber = [r["cyber"]["ratio"] for r in checks if "cyber" in r]
        assert len(cyber) == 9
        print(count, "CyberShake", min(cyber), max(cyber), flush=True)
        save(HERE / "acceptance.json", checks)
        records = []
        for batch in pool.map(differential, random_jobs):
            records.extend(batch)
            if len(records) % 100 == 0:
                print("checked", len(records), flush=True)
    counts = Counter(r["dax"] for r in records)
    assert counts["synthetic"] == 500 and sorted(counts.values()) == [200]*5 + [500]
    assert all(r["shuffled"] for r in records if r["dax"] == "synthetic")
    print(counts, "permuted", sum(r["shuffled"] > 0 for r in records),
          "max delta", max(r["delta"] for r in records))
    save(HERE / "differential.json", records)


if __name__ == "__main__":
    main()
