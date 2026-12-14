"""P5 training-only reference fit, structural checks, paired validation and SLA lock."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.heft import HEFT
from gcnalns.config import load_real_config
from gcnalns.core.recovery import verify
from gcnalns.data.layering import build_nodes
from gcnalns.data.links import get_factory
from gcnalns.data.real_inputs import (LAYERS, base_case, cases, draw, layer_references,
                                      partition, read_pools)
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import content_hash, file_hash, write_manifest


OUT = Path("results/real_v1/p5")
TIERS = ("tight", "medium", "loose")


def freeze(path, payload):
    if path.exists():
        if load_json(path) != payload:
            raise ValueError(f"Already frozen: {path}")
    else:
        write_manifest(payload, path)


def lower_bound(inst, cfg):
    r = cfg["recovery"]
    switch = r["delta_detect"] + r["delta_switch"] + r["delta_sync"]
    nonexits = {i for i, _ in inst.workflow.edges}
    least = min(t.workload for i, t in inst.workflow.tasks.items() if i not in nonexits)
    fastest = max(n.compute for n in inst.continuum.nodes.values())
    passive = r["delta_detect"] + r["delta_replan"] + least/fastest
    return min(switch, passive), switch, passive


def fit(cfg, pools):
    plan = cfg.get("real_v1.protocol")
    refs, counts = layer_references(cfg, pools)
    samples = [(key, draw(cfg, pools[key["window"]], cfg.get("scales.resource_nodes.small"), key["seed"]))
               for key in cases(cfg, "train", partition(cfg)["train"])]
    stats = []
    for bounds in plan["bounds"]:
        rows = []
        for key, machines in samples:
            nodes = build_nodes(machines, cfg, cap_ref=refs, bounds=bounds)
            for node in nodes.values():
                ratio = (1-node.load)/refs[node.layer]
                rows.append(dict(load=key["load"], layer=node.layer, lower=ratio <= bounds[0],
                                 upper=ratio >= bounds[1], compute=node.compute))
        frame = pd.DataFrame(rows).groupby(["load", "layer"]).agg(
            count=("compute","size"), lower=("lower","mean"), upper=("upper","mean"),
            mean=("compute","mean")).reset_index()
        if len(frame) != 9:
            raise ValueError("Missing training layer")
        stats.append(frame.assign(min_factor=bounds[0], max_factor=bounds[1]))
        if frame[["lower","upper"]].max().max() < plan["clip_target"]:
            break
    pd.concat(stats).to_csv(OUT/"training_clips.csv", index=False)
    return refs, counts, bounds


def evaluate(item):
    inst, name, alpha, beta, floor, iterations = item
    cfg = load_real_config()
    cfg["alns"]["max_iter"] = iterations
    t = inst.meta["t_ref"]
    x = replace(inst, deadline=t*alpha, recovery_window=max(t*beta, floor))
    row = dict(iid=x.iid, role=x.meta["role"], file=x.meta["file"], load=x.meta["load"],
               window=x.meta["window"], seed=x.meta["seed"], candidate=name, alpha=alpha,
               beta=beta, floor=floor, t_ref=t, deadline_s=x.deadline, budget_s=x.recovery_window)
    for solver in (HEFT, ALNS):
        start = perf_counter()
        sol = solver(cfg, seed=x.meta["seed"]).schedule(x)
        res = verify(x, sol, get_factory(x, cfg), cfg)
        row.update({solver.name: int(res.feasible), solver.name+"_s": perf_counter()-start,
                    solver.name+"_rmax": res.r_max, solver.name+"_cbase": res.c_base})
    return row


def batch(pool, jobs, stage, fingerprint):
    folder = OUT/"resume"/fingerprint
    folder.mkdir(parents=True, exist_ok=True)
    done, running = [], {}
    for job in jobs:
        path = folder/f"{job[0].iid}_{job[1]}.json"
        if path.exists():
            done.append(load_json(path))
        else:
            running[pool.submit(evaluate, job)] = path
    for future in as_completed(running):
        row = future.result()
        write_manifest(row, running[future])
        done.append(row)
        if len(done) % 25 == 0:
            print(stage, len(done), "/", len(jobs), flush=True)
    df = pd.DataFrame(done).sort_values(["role","iid","candidate"])
    df.to_csv(OUT/f"{stage}.csv", index=False)
    print(df.groupby(["role","candidate"])[["HEFT","ALNS"]].mean(), flush=True)
    return df


def choose(rates, targets):
    def score(ids):
        deviations, distances = [], []
        for i, tier in zip(ids, TIERS):
            a, b = targets[tier]
            deviations.append(max(a-rates[i], 0, rates[i]-b))
            distances.append(abs(rates[i] - (a+b)/2))
        return (sum(bool(d) for d in deviations), round(sum(deviations), 12),
                round(sum(distances), 12), ids)
    return min(score((i,j,k)) for i,j,k in combinations(range(len(rates)), 3)
               if rates[i] <= rates[j] <= rates[k])


def main():
    if (OUT/"frozen.json").exists():
        from tools.prepare_real import checked_lock
        print("Already frozen", checked_lock(load_real_config())["selection"])
        return
    cfg = load_real_config()
    plan = cfg.get("real_v1.protocol")
    cal = plan["calibration"]
    windows = partition(cfg)
    registration = dict(plan=plan, plan_sha256=file_hash(OUT/"PLAN_ZH.md"), windows=windows,
                        original=cfg["sla"]["scenarios"], recovery=cfg["recovery"],
                        config_sha256=content_hash(cfg.data))
    freeze(OUT/"registered.json", registration)
    pools, manifest = read_pools(cfg, windows["train"])
    refs, counts, bounds = fit(cfg, pools)
    print("references", refs, counts, bounds, flush=True)
    base, checks = [], []
    for role in ("train","val"):
        if role == "val":
            pools, _ = read_pools(cfg, windows[role])
        for key in cases(cfg, role, windows[role]):
            x = base_case(cfg, key, pools, manifest, refs, bounds)
            base.append(x)
            lb, switch, passive = lower_bound(x, cfg)
            for tier in TIERS:
                budget = cfg.get(f"sla.scenarios.{tier}.beta")*x.meta["t_ref"]
                checks.append(dict(**key, iid=x.iid, tasks=x.workflow.num_tasks, scenario=tier,
                                   t_ref=x.meta["t_ref"], budget=budget, lower=lb, switch=switch,
                                   passive=passive, below=int(budget+1e-9 < lb),
                                   below_switch=int(budget+1e-9 < switch)))
    df = pd.DataFrame(checks)
    df.to_csv(OUT/"structural.csv", index=False)
    rates = df.groupby(["role","scenario"]).below.mean()
    print(rates, flush=True)
    floor = switch if rates.max() >= cal["threshold"] else 0.0
    identity = dict(registration=content_hash(registration), cache=manifest["cache_sha256"],
                    references=refs, training_counts=counts, bounds=bounds, floor=floor,
                    structural=file_hash(OUT/"structural.csv"), workers=cal["workers"],
                    source=file_hash(__file__), dax={x.meta["file"]:x.meta["sha256"] for x in base})
    freeze(OUT/"precheck.json", identity)
    fingerprint = content_hash(identity)[:16]
    print("workers",cal["workers"],"floor",floor, flush=True)
    with ProcessPoolExecutor(max_workers=cal["workers"]) as pool:
        jobs = [(x, s, cfg.get(f"sla.scenarios.{s}.alpha"), cfg.get(f"sla.scenarios.{s}.beta"),
                 0.0, cal["iterations"]) for x in base for s in TIERS]
        batch(pool, jobs, "baseline", fingerprint)
        jobs = [(x, f"g{i:02}", a, b, floor, cal["iterations"]) for x in base if x.meta["role"]=="val"
                for i,(a,b) in enumerate(cal["grid"])]
        results = batch(pool, jobs, "grid", fingerprint)
    rates = results.groupby("candidate").ALNS.mean().tolist()
    score = choose(rates, cal["targets"])
    chosen = {s: dict(index=i, alpha=cal["grid"][i][0], beta=cal["grid"][i][1], rate=rates[i])
              for s,i in zip(TIERS,score[-1])}
    lock = dict(**identity, rates=rates, selection=chosen, score=list(score[:3]),
                grid_sha256=file_hash(OUT/"grid.csv"), baseline_sha256=file_hash(OUT/"baseline.csv"))
    freeze(OUT/"frozen.json", lock)
    print(chosen, flush=True)


if __name__ == "__main__":
    main()
