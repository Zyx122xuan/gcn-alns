"""Run v4 cost diagnostics on the allowlisted learning splits. No src changes."""
import math
import random
import time
from copy import deepcopy
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scripts.v4_cost_inputs import (ROOT, CFG, MODEL3, PROTOCOL3, SOURCE, load_config, code_version,
                                    load_json, write_manifest, file_hash, content_hash)
from gcnalns.experiments.runner import make_scheduler, _worker_init
from gcnalns.data.instance_builder import load_instance
from gcnalns.core.schedule_eval import exec_time
from gcnalns.eval.metrics import evaluate

WORKERS = 28
CHECK = (100,200,500,1000)
METHODS = ("ALNS","GCN-ALNS","long")
LONG_OFFSETS = (10001,10002,10003,10004,10005)
RUNS = ROOT/"verified"


def configuration(method):
    cfg = deepcopy(load_config(CFG))
    cfg["alns"].update(verification_cache=True, worst_node_removal=False,
                       max_iter=10000 if method=="long" else 1000,
                       restarts=33 if method=="long" else 2)
    return cfg


class History:
    """Read-only hooks. ALNS._full_eval is called only on warm/current/restart proposals."""
    def __init__(self, solver):
        self.steps = 0
        self.improvements = []
        self.winner = None
        self.last_cost = None
        self.kicks = 0
        destroy, full, restart = solver._destroy, solver._full_eval, solver._restart_solution

        def mark(*args, **kwargs):
            self.steps += 1
            return destroy(*args, **kwargs)

        def observe(*args, **kwargs):
            res, cost = full(*args, **kwargs)
            if res.feasible and (not self.improvements or cost < self.improvements[-1][1]):
                self.improvements.append((self.steps,cost))
                self.winner = args[1].clone()
            if res.feasible:
                self.last_cost = cost
            return res, cost

        def kick(*args, **kwargs):
            self.kicks += 1
            return restart(*args, **kwargs)

        solver._destroy, solver._full_eval, solver._restart_solution = mark, observe, kick

    def best(self, at):
        return next((c for s,c in reversed(self.improvements) if s <= at), None)


def components(inst, sol, result):
    nodes = inst.continuum.nodes
    primary, backup = 0.,0.
    for i, replicas in sol.placement.items():
        for pos,k in enumerate(replicas):
            value = nodes[k].cost_coef*exec_time(inst,i,k)
            if pos:
                backup += value
            else:
                primary += value
    parts = dict(primary=primary, backup=backup, comm=result["cost_comm"],
                 reserve=result["cost_reserve"], recovery=result["cost_recovery"])
    assert math.isclose(primary+backup, result["cost_compute"], rel_tol=1e-11)
    assert math.isclose(sum(parts.values()), result["cost_total"], rel_tol=1e-11)
    return parts


def run(task):
    entry, method, rep = task
    assert entry["group"] in ("small","medium","validation") and method in METHODS
    assert entry["group"] != "validation" or method != "long"
    folder = RUNS/entry["group"]
    path = folder/f"{entry['iid']}_{method}_{rep}.json"
    if path.exists():
        data = load_json(path)
        assert (data["iid"], data["method"], data["rep"], data["sha"]) == (entry["iid"],method,rep,entry["sha"])
        return entry["group"], method, path.name, file_hash(path)
    assert file_hash(entry["path"]) == entry["sha"]
    cfg = configuration(method)
    offset = rep
    if method == "long":
        offset = LONG_OFFSETS[rep]
    assert cfg["alns"]["no_improve_stop"] == 300
    inst = load_instance(entry["path"],cfg)
    assert inst.iid == entry["iid"]
    name = "ALNS" if method == "long" else method
    solver = make_scheduler(name,cfg,seed=offset,model_path=str(MODEL3))
    assert (solver.max_iter,solver.restarts)==((10000,33) if method=="long" else (1000,2))
    trace = History(solver)
    start = time.perf_counter()
    sol = solver.schedule(inst)
    assert solver._verification_cache is None
    result = evaluate(inst,sol,cfg,name,scheduler=solver,rep=offset)
    elapsed = time.perf_counter()-start
    assert (trace.steps == 10000 if method == "long" else 900 <= trace.steps <= 1000)
    assert bool(trace.improvements) == bool(result["found_feasible"])
    if trace.improvements:
        assert result["feasible"] and trace.last_cost == result["cost_total"]
    best = trace.winner if trace.winner is not None else sol
    check = result if best is sol else evaluate(inst,best,cfg,name,scheduler=solver,rep=offset)
    if trace.improvements:
        assert check["feasible"] and trace.improvements[-1][1] == check["cost_total"]
    elif check["feasible"]:
        # Final-only feasible fallback. Not counted at any earlier checkpoint.
        trace.improvements.append((trace.steps,check["cost_total"]))
    parts = components(inst,sol,result)
    best_parts = {"best_"+k:v for k,v in components(inst,best,check).items()}
    deploy = dict(placement=sol.placement, mode=sol.mode, order=sol.order, meta=sol.meta)
    row = dict(**entry, rep=rep, method=method, seed_alns=cfg["seeds"]["alns"]+offset,
               steps=trace.steps, restarts=trace.kicks, hits=solver.verification_hits,
               misses=solver.verification_misses, seconds=elapsed, first=trace.improvements[0][0] if trace.improvements else None,
               feasible=result["feasible"], cost=result["cost_total"], rmax=result["r_max"],
               active_all=result["cost_backup"], solution=content_hash(deploy),
               **parts, **{f"t{x}":trace.best(x) for x in CHECK},
               **best_parts, best_cost=check["cost_total"], best_rmax=check["r_max"],
               final_only=bool(check["feasible"] and not result["found_feasible"]),
               improvements=trace.improvements, deployment=deploy,
               best_deployment=dict(placement=best.placement,mode=best.mode,order=best.order))
    write_manifest(row,path)
    return entry["group"], method, path.name, file_hash(path)


def jobs(info):
    randomizer = random.Random(20261215)
    batches = {}
    for group,methods in [("validation",METHODS[:2]),("medium",METHODS),("small",METHODS)]:
        for m in methods:
            batch = [(e,m,i) for e in info["entries"] if e["group"]==group for i in range(5)]
            randomizer.shuffle(batch)
            batches[group,m] = batch
    slow = batches.pop(("medium","long"))
    short = batches.pop(("validation","ALNS")) + batches.pop(("validation","GCN-ALNS"))
    randomizer.shuffle(short)
    rest = [t for batch in batches.values() for t in batch]
    randomizer.shuffle(rest)
    # Interleave the large jobs with short jobs and avoid a tail of single-worker long runs.
    t = slow[:14] + short
    for i,s in enumerate(slow[14:]):
        t.append(s)
        t.extend(rest[i*27:(i+1)*27])
    t.extend(rest[len(slow[14:])*27:])
    assert len(t) == 3600 and len({(e["iid"],m,i) for e,m,i in t}) == len(t)
    return t


def checked_inputs():
    info = load_json(ROOT/"inputs.json")
    assert info["source"] == code_version()["sha256"] == SOURCE
    assert file_hash(CFG) == info["config"] and file_hash(MODEL3) == info["model"]
    assert info["inputs"] == content_hash(info["entries"])
    for e in info["entries"]:
        group = e["group"]
        parent = {"small":PROTOCOL3.parent/"train", "validation":PROTOCOL3.parent/"val",
                  "medium":ROOT/"instances", "large":ROOT/"instances"}[group]
        assert Path(e["path"]).resolve().parent == parent.resolve()
        if group != "large":
            assert file_hash(e["path"]) == e["sha"]
    return info


def main():
    info = checked_inputs()
    spec = dict(source=SOURCE, config=file_hash(CFG), model=file_hash(MODEL3), script=file_hash(__file__),
                inputs=info["inputs"],workers=WORKERS, normal=1000, long=10000, long_restarts=33,
                long_offsets=list(LONG_OFFSETS),cache=True, checkpoints=list(CHECK))
    dest = ROOT/"verified_manifest.json"
    if dest.exists():
        assert load_json(dest)["spec"] == spec
    else:
        write_manifest(dict(spec=spec,git=code_version()["git_commit"],start=time.time()),dest)
    for group in ("small","medium","validation"):
        (RUNS/group).mkdir(exist_ok=True,parents=True)
    (RUNS/".gitignore").write_text("*\n")
    errors=[]
    tasks = jobs(info)
    files, counts = {}, Counter()
    start = time.perf_counter()
    with ProcessPoolExecutor(WORKERS,initializer=_worker_init) as pool:
        futures = [pool.submit(run,t) for t in tasks]
        try:
            for f in as_completed(futures):
                if f.exception():
                    import traceback
                    traceback.print_exception(f.exception())
                    e,m,i=tasks[futures.index(f)]
                    errors.append([e["iid"],m,i])
                    print("Failed",errors[-1],flush=True)
                    continue
                g,m,key,digest = f.result()
                files[key] = digest
                counts[g+"_"+m] += 1
                if len(files) % 25 == 0 or len(files)==1 or m=="long" and g=="medium":
                    print(len(files), round(time.perf_counter()-start,1), dict(counts),flush=True)
        except BaseException:
            import traceback
            traceback.print_exc()
            for other in futures:
                other.cancel()
            raise
    assert not errors and len(files)==len(tasks), errors
    write_manifest(dict(spec=spec,seconds=time.perf_counter()-start,files=dict(sorted(files.items()))),ROOT/"complete.json")


if __name__ == "__main__":
    main()
