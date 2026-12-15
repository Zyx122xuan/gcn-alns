"""Timing only. No large evaluation results are scored."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
from scripts.v4_cost_inputs import ROOT, CFG, MODEL3, SOURCE, load_config, code_version, load_json, write_manifest, file_hash
from gcnalns.experiments.runner import make_scheduler, _worker_init
from gcnalns.data.instance_builder import load_instance
from gcnalns.eval.metrics import evaluate


def probe(entry,method,steps):
    cfg=load_config(CFG)
    cfg["alns"].update(max_iter=steps, verification_cache=True, worst_node_removal=False)
    assert file_hash(entry["path"])==entry["sha"]
    inst=load_instance(entry["path"],cfg)
    solver=make_scheduler(method,cfg,seed=900,model_path=str(MODEL3))
    old=solver._destroy
    starts=[]
    def mark(*args,**kwargs):
        starts.append(time.perf_counter())
        return old(*args,**kwargs)
    solver._destroy=mark
    start=time.perf_counter()
    sol=solver.schedule(inst)
    end=time.perf_counter()
    evaluate(inst,sol,cfg,method,scheduler=solver,rep=900)
    final=time.perf_counter()
    assert len(starts)==steps
    return dict(iid=inst.iid,method=method,steps=steps,init=starts[0]-start,
                loop=end-starts[0],final=final-end,total=final-start,
                hits=solver.verification_hits,misses=solver.verification_misses)


if __name__=="__main__":
    info=load_json(ROOT/"inputs.json")
    assert code_version()["sha256"]==info["source"]==SOURCE
    assert file_hash(CFG)==info["config"] and file_hash(MODEL3)==info["model"]
    tasks=[]
    for scale,n in [("large",50),("medium",100)]:
        group=[r for r in info["entries"] if r["group"]==scale]
        for i in (0,4,8):
            for method in ("ALNS","GCN-ALNS"):
                tasks.append((group[i],method,n))
    with ProcessPoolExecutor(12,initializer=_worker_init) as pool:
        rows=[]
        for f in as_completed([pool.submit(probe,*t) for t in tasks]):
            rows.append(f.result())
            print(rows[-1],flush=True)
            write_manifest(dict(rows=rows),ROOT/"timing.json")
