"""Isolated P5 wall-time probe. Never evaluates the protocol test split or exports quality."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import pandas as pd

from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.gcn_alns import GCNALNS
from gcnalns.config import load_real_config
from gcnalns.core.recovery import verify
from gcnalns.data.dax_parser import parse_with_metadata
from gcnalns.data.instance_builder import build_instance
from gcnalns.data.links import get_factory
from gcnalns.data.real_inputs import CACHE, DAX, apply_scenario, draw
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import file_hash, write_manifest


OUT = Path("results/real_v1/p5")
MODEL = Path("results/independent_v1/gcn_model.pt")


def probe(item):
    scale, steps, method, calibrated = item
    path = OUT/("timing_frozen" if calibrated else "timing")/f"{scale}_{method.name}.json"
    if path.exists():
        return load_json(path)
    cfg = load_real_config()
    lock = load_json(OUT/"precheck.json")
    cfg["alns"]["max_iter"] = steps
    size = cfg["scales"]["resource_nodes"][scale]
    pool = pd.read_parquet(CACHE, filters=[("role","==","preview"), ("tier","==","medium"),
                                          ("reason","==","eligible")]).sort_values("machine_id")
    assert pool.window.nunique() == 1 and file_hash(CACHE) == lock["cache"]
    seed = cfg.get("real_v1.protocol.seed")+30000
    rows = draw(cfg, pool, size, seed)
    name = next(x for x in cfg.get("real_v1.protocol.files")[scale] if x.startswith("Inspiral"))
    raw, meta = parse_with_metadata(DAX/name)
    meta.update(data_source="pegasus_dax+alibaba_v2018", seed=seed, window=rows[0]["window"],
                raw=load_json(CACHE.with_name("alibaba_manifest.json"))["raw"],
                start_s=rows[0]["start_s"],end_s=rows[0]["end_s"])
    inst = build_instance(raw, rows, cfg, f"time_{scale}_real", "tight", meta,
                          node_options=dict(cap_ref=lock["references"],bounds=lock["bounds"]))
    if calibrated:
        inst = apply_scenario(inst, "tight", load_json(OUT/"frozen.json"))
    if method is GCNALNS:
        import torch
        torch.set_num_threads(1)
        solver = method(cfg, seed=seed, model_path=str(MODEL))
    else:
        solver = method(cfg, seed=seed)
    # Only time the original calls. No change to candidate selection or verification.
    full = solver._full_eval
    timings = []
    def timed(*args, **kwargs):
        t = perf_counter()
        result = full(*args, **kwargs)
        timings.append(perf_counter()-t)
        return result
    solver._full_eval = timed
    t = perf_counter()
    sol = solver.schedule(inst)
    elapsed = perf_counter()-t
    print(scale, method.name, "schedule", elapsed, "internal", timings, flush=True)
    t = perf_counter()
    verify(inst, sol, get_factory(inst, cfg), cfg)
    final = perf_counter()-t
    record = dict(scale=scale, algorithm=method.name, iterations=steps, workers=4 if calibrated else 6, schedule_s=elapsed,
                  internal_verify_s=timings, final_verify_s=final, gcn_s=getattr(solver,"gcn_infer_time",0),
                  seed=seed, window=meta["window"], file=name, sha256=meta["sha256"],
                  checkpoint_proxy=file_hash(MODEL) if method is GCNALNS else None)
    write_manifest(record,path)
    print(scale,method.name,"verification",final,flush=True)
    return record


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrated",action="store_true")
    calibrated = parser.parse_args().calibrated
    sizes = [("medium",1000),("small",1000)] if calibrated else [("large",3),("medium",30),("small",100)]
    with ProcessPoolExecutor(max_workers=2*len(sizes)) as executor:
        list(executor.map(probe, [(s,n,m,calibrated) for s,n in sizes
                                  for m in (ALNS,GCNALNS)]))
