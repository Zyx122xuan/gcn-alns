"""Development only. Run from the repository root with PYTHONPATH=src;."""
import csv
import json
import multiprocessing as mp
import os
import platform
import random
import socket
import time
import traceback
from pathlib import Path
from unittest.mock import patch

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
import pyarrow
from gcnalns.algorithms import ra_repair
from gcnalns.algorithms.alns import solver as alns
from gcnalns.algorithms.base import topo_node_order
from gcnalns.config import FROZEN_CONFIG_PATH, REPO_ROOT, load_config
from gcnalns.core.recovery import verify
from gcnalns.data.instance_builder import instance_to_dict
from gcnalns.data.real_inputs import base_case, apply_scenario, read_pools
from gcnalns.experiments import budget_panel
from gcnalns.experiments.budget_panel import CONFIG_SHA, RATES, Clock, Cutoff, check, fresh, exact
from gcnalns.experiments.run_budget_v2c import (
    RC, EXACT, RA, METHODS, SLAS, WORKERS, THREADS, CAL, physical_cores,
    CountedExact, rc_rows, reactive_rows, write_json, write_csv,
)
from gcnalns.utils.provenance import file_hash, content_hash, json_safe, instance_record

DEST = Path("results/large_probe_dev")
SYN = Path("data/instances/large")
LOCK = Path("results/real_v1/p5/frozen.json")
WINDOWS = Path("data/real/alibaba_windows.csv")
HOURS = [7, 33, 72]
OFFSET = 400


def entry(path, source, kind, sla):
    data = json.loads(path.read_bytes())
    m = data["meta"]
    rec = instance_record(path)
    check(data["iid"] == path.stem and m["workflow_type"] == kind and m["scale"] == "large"
          and m["sla_scenario"] == sla and m["load"] == "medium" and len(data["nodes"]) == 500,
          "case", path)
    if source == "real":
        check(m["role"] == "train" and m["window"] in HOURS and len(set(m["machine_ids"])) == 500,
              "train snapshot", path)
    else:
        check(len(data["tasks"]) == 500 and path.parent == SYN, "synthetic")
    return dict(iid=path.stem, source=source, workflow=kind, sla=sla, load=m["load"], tasks=len(data["tasks"]),
                nodes=len(data["nodes"]), edges=len(data["edges"]), seed=m["seed"], hour=m.get("window"),
                dax=m.get("file"), dax_sha=m.get("sha256"), imputed=m.get("imputed"),
                snapshot=content_hash([m["window"], m["machine_ids"]]) if source == "real" else None,
                t_ref=m["t_ref"], deadline=data["deadline"], recovery_window=data["recovery_window"],
                alpha=data["deadline"]/m["t_ref"], beta_eff=data["recovery_window"]/m["t_ref"],
                path=path.as_posix(), sha=rec["sha256"], workflow_sha=rec["workflow_sha256"],
                resource_sha=rec["resource_sha256"], content_sha=rec["content_sha256"])


def prepare(cfg):
    kinds = sorted(cfg["workflow_types"])
    check(sorted(p.name for p in SYN.glob("*.json")) ==
          sorted(f"{k}_large_medium_{s}_r0.json" for k in kinds for s in SLAS), "synthetic pool")
    selected = random.Random(2026).sample(kinds, 3)
    check(selected == ["CyberShake", "LIGO", "Montage"], "selection")
    cases = [entry(SYN/f"{k}_large_medium_{s}_r0.json", "synthetic", k, s)
             for k, s in zip(selected, SLAS)]
    with WINDOWS.open(encoding="utf8") as f:
        medium = sorted(int(r["window"]) for r in csv.DictReader(f)
                        if r["tier"] == "medium" and r["role"] == "selected")
    train = medium[:cfg.get("real_v1.protocol.windows.train")]
    check(train == [7, 15, 33, 49, 63, 72] and HOURS == [train[i] for i in (0, 2, 5)], "train only")
    lock = json.loads(LOCK.read_bytes())
    pools, manifest = read_pools(cfg, {"medium": HOURS})
    check(set(pools) == set(HOURS) and lock["cache"] == manifest["cache_sha256"], "resource source")
    check(lock["floor"] == cfg.get("sla.r_floor") == 2 and lock["bounds"] == [0.5, 1.5], "mapping")
    files = dict(zip(cfg["workflow_types"], cfg.get("real_v1.protocol.files.large")))
    for i, (kind, sla, hour) in enumerate(zip(selected, SLAS, HOURS)):
        key = dict(role="train", scale="large", load="medium", window=hour,
                   file=files[kind], rep=0, seed=4100000+i)
        check(all(cfg.get(f"sla.scenarios.{sla}.{a}") == lock["selection"][sla][a]
                  for a in ("alpha","beta")), "frozen SLA")
        base = base_case(cfg, key, pools, manifest, lock["references"], lock["bounds"])
        base.iid = f"devlarge_{kind}_medium_h{hour}_real"
        base.meta["purpose"] = "large_probe_dev"
        inst = apply_scenario(base, sla, lock)
        path = DEST/"inputs"/(inst.iid+".json")
        with path.open("x", encoding="utf8", newline="\n") as f:
            json.dump(instance_to_dict(inst), f, allow_nan=False, separators=(",", ":"))
        cases.append(entry(path, "real", kind, sla))
        print("built", inst.iid, cases[-1]["tasks"], flush=True)
    check(len({e["resource_sha"] for e in cases}) == 6, "resources")
    return cases


def moma(inst, cfg, offset):
    # Same event and cutoff rules as run_budget_v2.search. An empty prefix
    # produces no deployment, without terminating the other two cutoffs.
    s = CountedExact(cfg, seed=offset)
    check((s.pop_size, s.ls) == (50, 20), "original parameters")
    s.counts, s.initial, s.prefix = [], [], (None, float("inf"), False, 0)
    s.initializing = True
    events = []
    clock = s.clock = Clock(inst.workflow.num_tasks)

    def observe(gen, genes, best_gen):
        cpu, _ = clock.read(stop=False)
        s.initializing = False
        if cpu <= clock.limits[-1]:
            winner = (tuple(x.copy() for x in genes) if not events or events[-1][2] != best_gen
                      else events[-1][3])
            events.append((cpu, gen, best_gen, winner))
        if cpu >= clock.limits[-1]:
            raise Cutoff

    try:
        final = s.schedule(inst, on_generation=observe)
    except Cutoff:
        final = None
    end, _ = clock.finish()
    check(s.verifier._verification_cache is None, "cache released")
    rows = []
    for c, limit in zip(RATES, clock.limits):
        cpu, wall = clock.times[limit]
        event = next((e for e in reversed(s.initial+events) if e[0] <= limit), None)
        counts = [v for v in s.counts if v[0] <= limit]
        _, hits, misses = counts[-1] if counts else (0, 0, 0)
        gen = -1
        post = dict(feasible=False, cost=None, solution=None, r_max=None, extra=None,
                    c_base=None, final_cpu=0., final_wall=0.)
        if event is not None:
            _, gen, _, winner = event
            if final is not None and end <= limit:
                sol = final
            else:
                sol = s._decode(*winner)
                sol.order = topo_node_order(inst, sol, cfg)
            post = exact(inst, sol, cfg)
        rows.append(dict(c=c, budget=limit, cpu=cpu, wall=wall, generation=gen,
                         initial_complete=gen >= 0, initial_evals=min(50, len(counts)),
                         iterations=max(0, gen), cache_hits=hits, full_verifications=misses, **post))
    return rows, dict(generations=[e[:3] for e in events], evaluations=s.counts)


def job(task):
    e, method = task
    info = dict(iid=e["iid"], method=method, source=e["source"], workflow=e["workflow"],
                sla=e["sla"], tasks=e["tasks"], offset=OFFSET, rep=0, pid=os.getpid())
    t, w = time.process_time(), time.perf_counter()
    calls = []

    def observer(stage):
        def measured(*args, **kwargs):
            tc, tw = time.process_time(), time.perf_counter()
            result = verify(*args, **kwargs)
            cpu, wall = time.process_time()-tc, time.perf_counter()-tw
            calls.append(dict(stage=stage, cpu=cpu, wall=wall, faults=result.n_faults,
                              **{k:len(v) for k, v in result.by_kind.items()}))
            return result
        return measured

    try:
        check(all(os.environ[k] == "1" for k in THREADS), "threads")
        path = Path(e["path"]).resolve()
        check(path.parent == (SYN if e["source"] == "synthetic" else DEST/"inputs").resolve(),
              "input path")
        inst = fresh(dict(e, path=path))
        cfg = load_config(FROZEN_CONFIG_PATH)
        load_cpu = time.process_time()-t
        # Process-local call-site timers only. No changes to recovery.verify.
        with patch.object(alns, "verify", observer("search")), \
             patch.object(ra_repair, "verify", observer("repair")), \
             patch.object(budget_panel, "verify", observer("final")):
            rows, history = {RC:rc_rows, RA:reactive_rows, EXACT:moma}[method](inst, cfg, OFFSET)
        return dict(info, rows=rows, load_cpu=load_cpu, job_cpu=time.process_time()-t,
                    job_wall=time.perf_counter()-w, calls=calls, **history)
    except Exception:
        return dict(info, error=traceback.format_exc(), calls=calls)


def main():
    check(REPO_ROOT.resolve() == Path.cwd() and file_hash(FROZEN_CONFIG_PATH) == CONFIG_SHA, "root/config")
    cal = json.loads(CAL.read_bytes())
    check(cal["machine"] == content_hash([socket.gethostname(), physical_cores()])
          and cal["workers"] == WORKERS == 26, "calibration")
    (DEST/"inputs").mkdir(exist_ok=False)
    start = time.perf_counter()
    cases = prepare(load_config(FROZEN_CONFIG_PATH))
    todo = [(e, m) for e in cases for m in METHODS]
    random.Random(2026).shuffle(todo)
    write_csv(DEST/"panel.csv", cases)
    write_csv(DEST/"dispatch.csv", [dict(iid=e["iid"], method=m, offset=OFFSET) for e,m in todo])
    run = time.perf_counter()
    print("starting", len(todo), "jobs", flush=True)
    errors = 0
    with (DEST/"journal.jsonl").open("x", encoding="utf8", newline="\n") as f, mp.Pool(WORKERS) as pool:
        for i, record in enumerate(pool.imap_unordered(job, todo, chunksize=1), 1):
            f.write(json.dumps(json_safe(record), separators=(",", ":"), allow_nan=False)+"\n")
            f.flush()
            errors += int("error" in record)
            print(i, record["iid"], record["method"], round(time.perf_counter()-run, 1),
                  record.get("error", "ok"), flush=True)
    write_json(DEST/"execution.json", dict(prep_wall=run-start, wall=time.perf_counter()-run,
               panel_sha=file_hash(DEST/"panel.csv"), script_sha=file_hash(__file__), jobs=len(todo),
               errors=errors, workers=WORKERS, physical=physical_cores(), threads=1, seed=2026, offset=OFFSET,
               python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, pyarrow=pyarrow.__version__,
               calibration=file_hash(CAL), config=CONFIG_SHA, lock=file_hash(LOCK), windows=file_hash(WINDOWS)))
    check(not errors, "job failures", errors)


if __name__ == "__main__":
    main()
