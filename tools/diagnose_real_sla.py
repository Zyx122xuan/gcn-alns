"""Second validation-only calibration. Never loads a test instance."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import pandas as pd

from gcnalns.config import load_real_config
from gcnalns.data.instance_builder import load_instance
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import file_hash, write_manifest
from tools.calibrate_real import evaluate, TIERS

P5 = Path("results/real_v1/p5")
OUT = Path("results/real_v1/p6/diagnosis")
ALPHAS = [1.15,1.30,1.50,1.75,2.00,3.00]


def classify(row, method):
    base, r = row[method+"_cbase"], row[method+"_rmax"]
    deadline = base+r > row["deadline_s"]+1e-9
    budget = r > row["budget_s"]+1e-9
    if bool(row[method]) != (not deadline and not budget):
        raise ValueError("Non-timing violation")
    def reason(d,b):
        return "both" if d and b else "deadline" if d else "budget" if b else "ok"
    normal = base > row["deadline_s"]+1e-9
    return reason(deadline,budget), ("recovered_only" if deadline and not normal and not budget
                                    else reason(normal,budget))


def main():
    t0 = perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    cfg = load_real_config()
    lock = load_json(P5/"frozen.json")
    for name in ("grid","baseline"):
        assert file_hash(P5/f"{name}.csv") == lock[f"{name}_sha256"]
    # Filter the archived benchmark to val before computing any statistics.
    old = pd.read_csv(P5/"baseline.csv").query("role=='val'").copy()
    frozen = pd.read_csv(P5/"grid.csv")
    clips = pd.read_csv(P5/"protocol_clips.csv").query("role=='test'")
    n,unknown = int(clips["count"].sum()),int(clips.unseen.sum())
    assert len(old)==54 and set(frozen.role)=={"val"}
    paths = sorted(Path("data/protocols/real_v1/val/small").glob("*_tight_real.json"))
    assert len(paths)==18
    jobs, rows = [], []
    for path in paths:
        inst = load_instance(path,cfg)
        inst.iid = inst.iid.replace("_tight_real","_real")
        assert inst.meta["role"]=="val" and inst.meta["sha256"]==lock["dax"][inst.meta["file"]]
        for s in TIERS:
            spec = lock["selection"][s]
            for a in ALPHAS:
                if a==spec["alpha"]:
                    selected = frozen[(frozen.iid==inst.iid)&(frozen.candidate==f"g{spec['index']:02}")]
                    row, = selected.to_dict("records")
                    assert abs(row["t_ref"]-inst.meta["t_ref"])<1e-9 and row["seed"]==inst.meta["seed"]
                    rows.append(dict(row,candidate=s))
                else:
                    jobs.append((inst,s,a,spec["beta"],lock["floor"],200))
    cache = OUT/"resume"
    cache.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=14) as pool:
        pending = {}
        for job in jobs:
            target = cache/f"{job[0].iid}_{job[1]}_{job[2]}.json"
            if target.exists():
                rows.append(load_json(target))
            else:
                pending[pool.submit(evaluate,job)] = target
        for future in as_completed(pending):
            result = future.result()
            write_manifest(result,pending[future])
            rows.append(result)
            if len(rows)%30==0:
                print(len(rows),"/324",flush=True)
    grid = pd.DataFrame(rows).sort_values(["iid","beta","alpha"])
    assert len(grid)==324 and not grid.duplicated(["iid","alpha","beta"]).any()
    grid.to_csv(OUT/"validation.csv",index=False)
    rates = grid.pivot_table(index="alpha",columns="beta",values="ALNS",aggfunc="sum")
    print(rates,flush=True)
    stats, diffs = [], {}
    for j,s in enumerate(TIERS):
        spec = lock["selection"][s]
        beta = spec["beta"]
        diffs[s] = float((rates.loc[ALPHAS[j],beta]-rates.loc[spec["alpha"],beta])/18)
        for name, group in [("original",old[old.candidate==s]),
                            ("frozen",grid[(grid.beta==beta)&(grid.alpha==spec["alpha"])]),
                            ("rollback",grid[(grid.beta==beta)&(grid.alpha==ALPHAS[j])])]:
            assert len(group)==18
            for row in group.to_dict("records"):
                for method in ("ALNS","HEFT"):
                    cause, normal = classify(row,method)
                    stats.append(dict(iid=row["iid"],method=method,stage=name,tier=s,
                                      cause=cause,base_cause=normal,c_base=row[method+"_cbase"],
                                      r_max=row[method+"_rmax"],D=row["deadline_s"],R=row["budget_s"]))
    df = pd.DataFrame(stats)
    df.to_csv(OUT/"reasons.csv",index=False)
    print(df.groupby(["method","stage","tier","cause"]).size().unstack(fill_value=0))
    decision = dict(restore=all(abs(d)<=.1 for d in diffs.values()), paired_delta=diffs,
                    counts=rates.to_dict(), unknown=unknown,nodes=n,workers=14,
                    seconds=perf_counter()-t0,registered=file_hash(OUT.parent/"PLAN_ZH.md"))
    print(decision)
    write_manifest(decision,OUT/"decision.json")


if __name__=="__main__":
    main()
