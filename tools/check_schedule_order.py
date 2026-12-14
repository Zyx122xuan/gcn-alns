"""Replay report A2 with real_v1 order. Run as python -m tools.check_schedule_order."""
import sys
from pathlib import Path

import pandas as pd

from gcnalns.algorithms.heft import HEFT, PEFT, _greedy_eft_place
from gcnalns.config import load_real_config
from gcnalns.core.dag import schedule_order
from gcnalns.core.model import Instance
from gcnalns.core.schedule_eval import check_resource_feasibility, compute_schedule
from gcnalns.data.instance_builder import build_workflow
from gcnalns.data.links import build_continuum
from gcnalns.utils.provenance import code_version, file_hash, write_manifest
from tools.preview_real_capacity import preview_cases


def observe(scheduler, inst):
    """Read actual placement EFTs before the frame disappears, without editing the solver."""
    captured = {}

    def record(frame, event, arg):
        if event == "return" and frame.f_code is _greedy_eft_place.__code__:
            captured.update({k: frame.f_locals[k].copy() for k in ("finish", "task_order")})

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        sol = scheduler.schedule(inst)
    finally:
        sys.setprofile(previous)
    return sol, captured["finish"], captured["task_order"]


def audit(methods=(HEFT, PEFT)):
    cfg = load_real_config()
    for _, key, sample, nodes, workflows, manifest, cap_ref, _ in preview_cases():
        continuum, factory = build_continuum(nodes, cfg, materialize=True)
        for raw, meta in workflows:
            iid = f"preview_{raw['name']}_{key['tier']}_{key['method']}_real"
            inst = Instance(iid, build_workflow(raw, cfg), continuum, 0, 0,
                            {**meta, **key, "data_source": "pegasus_dax+alibaba_v2018",
                             "raw": manifest["raw"], "start_s": int(sample.start_s.iloc[0]),
                             "end_s": int(sample.end_s.iloc[0])})
            for algorithm in methods:
                sol, finish, order = observe(algorithm(cfg), inst)
                result = compute_schedule(inst, sol, factory, cfg)
                if finish.keys() != inst.workflow.tasks.keys() or finish.keys() != result.eff_finish.keys():
                    raise ValueError(f"Incomplete timings for {iid}")
                diffs = {t: abs(finish[t] - result.eff_finish[t]) for t in finish}
                yield dict(**key, iid=iid, workflow=raw["name"], file=meta["file"], sha256=meta["sha256"],
                           algorithm=algorithm.name, tasks=len(finish), cap_ref=cap_ref,
                           order_matches=order == schedule_order(inst.workflow, cfg),
                           different_tasks=sum(not d < 1e-9 for d in diffs.values()),
                           max_error_s=max(diffs.values()), placement_s=max(finish.values()),
                           makespan_s=result.cmax, cmax_error_s=abs(max(finish.values())-result.cmax),
                           resource_ok=check_resource_feasibility(inst, sol))


def main():
    out = Path("results/real_v1/order_fix")
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(audit())
    old_path = out.parent / "preview_v2/heft.csv"
    old = pd.read_csv(old_path).rename(columns={"makespan_s": "topo_s"})
    keys = ["iid", "window", "seed", "sha256", "tasks"]
    for method, records in runs.groupby("algorithm"):
        if method == "HEFT":
            records = records.merge(old[keys + ["topo_s"]], on=keys, validate="one_to_one")
            if len(records) != 60 or not records.max_error_s.lt(1e-9).all():
                raise ValueError("HEFT timing regression")
        records.to_csv(out / f"{method.lower()}.csv", index=False)
        print(method, len(records), records.tasks.sum(), records.order_matches.sum(),
              records.different_tasks.sum(), records.max_error_s.max(),
              records.cmax_error_s.ge(1e-9).sum(), records.resource_ok.sum())
    write_manifest(dict(code_sha256=code_version()["sha256"], order=load_real_config()["schedule"],
                        old_sha256=file_hash(old_path), script_sha256=file_hash(__file__),
                        cache_manifest_sha256=file_hash("data/real/alibaba_manifest.json")),
                   out / "manifest.json")


if __name__ == "__main__":
    main()
