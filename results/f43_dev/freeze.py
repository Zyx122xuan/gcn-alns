"""Reproduce the preselected V3.3 trajectory under F4.3, without retuning."""
from dataclasses import asdict
import gzip
import hashlib
import json

from dev import HERE, ROOT, cases, save
from gcnalns.algorithms.rc_alns_v33 import RCALNSV33, V33Options
from gcnalns.config import load_f43_config
from gcnalns.utils.provenance import config_hash, content_hash, file_hash
from gcnalns.data.instance_builder import load_instance

ARCHIVE = ROOT / "results/v33_dev/check_f42_02"
IID = "v5_SIPHT_medium_high_tight_3"
SEED = 1101


def versions(plan):
    # Preserve every Python source and the search config, including transitive helpers.
    out = {}
    for path, original in plan["code"].items():
        if path.startswith(("src/", "config/")):
            digest = hashlib.sha256((ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if path.startswith("src/gcnalns/algorithms/") and not path.endswith("/v32_profile.py"):
                assert digest == original, path
            out[path] = dict(solver=original, f43=digest)
    return out


def main():
    assert __debug__
    plan = json.loads((ARCHIVE / "manifest.json").read_bytes())
    job = dict(iid=IID, method="v33", seed=SEED)
    j = plan["jobs"].index(job)
    raw = ARCHIVE / "raw" / f"{j:03d}.json.gz"
    old, = json.loads(gzip.decompress(raw.read_bytes()))
    assert all(old[k] == v for k, v in job.items())
    cfg = load_f43_config()
    assert asdict(V33Options()) == plan["options"]["v33"]
    code = versions(plan)
    case = cases()[IID]
    assert case["group"] == "medium60" and case["sha"] == plan["inputs"][IID]["sha"]
    inst = load_instance(case["path"], cfg)
    solver = RCALNSV33(cfg, seed=SEED, options=V33Options())
    print(IID, SEED, "starting with frozen policy", flush=True)
    final = solver.schedule(inst)
    log = []
    for i, record in enumerate(solver.rounds):
        for t, _, cost, sol, step in record.events:
            layout = dict(placement=sol.placement, mode=sol.mode, order=sol.order)
            log.append(dict(round=i, cpu=t, cost=cost, step=step, backups=sum(sol.mode.values()),
                            source=sol.meta.get("v33_source"), layout=content_hash(layout)))
    length = min(len(old["log"]), len(log))
    assert length > 0 and solver.clock.limits[-1] == 2 * case["n"]
    for index, (a, b) in enumerate(zip(old["log"], log)):
        # CPU timestamps are observations of different executions.
        assert a.keys() == b.keys() and all(a[k] == b[k] for k in a if k != "cpu"), (index, a, b)
    assert code == versions(plan)
    save(HERE / "sources.json", code)
    record = dict(**job, external_retry="file", config_hash=config_hash(cfg),
         archive=raw.relative_to(ROOT).as_posix(), archive_sha256=file_hash(raw), policy=asdict(solver.policy),
         archive_length=len(old["log"]), common_length=length, excluded_fields=["cpu"],
         limit=solver.clock.limits[-1], cpu_s=solver.cpu, iterations=final.meta["v33"]["search_iterations"],
         solution=dict(placement=final.placement, mode=final.mode, order=final.order), log=log)
    target = HERE / "trajectory.json"
    if target.exists():
        previous = json.loads(target.read_bytes())
        for key in ("iid", "method", "seed", "external_retry", "config_hash", "policy", "archive_sha256"):
            assert previous[key] == record[key]
        # Preserve the original measured length and clock on a repeat run.
        for a, b in zip(previous["log"], log):
            assert all(a[k] == b[k] for k in a if k != "cpu")
    else:
        save(target, record)
    print("archive", len(old["log"]), "F4.3", len(log), "matching prefix", length)


if __name__ == "__main__":
    main()
