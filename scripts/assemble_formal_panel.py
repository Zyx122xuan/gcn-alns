"""Assemble and lock the preregistered formal panel.

This module deliberately has no solver imports.  It constructs the 255-case
primary panel and the independent 30-case large appendix, then emits the
canonical lock consumed by ``run_formal.py`` and ``run_ablation.py``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from gcnalns.config import load_config
from gcnalns.data import formal_pools, real_inputs, synthetic
from gcnalns.data.instance_builder import build_instance, instance_to_dict
from gcnalns.utils.provenance import content_hash, file_hash

FROZEN = "aee2a1b9602ed02529bcdc8331ac0bd913e0a52b"
BUILD_FP = "0ee2b529b2680f3a36ef58a6b3a7a6539fd4b09f23c781050accbd06e342dbcf"
METHOD_FP = "61f331ebb8f9b359818c0ec7dd944fb6087f928e6f7059f6fdd7426b078f6817"
CONFIG_SHA = "037e432050479472c1e057f73c2bc059584dc97cf88c7b94dda05db8e283a89a"
BUILD_CHAIN = [
    "tools/prepare_real.py", "scripts/v5_real_medium.py", "scripts/v5_medium.py",
    "src/gcnalns/data/real_inputs.py", "src/gcnalns/data/instance_builder.py",
    "src/gcnalns/data/synthetic.py", "src/gcnalns/data/formal_pools.py",
    "src/gcnalns/config.py", "src/gcnalns/data/dax_parser.py", "src/gcnalns/data/layering.py",
    "src/gcnalns/data/links.py", "src/gcnalns/data/sla.py", "src/gcnalns/utils/provenance.py",
    "src/gcnalns/core/dag.py", "src/gcnalns/core/model.py", "src/gcnalns/core/schedule_eval.py",
    "src/gcnalns/algorithms/heft.py",
]
W = {"low": [138, 143, 166], "medium": [133, 159, 180], "high": [177, 179, 188]}
FAMILIES = ["Montage", "CyberShake", "Epigenomics", "LIGO", "SIPHT"]
SCENARIOS = ["tight", "medium", "loose"]
SLA_INDEX = {s: i for i, s in enumerate(SCENARIOS)}
REAL_FILES = {
    "small": ["Montage_50.xml", "CyberShake_50.xml", "Epigenomics_46.xml", "Inspiral_50.xml", "Sipht_60.xml"],
    "medium": ["Montage_100.xml", "CyberShake_100.xml", "Epigenomics_100.xml", "Inspiral_100.xml", "Sipht_100.xml"],
    "large": ["Montage_1000.xml", "CyberShake_1000.xml", "Epigenomics_997.xml", "Inspiral_1000.xml", "Sipht_1000.xml"],
}
LOADS = ["low", "medium", "high"]
EXCLUDED = {0, 6, 7, 10, 15, 21, 26, 33, 49, 54, 57, 63, 66, 72, 74, 78, 84, 87, 90, 102, 107, 111, 112, 117, 126, 131, 136, 140, 141, 145, 147, 150, 156, 163, 164, 168, 169, 170, 171, 174, 175, 183, 184, 185, 186, 190, 191}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def git_blob(commit: str, path: str) -> bytes:
    return subprocess.check_output(["git", "cat-file", "blob", f"{commit}:{path}"], cwd=ROOT)


def fingerprint(mapping: dict[str, str]) -> str:
    return sha(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode())


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def check_build_chain() -> dict[str, str]:
    # Use Git blobs so a local checkout cannot silently change the registered
    # build chain before the first formal instance is built.
    digests = {p: sha(git_blob(FROZEN, p)) for p in BUILD_CHAIN}
    require(fingerprint(digests) == BUILD_FP, "build-chain fingerprint mismatch before construction")
    # The registered value is defined over Git raw blob bytes.  The checkout
    # may apply the repository's line-ending filter, so the Git object is the
    # authoritative pre-build check.
    return digests


def check_public_windows(cfg) -> tuple[dict[int, dict], dict]:
    index = Path("data/real/alibaba_windows.csv")
    rows = list(csv.DictReader(index.open(encoding="utf8")))
    by_window = {int(r["window"]): r for r in rows}
    require(len(by_window) == len(rows), "duplicate public window index")
    expected = {"low": [138, 143, 166], "medium": [133, 159, 180], "high": [177, 179, 188]}
    for tier, hours in expected.items():
        for h in hours:
            r = by_window.get(h)
            require(r is not None and r["tier"] == tier and int(r["eligible"]) >= 500,
                    f"public window credential failed: {tier}/{h}")
            require(h not in EXCLUDED and all(abs(h - x) >= 2 for x in EXCLUDED),
                    f"window exclusion/spacing failed: {h}")
    require(expected == W, "window table drift")
    manifest = json.loads(Path("data/real/alibaba_manifest.json").read_bytes())
    require(manifest["cache_sha256"] == file_hash(formal_pools.CACHE), "P3 cache digest mismatch")
    require(manifest["config"] == cfg.get("real_v1.trace"), "P3 trace configuration mismatch")
    return by_window, manifest


def file_info(path: Path, group: str, raw: bytes) -> dict:
    d = json.loads(raw)
    m = d["meta"]
    wf = dict(tasks=d["tasks"], edges=sorted(d["edges"]), data=d["data"])
    return dict(iid=d["iid"], group=group, path=path.as_posix(), sha=sha(raw), n=len(d["tasks"]),
                workflow=m["workflow_type"], sla=m["sla_scenario"], load=m["load"], window=m.get("window"),
                seed=m["seed"], dag_seed=m.get("dag_seed"), rep=m.get("rep"), role=m.get("role"),
                source_file=m.get("file"), source_hash=m.get("sha256"), workflow_sha256=content_hash(wf),
                resource_sha256=content_hash(d["nodes"]), content_sha256=content_hash(dict(workflow=wf, nodes=d["nodes"])),
                snapshot=content_hash([m.get("window"), m.get("machine_ids", d["nodes"])]),
                machine_set=content_hash([m.get("window"), sorted(m.get("machine_ids", d["nodes"]))]), offsets=[200, 201, 202])


def compact_write(path: Path, obj: dict) -> bytes:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8") + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def assemble() -> tuple[list[dict], dict]:
    build = check_build_chain()
    cfg = load_config("config/frozen/rc_alns_v12_r3.yaml")
    require(file_hash("config/frozen/rc_alns_v12_r3.yaml") == CONFIG_SHA, "frozen config digest mismatch")
    public, manifest = check_public_windows(cfg)
    p5 = json.loads(Path("results/real_v1/p5/frozen.json").read_bytes())
    require(p5["bounds"] == [0.5, 1.5] and p5["floor"] == 2.0, "P5 frozen bounds drift")
    refs, bounds = p5["references"], p5["bounds"]
    pools, pool_manifest = formal_pools.read_formal_pools(cfg, W, role="unused")
    require(pool_manifest == manifest, "formal pool manifest mismatch")
    for tier, hours in W.items():
        for h in hours:
            pool = pools[h]
            require(len(pool) >= 500 and pool.machine_id.is_unique and list(pool.machine_id) == sorted(pool.machine_id),
                    f"pool isolation failed for {tier}/{h}")
            require(set(pool.tier) == {tier} and set(pool.role) == {"unused"}, f"pool label failed for {h}")

    options = dict(cap_ref=refs, bounds=bounds, fd_source="trace1", capacity_mode="hybrid")
    out = Path("results/formal_panel/instances")
    out.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []
    records: list[dict] = []
    primary_specs = []
    for scale in ("small", "medium"):
        reps = {"small": {"low": 3, "medium": 3, "high": 3}, "medium": {"low": 1, "medium": 2, "high": 1}}
        for i, workflow in enumerate(FAMILIES):
            for j, load in enumerate(LOADS):
                nrep = reps[scale][load]
                for rep in range(nrep):
                    q = 9 * i + 3 * j + rep if scale == "small" else 45 + 4 * i + [0, 1, 3][j] + rep
                    window = W[load][(i + rep) % 3]
                    key = dict(role="formalv2", scale=scale, load=load, window=window, seed=101000000 + q,
                               file=REAL_FILES[scale][i], rep=rep)
                    primary_specs.append((0 if scale == "small" else 1, i, j, rep, key))
    for _, i, j, rep, key in primary_specs:
        base = real_inputs.base_case(cfg, key, pools, manifest, refs, bounds, sampling="cluster", fd_source="trace1", capacity_mode="hybrid")
        for scenario in SCENARIOS:
            inst = real_inputs.apply_scenario(base, scenario, p5)
            data = instance_to_dict(inst, materialize_links=True, cfg=cfg)
            path = out / f"{inst.iid}.json"
            compact_write(path, data)
            records.append(file_info(path, "small" if inst.meta["scale"] == "small" else "real_medium", path.read_bytes()))
    # Synthetic medium: one fixed SLA scenario per graph/resource snapshot.
    for i, workflow in enumerate(FAMILIES):
        for j, load in enumerate(LOADS):
            for b in range(4):
                u = 12 * i + 4 * j + b
                scenario = SCENARIOS[(i + j + b) % 3]
                window = W[load][(2 * i + b + j) % 3]
                seed = 102000000 + u
                key = dict(role="formalv2", scale="medium", load=load, window=window, seed=seed,
                           dag_seed=103000000 + u, rep=b, file=None)
                machines = real_inputs.draw(cfg, pools[window], 150, seed, "cluster")
                meta = real_inputs.case_meta(key, machines, manifest, options, "cluster")
                meta.update(data_source="synthetic_dag+alibaba_v2018", cluster_cap=5, role="formalv2", file=None, sha256=None)
                raw = synthetic.generate_raw_workflow(workflow, 100, 103000000 + u)
                iid = f"formalv2_syn_{workflow}_medium_{load}_{scenario}_{b}"
                inst = build_instance(raw, machines, cfg, iid, scenario, meta=meta, node_options=options)
                data = instance_to_dict(inst, materialize_links=False, cfg=cfg)
                require(len(data["tasks"]) == 100 and len(data["nodes"]) == 150, f"synthetic size failed {iid}")
                path = out / f"{iid}.json"
                compact_write(path, data)
                records.append(file_info(path, "medium60", path.read_bytes()))

    # Independent large appendix, 15 real and 15 synthetic cases.
    for i, workflow in enumerate(FAMILIES):
        for s, scenario in enumerate(SCENARIOS):
            v = 3 * i + s
            load, window = "medium", W["medium"][(i + s) % 3]
            key = dict(role="formalv2large", scale="large", load=load, window=window, seed=104000000 + v,
                       file=REAL_FILES["large"][i], rep=s)
            base = real_inputs.base_case(cfg, key, pools, manifest, refs, bounds, sampling="cluster", fd_source="trace1", capacity_mode="hybrid")
            inst = real_inputs.apply_scenario(base, scenario, p5)
            path = out / f"{inst.iid}.json"
            compact_write(path, instance_to_dict(inst, materialize_links=False, cfg=cfg))
            records.append(file_info(path, "real_large", path.read_bytes()))
            seed = 105000000 + v
            machines = real_inputs.draw(cfg, pools[window], 500, seed, "cluster")
            key2 = dict(role="formalv2large", scale="large", load=load, window=window, seed=seed, dag_seed=106000000 + v, rep=s, file=None)
            meta = real_inputs.case_meta(key2, machines, manifest, options, "cluster")
            meta.update(data_source="synthetic_dag+alibaba_v2018", cluster_cap=5, role="formalv2large", file=None, sha256=None)
            raw = synthetic.generate_raw_workflow(workflow, 500, 106000000 + v)
            iid = f"formalv2large_syn_{workflow}_medium_{scenario}"
            inst = build_instance(raw, machines, cfg, iid, scenario, meta=meta, node_options=options)
            path = out / f"{iid}.json"
            compact_write(path, instance_to_dict(inst, materialize_links=False, cfg=cfg))
            records.append(file_info(path, "synthetic_large", path.read_bytes()))

    primary = [r for r in records if not r["group"].endswith("_large")]
    large = [r for r in records if r["group"].endswith("_large")]
    require(len(primary) == 255 and len(large) == 30, "panel count mismatch")
    require(len({r["iid"] for r in records}) == len(records), "duplicate instance ID")
    require(len({r["sha"] for r in records}) == len(records), "duplicate serialized instance")
    require(Counter(r["group"] for r in primary) == Counter({"small": 135, "real_medium": 60, "medium60": 60}), "primary strata mismatch")
    require(Counter(r["group"] for r in large) == Counter({"real_large": 15, "synthetic_large": 15}), "large strata mismatch")
    # All three real SLA variants may share one snapshot.  Synthetic snapshots
    # and workflows must be unique, and no generated formal ID may overlap any
    # registered development instance.
    real = [r for r in records if r["role"] in ("formalv2", "formalv2large") and r["source_file"]]
    syn = [r for r in records if not r["source_file"]]
    require(len({r["snapshot"] for r in syn}) == len(syn), "synthetic snapshot collision")
    require(len({r["workflow_sha256"] for r in syn if not r["group"].endswith("_large")}) == 60, "synthetic workflow collision")
    require(len({r["workflow_sha256"] for r in syn if r["group"].endswith("_large")}) == 15, "large synthetic workflow collision")
    require(all(r["seed"] >= 101000000 for r in records), "seed range")
    require({r["group"] for r in records} == {"small", "real_medium", "medium60", "real_large", "synthetic_large"}, "group set")

    # Fixed order is source, workflow index, SLA index, load, rep/b, ID.
    def order(r):
        m = r["iid"]
        large = r["group"].endswith("_large")
        source = 3 if large and r["group"] == "real_large" else 4 if large else 0 if r["group"] == "small" else 1 if r["group"] == "real_medium" else 2
        wi = next((i for i, w in enumerate(FAMILIES) if w in m), 99)
        s = SLA_INDEX[r["sla"]]
        j = LOADS.index(r["load"])
        return source, wi, s, j, r.get("rep") if r.get("rep") is not None else 99, m
    records.sort(key=order)
    cases = records

    # Development credentials from the preregistration are retained verbatim.
    cred = json.loads(Path("results/prereg_draft_v3/metadata_v3_1.json").read_bytes())
    require(cred["windows"]["intersections"] == {"train_val": [], "preview": [], "original": [], "second": []}, "window intersection credential")
    credential = {"windows": W, "public_index_sha256": file_hash("data/real/alibaba_windows.csv"),
                  "cache_sha256": manifest["cache_sha256"], "trace_config": manifest["config"],
                  "p5_frozen_sha256": file_hash("results/real_v1/p5/frozen.json"),
                  "metadata_v3_1_sha256": file_hash("results/prereg_draft_v3/metadata_v3_1.json"),
                  "excluded_hours": sorted(EXCLUDED), "p4_overlap": cred["windows"]["p4_overlap"],
                  "builder_commit": "5ca0755d0af939d2d323ab09bdec8d072246367e", "build_chain": build}
    cases_hash = content_hash(cases)
    return cases, {"credential": credential, "cases_hash": cases_hash}


def main() -> None:
    cases, extra = assemble()
    import gcnalns.algorithms.rc_alns_b_v12 as rc
    from gcnalns.config import load_config as lc
    from gcnalns.utils.provenance import content_hash as ch
    from scripts.run_formal import code_id
    from gcnalns.ablations import v12
    identity = code_id()
    abl_files = ["scripts/run_ablation.py", "src/gcnalns/ablations/v12.py", v12.MAIN.as_posix(), *(v12.path(k).as_posix() for k in v12.CHANGES)]
    ablation_identity = {"files": {p: sha(git_blob("HEAD", p)) for p in abl_files},
                         "ablation_diffs": {k: v12.check(k)[1] for k in v12.CHANGES}}
    lock = {"schema": 1, "kind": "formal", "identity": identity,
            "cases_sha256": extra["cases_hash"], "cases": cases,
            "ablations": ablation_identity, "assembly": extra["credential"],
            "read_only_entry": "src/gcnalns/data/formal_pools.py:read_formal_pools",
            "runner": "scripts/run_formal.py", "ablation_runner": "scripts/run_ablation.py",
            "method": "src/gcnalns/algorithms/rc_alns_b_v12.py",
            "analysis": "scripts/analyze_formal.py", "generated_by": "scripts/assemble_formal_panel.py"}
    path = Path("results/formal_panel/lock.json")
    compact_write(path, lock)
    compact_write(Path("results/formal_panel/assembly_credentials.json"), extra["credential"])
    print(json.dumps({"cases": len(cases), "primary": 255, "large": 30, "cases_sha256": extra["cases_hash"], "lock": path.as_posix()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
