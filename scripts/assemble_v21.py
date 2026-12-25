"""Build and lock the v2.1 panels. No solver is imported except HEFT inside build_instance (T_ref).

python -B scripts/assemble_v21.py identity      # source identity, after tuning is committed
python -B scripts/assemble_v21.py development   # RASflow, 6 instances, training windows
python -B scripts/assemble_v21.py register      # PREREGISTERED.json, after the dry run has been checked
python -B scripts/assemble_v21.py formal        # 6 unseen workflows, 207 instances
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from gcnalns.config import load_config
from gcnalns.data import formal_pools, real_inputs
from gcnalns.data.instance_builder import build_instance, instance_to_dict
from gcnalns.data.wfinstances import parse_with_metadata
from scripts import run_v21 as run
from scripts.run_formal import content_hash, file_info, git, require, sha

RAW = Path("data/wfinstances")
SOURCE = "wfcommons/WfInstances@d939d37"
SLAS = ("tight", "medium", "loose")
LOADS = ("low", "medium", "high")
FORMAL_W = {"low": [138, 143, 166], "medium": [133, 159, 180], "high": [177, 179, 188]}
DEV_W = {"medium": [7, 33, 72]}
SEED = {"development": 110000000, "formal": 111000000}
# (tasks, edges, file). Chosen by structure only, see PREREG_ZH.md section 1.
FORMAL = {
    "1000Genome": [(52, 76, "1000genome-chameleon-2ch-100k-001.json"), (104, 152, "1000genome-chameleon-4ch-100k-001.json"),
                   (164, 212, "1000genome-chameleon-4ch-250k-001.json"), (246, 318, "1000genome-chameleon-6ch-250k-001.json")],
    "SoyKB": [(96, 194, "soykb-chameleon-10fastq-10ch-001.json"), (156, 354, "soykb-chameleon-10fastq-20ch-001.json"),
              (176, 374, "soykb-chameleon-20fastq-10ch-001.json")],
    "SRASearch": [(42, 60, "srasearch-chameleon-20a-001.json"), (64, 92, "srasearch-chameleon-30a-001.json"),
                  (84, 122, "srasearch-chameleon-40a-001.json"), (104, 152, "srasearch-chameleon-50a-001.json")],
    "Cycles": [(67, 97, "cycles-chameleon-1l-1c-9p-001.json"), (133, 194, "cycles-chameleon-2l-1c-9p-001.json"),
               (201, 291, "cycles-chameleon-1l-3c-9p-001.json"), (219, 325, "cycles-chameleon-1l-1c-12p-001.json")],
    "RNASeqStar": [(45, 101, "rna-seq-star-deseq2_4sample_notrim_nopca_1contrast_default.json"),
                   (83, 197, "rna-seq-star-deseq2_8sample_notrim_pca_1contrast_default.json"),
                   (117, 285, "rna-seq-star-deseq2_12sample_notrim_nopca_1contrast_additive.json"),
                   (225, 561, "rna-seq-star-deseq2_24sample_notrim_nopca_1contrast_additive.json")],
    "PyPSAEur": [(48, 118, "pypsa-eur-d07-h06-c015-n002.json"), (136, 414, "pypsa-eur-d21-h01-c015-n010.json"),
                 (202, 636, "pypsa-eur-d07-h01-c005-n016.json"), (246, 784, "pypsa-eur-d07-h06-c015-n020.json")],
}
DEVELOPMENT = {"RASflow": [(51, 73, "RASflow-snakemake-n051.json"), (101, 148, "RASflow-snakemake-n101.json")]}


def build(kind, pools, manifest, p5, cfg, out):
    table, windows = (FORMAL, FORMAL_W) if kind == "formal" else (DEVELOPMENT, DEV_W)
    require(p5["bounds"] == [0.5, 1.5] and p5["floor"] == 2.0, "frozen mapping")
    options = dict(cap_ref=p5["references"], bounds=p5["bounds"], fd_source="trace1", capacity_mode="hybrid")
    role, cases, q = ("v21formal" if kind == "formal" else "v21dev"), [], 0
    out.mkdir(parents=True, exist_ok=True)
    for w, (name, graphs) in enumerate(table.items()):
        for g, (n, e, file) in enumerate(graphs):
            raw, details = parse_with_metadata(RAW/file, name)
            require((details["tasks"], details["edges"]) == (n, e) and not details["imputed"]
                    and not details["unknown_sizes"] and not details["stray_inputs"], "source graph", file)
            for load in [x for x in LOADS if x in windows]:
                window, seed = windows[load][(w+g) % 3], SEED[kind]+q
                q += 1
                size = 50 if n < 75 else 150
                scale = "small" if size == 50 else "medium"
                machines = real_inputs.draw(cfg, pools[window], size, seed, "cluster")
                key = dict(role=role, scale=scale, load=load, window=window, seed=seed, rep=g, file=file)
                meta = {**details, **real_inputs.case_meta(key, machines, manifest, options, "cluster"),
                        "data_source": SOURCE+"+alibaba_v2018", "cluster_cap": 5}
                base = build_instance(raw, machines, cfg, f"{role}_{name}_n{n}_{load}_real", meta=meta, node_options=options)
                for sla in SLAS:
                    inst = real_inputs.apply_scenario(base, sla, p5)
                    text = json.dumps(instance_to_dict(inst), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    path = out/f"{inst.iid}.json"
                    path.write_bytes(text.encode("utf8")+b"\n")
                    cases.append(file_info(path.as_posix(), "wf_"+scale, path.read_bytes()))
    return cases, q


def checks(cases, bases, kind):
    require(len(cases) == 3*bases == (207 if kind == "formal" else 6), "panel size", len(cases))
    for key in ("iid", "sha", "path"):
        require(len({r[key] for r in cases}) == len(cases), "duplicate", key)
    require(len({r["snapshot"] for r in cases}) == bases, "repeated snapshot")
    old = json.loads(Path("results/formal_panel/lock.json").read_bytes())["cases"]
    require(not {r["machine_set"] for r in cases} & {r["machine_set"] for r in old}, "snapshot of the first test")
    require(not {r["workflow_sha256"] for r in cases} & {r["workflow_sha256"] for r in old}, "workflow of the first test")


def write_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")+b"\n")


def main():
    kind = sys.argv[1]
    require(kind in ("identity", "development", "register", "formal") and Path.cwd() == ROOT, "usage")
    require(not git("status", "--porcelain").strip(), "working tree is not clean")
    if kind == "identity":
        for p in ("scripts/run_v21.py", "scripts/analyze_v21_formal.py", run.TUNING.as_posix(),
                  "results/v21_formal/PREREG_ZH.md", run.CONF.as_posix()):  # must be committed
            git("cat-file", "blob", "HEAD:"+p)
        write_new(run.IDENTITY, run.fingerprint())
        print(json.loads(run.IDENTITY.read_bytes())["total"])
        return
    cfg = load_config(run.CONF)
    p5 = json.loads(Path("results/real_v1/p5/frozen.json").read_bytes())
    run.provenance()
    if kind == "register":
        blob = lambda p: sha(git("cat-file", "blob", "HEAD:"+p))
        write_new(run.IDENTITY.with_name("PREREGISTERED.json"), dict(
            identity=json.loads(run.IDENTITY.read_bytes())["total"], head=git("rev-parse", "HEAD").decode().strip(),
            preregistration=blob("results/v21_formal/PREREG_ZH.md"), tuning=blob(run.TUNING.as_posix()),
            date=datetime.now().astimezone().isoformat(timespec="seconds")))
        return
    if kind == "formal":
        marker = json.loads(Path("results/v21_formal/PREREGISTERED.json").read_bytes())
        require(marker["identity"] == json.loads(run.IDENTITY.read_bytes())["total"], "preregister first")
        pools, manifest = formal_pools.read_formal_pools(cfg, FORMAL_W, role="unused")
    else:
        pools, manifest = real_inputs.read_pools(cfg, DEV_W)
    require(p5["cache"] == manifest["cache_sha256"], "resource source")
    lock = run.LOCKS[kind]
    cases, bases = build(kind, pools, manifest, p5, cfg, lock.parent/"instances")
    checks(cases, bases, kind)
    write_new(lock, dict(schema=2, kind=kind, identity=json.loads(run.IDENTITY.read_bytes())["total"],
                         source=SOURCE, cases_sha256=content_hash(cases), cases=cases))
    print(kind, len(cases), "instances", sum(r["n"] for r in cases), "tasks; lock", sha(lock.read_bytes()))


if __name__ == "__main__":
    main()
