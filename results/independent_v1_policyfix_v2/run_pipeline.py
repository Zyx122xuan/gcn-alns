"""Freeze, run and audit ONLY the 1,500 corrected homogeneous-policy runs.

Prepare using this file, then run the saved run_pipeline.py. Workers import
the saved source tree, so subsequent work in the repository cannot change a
long-running experiment. Historical results are only read, never overwritten.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE / "source" if (HERE / "source/src/gcnalns").exists() else HERE.parent
sys.path.insert(0, str(SOURCE_ROOT / "src"))

from gcnalns.config import Config, _coerce_inf
from gcnalns.data.protocol import load_protocol
from gcnalns.experiments.runner import _load_existing, run_experiment
from gcnalns.utils.provenance import code_version, content_hash, file_hash, write_manifest

MODES = ("all-active", "all-passive")
EXPECTED_CHANGED = {
    "src/gcnalns/algorithms/alns/operators.py",
    "src/gcnalns/algorithms/alns/solver.py",
    "src/gcnalns/core/protection.py",
    "src/gcnalns/core/recovery.py",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def tag_for(mode):
    return f"ablation_wo_Hybrid_({mode})"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_artifacts(plan):
    for name, expected in plan["frozen_inputs_sha256"].items():
        if file_hash(name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    if code_version()["sha256"] != plan["new_code"]["sha256"]:
        raise ValueError("Frozen source version changed")


def prepare(repo, out, workers):
    """Fix scope and provenance before inspecting any corrected test output."""
    if (out / "rerun_plan.json").exists():
        plan = read(out / "rerun_plan.json")
        if plan["workers"] != workers:
            raise ValueError("Worker count differs from the frozen plan")
        print(f"Already prepared: {out}", flush=True)
        return plan
    old = repo / "results/independent_v1"
    reference = read(old / "test/manifests/ablation_Full.json")
    version = code_version()
    before, after = reference["code"]["files"], version["files"]
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    if set(changed) != EXPECTED_CHANGED:
        raise ValueError(f"Unexpected source changes: {changed}")
    protocol_path = repo / "data/protocols/independent_v1/protocol.json"
    protocol = load_protocol(protocol_path)
    if protocol["sha256"] != reference["protocol_sha256"]:
        raise ValueError("Original evaluation protocol changed")
    if reference["repeats"] != 10 or reference["config"]["alns"]["max_iter"] != 1000:
        raise ValueError("Unexpected original study budget")
    if len(reference["instances"]) != 75:
        raise ValueError("Expected all 75 small/medium instances")
    files = [old / "test/manifests/ablation_Full.json", protocol_path,
             Path(reference["model"]["path"]),
             Path(reference["model"]["path"] + ".provenance.json")]
    files += sorted((old / "test/raw_json").glob("ablation_*.json"))
    studies = {}
    for mode in MODES:
        manifest_path = old / "test/manifests" / (tag_for(mode) + ".json")
        manifest = read(manifest_path)
        if any(manifest[k] != reference[k] for k in
               ("config", "instances", "model", "repeats", "protocol_sha256", "code")):
            raise ValueError(f"Original study mismatch: {mode}")
        if manifest["ablation"] != {"hybrid": False, "hybrid_mode": mode}:
            raise ValueError("Unexpected policy switches")
        rows = read(old / "test/raw_json" / (tag_for(mode) + ".json"))
        if len(rows) != 750:
            raise ValueError("Expected 750 original runs per policy")
        studies[mode] = {"tag": tag_for(mode), "ablation": manifest["ablation"],
                         "label_suffix": manifest["algo_label_suffix"],
                         "expected_records": 750}
        files.append(manifest_path)
    regression = read(repo / ".test_tmp/policyfix_unchanged.json")
    if len(regression["checks"]) != 2 or not all(
            r["all_nontiming_metrics_and_deployment_identical"] for r in regression["checks"]):
        raise ValueError("Unchanged-Full replay evidence is missing")
    for source in (repo / "src/gcnalns").rglob("*.py"):
        dest = out / "source" / source.relative_to(repo)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    (out / "source/config").mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / "config/default.yaml", out / "source/config/default.yaml")
    shutil.copy2(__file__, out / "run_pipeline.py")
    shutil.copy2(repo / "tools/report_strict_policy_v2.py", out / "report_policyfix.py")
    shutil.copy2(repo / "tools/report_independent_v1.py", out / "report_helpers.py")
    shutil.copy2(repo / ".test_tmp/policyfix_original_result_hashes.json",
                 out / "historical_files_sha256.json")
    shutil.copy2(repo / ".test_tmp/policyfix_unchanged.json", out / "unchanged_full_replay.json")
    if (repo / ".test_tmp/policyfix_pytest.xml").exists():
        shutil.copy2(repo / ".test_tmp/policyfix_pytest.xml", out / "validation_tests.xml")
    files += [Path(r["path"]) for r in reference["instances"]]
    files += [out / name for name in
              ("run_pipeline.py", "report_policyfix.py", "report_helpers.py",
               "historical_files_sha256.json", "unchanged_full_replay.json")]
    plan = {
        "schema_version": 2, "created_utc": now(), "reason": "strict homogeneous protection-policy fix",
        "repository": str(repo), "historical_root": str(old),
        "output_root": str(out), "protocol_path": str(protocol_path),
        "protocol_sha256": protocol["sha256"], "old_code_sha256": reference["code"]["sha256"],
        "new_code": version, "changed_source_files": changed,
        "model": reference["model"], "config": reference["config"],
        "instances": reference["instances"], "scales": ["small", "medium"],
        "repeats": 10, "max_iter": 1000, "workers": workers,
        "expected_records": 1500, "studies": studies,
        "frozen_inputs_sha256": {str(p.resolve()): file_hash(p) for p in files},
        "comparison": "Reuse historical Full and 11 unaffected ablations explicitly; replace only these 2 policy studies. Recompute all 13 Holm comparisons per metric.",
        "runtime_caveat": "Worker concurrency may differ from the original run. No cross-version speed claim is made.",
    }
    write_manifest(plan, out / "rerun_plan.json")
    write_manifest({"state": "prepared", "updated_utc": now(), "completed_records": 0,
                    "expected_records": 1500}, out / "state.json")
    print(f"Prepared 1500 runs with {workers} workers; frozen source: {out / 'source'}", flush=True)
    return plan


def run(plan, out):
    if Path(__file__).resolve() != out / "run_pipeline.py":
        raise ValueError("Run the saved run_pipeline.py, not the live preparation script")
    check_artifacts(plan)
    for mode, study in plan["studies"].items():
        check_artifacts(plan)
        raw = out / "test/raw_json" / study["tag"]
        existing = _load_existing(raw.with_suffix(".jsonl"), raw.with_suffix(".json"))
        write_manifest({"state": "running", "phase": mode, "pid": os.getpid(),
                        "updated_utc": now(), "expected_records": 1500,
                        "phase_existing_records": len(existing),
                        "progress_command": f"python {out / 'run_pipeline.py'} --out {out} --status"},
                       out / "state.json")
        print(f"START {mode}: {len(existing)}/750 existing", flush=True)
        records = run_experiment(
            instances_dir=None, out_dir=out / "test", cfg=Config(_coerce_inf(plan["config"])),
            algorithms=["GCN-ALNS"], repeats=plan["repeats"],
            ablation=study["ablation"], model_path=plan["model"]["path"],
            tag=study["tag"], algo_label_suffix=study["label_suffix"],
            skip_missing_gcn=False, workers=plan["workers"], max_iter=plan["max_iter"],
            protocol_path=plan["protocol_path"], split="test", instance_scales=plan["scales"])
        if len(records) != study["expected_records"]:
            raise ValueError(f"Incomplete study: {mode}")
        print(f"DONE {mode}: {len(records)} records", flush=True)
    check_artifacts(plan)
    module = importlib.util.spec_from_file_location("policyfix_report", out / "report_policyfix.py")
    reporter = importlib.util.module_from_spec(module)
    module.loader.exec_module(reporter)
    summary = reporter.build_report(out)
    write_manifest({"state": "complete", "updated_utc": now(),
                    "completed_records": summary["records"], "expected_records": 1500,
                    "strict_policy_valid_records": summary["strict_policy_valid_records"],
                    "report": str(out / "REPORT.md")}, out / "state.json")
    print(f"COMPLETE: {out / 'REPORT.md'}", flush=True)


def status(out):
    state = read(out / "state.json") if (out / "state.json").exists() else {"state": "not prepared"}
    counts = {}
    for mode in MODES:
        path = out / "test/raw_json" / (tag_for(mode) + ".jsonl")
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                counts[mode] = sum(bool(line.strip()) for line in fh)
        else:
            counts[mode] = 0
    state.update(records_by_policy=counts, completed_records=sum(counts.values()), expected_records=1500)
    print(json.dumps(state, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, default=HERE.parent / "results/independent_v1_policyfix_v2")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.status:
        status(out)
        return
    if args.prepare_only:
        prepare(args.repo_root.resolve(), out, args.workers)
        return
    plan = read(out / "rerun_plan.json")
    try:
        run(plan, out)
    except Exception as exc:
        write_manifest({"state": "failed", "updated_utc": now(), "pid": os.getpid(),
                        "error": f"{type(exc).__name__}: {exc}"}, out / "state.json")
        raise


if __name__ == "__main__":
    main()
