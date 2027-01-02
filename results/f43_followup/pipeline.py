"""Task X follow-up. Validate completed planning, replay, audit, prove and analyze.

No formal work before an independent registration. This script never schedules
a planning search. The only zero-margin comparisons on W are archived records.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from results.f43_followup import planning as p
from results.f43_followup import archive_x, replay, small_opt_reference as opt
from results.f43_formal import offline_audit as audit
from gcnalns.core.dag import schedule_order

DRY_LIMIT = 60.0  # exercise bounded proof and timeout handling, never infer from the pilot
AGGREGATES = ("iid", "n", "sla", "method", "seed", "feasible", "cost")
CROSSCHECK = ("c_base", "c_worst", "r_max", "events", "faults")


def processing_spec(panel, plan):
    keys = [(r["iid"], m, name, seed) for r in plan["inputs"].values() if r["kind"] == "robust"
            for m in ([0, 20] if panel == "dry" else [0, 10, 20]) for name in p.SCORED
            for seed in ([None] if name == p.SCORED[-1] else p.SEEDS[panel])]
    small = [iid for iid, r in plan["inputs"].items() if r["kind"] == "small"]
    assert len(keys) == (150 if panel == "dry" else 5346)
    assert len(keys) == len(set(keys))
    files = [p.HERE / f for f in ("pipeline.py", "planning.py", "archive_x.py", "replay.py",
                                 "small_opt_reference.py", "analyze.py")]
    files.extend([Path(audit.__file__), Path(audit.checks.__file__), Path(archive_x.wa.__file__)])
    code = {f.relative_to(p.ROOT).as_posix(): p.file_hash(f) for f in files}
    return p.json_safe(dict(panel=panel, processing_code=code,
        planning_sha256=p.content_hash(plan), import_sha256=p.file_hash(p.folder(panel) / "import.json"),
        proof_limit_s=DRY_LIMIT if panel == "dry" else 3600.,
        audit=p.ordered(list(range(len(plan["jobs"])))),
        # The order includes failed jobs. Failed cases receive an empty record, never a replay.
        robust=p.ordered(keys), proof=p.ordered(small),
        sample=p.ordered(list(range(500))), sample_rng=20270104))


def small_price(inst, cfg, sol):
    ordered = sol.clone()
    ordered.placement = {i: list(sol.placement[i]) for i in schedule_order(inst.workflow, cfg)}
    fac = p.u.get_factory(inst, cfg)
    base = p.u.compute_schedule(inst, ordered, fac, cfg)
    return p.u.compute_cost(inst, ordered, base, fac, cfg).total


def audit_one(arg):
    panel, j, job, desc, digest, source_sha = arg
    path = p.jobfile(panel, j)
    assert p.file_hash(path) == source_sha
    item = p.read(path)
    assert item["plan_sha256"] == digest and item["job"] == job
    cfg = p.u.load_f43_config()
    inst = p.load(desc, cfg, job["m"])
    crashed = item.get("crashed", False)
    if crashed:
        assert all((p.folder(panel) / "crashes" / f"{j:04d}-{t}.txt").exists() for t in (1, 2))
    elif job["method"] in p.u.RA:
        audit.checks.check_ra(*item["rows"], item["job_cpu_s"])
    rows = []
    for row in item["rows"]:
        assert row.get("crashed", False) == crashed
        if not crashed:
            assert 0 <= row["cpu_s"] <= item["job_cpu_s"] + 1e-9
        checked = audit.replay(inst, cfg, j, row)
        checked.update(m=row["m"], original_cost=row["cost"], n=desc["n"], sla=desc["sla"])
        if desc["kind"] == "small" and checked["feasible"]:
            sol = archive_x.solution(row["solution"])
            checked["cost"] = small_price(inst, cfg, sol)
        rows.append(checked)
    return dict(source_sha256=source_sha, rows=rows)


def trial(arg):
    desc, row, summary, m = arg
    out = {k: row[k] for k in AGGREGATES}
    out.update(m=m, i=desc["i"], layout=row["layout"], draws=[])
    if not row["feasible"]:
        return out
    assert summary["slow_feasible"] and not row["timed_out"]
    cfg = p.u.load_f43_config()
    inst = p.load(desc, cfg, 0)
    sol = archive_x.solution(row["solution"])
    unit = replay.unit(inst, cfg, sol)
    # With a fixed deployment, D and W only affect the decision, never the peaks.
    assert all(summary[k] == unit[k] for k in CROSSCHECK), ("unit", desc["i"], row["method"], m)
    assert unit["guaranteed"]
    out["unit"] = unit
    out["draws"] = [replay.replay(inst, cfg, sol, desc["i"], *key) for key in replay.draws()]
    return out


def prove_one(arg):
    desc, winner, limit = arg
    cfg = p.u.load_f43_config()
    inst = p.load(desc, cfg, 0)
    incumbent = archive_x.solution(winner["solution"]) if winner else None
    cost, sol, done, stats = opt.prove(inst, cfg, incumbent=incumbent, cpu_limit=limit)
    status = stats["status"]
    assert (done and status in ("infeasible", "optimal")) or (not done and status == "timeout")
    if winner:
        assert stats["incumbent_cost"] == winner["cost"]
    if sol is not None:
        assert small_price(inst, cfg, sol) == cost
    assert not done or (sol is None) == (status == "infeasible")
    return dict(iid=desc["iid"], n=desc["n"], sla=desc["sla"], status=status,
                cost=cost if sol else None, proof=stats, deployment=p.u.deployment(sol),
                incumbent={k: winner[k] for k in ("method", "seed", "cost", "layout")} if winner else None)


def slow_one(arg):
    desc, raw, i, expected = arg
    cfg = p.u.load_f43_config()
    inst = p.load(desc, cfg, 0)
    sbd = tuple(expected[k] for k in ("s", "b", "d"))
    actual = replay.replay(inst, cfg, archive_x.solution(raw), i, *sbd, slow=True)
    assert p.json_safe(actual) == p.json_safe(expected), ("slow replay mismatch", i, sbd)
    return actual


OPERATIONS = dict(audit=audit_one, robust=trial, proof=prove_one, sample=slow_one)


def perform(stage, arg, path, tag):
    start = time.process_time()
    result = OPERATIONS[stage](arg)
    p.save(path, dict(tag=tag, cpu_s=time.process_time() - start, result=result))
    return p.file_hash(path)


def digest_list(paths):
    return {f.name: p.file_hash(f) for f in sorted(paths)}


def run_block(stage, spec, directory, dependency, tasks, pool, verify):
    """Dependency includes exact input file bytes, including placement insertion order."""
    start = time.monotonic()
    meta = directory / (stage + ".json")
    out = directory / stage
    tag = p.content_hash([stage, dependency, spec])
    paths = [out / f"{k:05d}.json.gz" for k in range(len(tasks))]
    if meta.exists():
        receipt = p.read(meta)
        assert receipt["tag"] == tag and receipt["sha256"] == digest_list(paths)
    else:
        if verify:
            raise FileNotFoundError(meta)
        jobs = {}
        for k, (path, arg) in enumerate(zip(paths, tasks, strict=True)):
            if not path.exists():
                jobs[pool.submit(perform, stage, arg, path, [tag, k])] = k
        for count, future in enumerate(as_completed(jobs), 1):
            k = jobs[future]
            try:
                assert future.result() == p.file_hash(paths[k])
            except Exception as exc:
                for queued in jobs:
                    queued.cancel()
                # Keep diagnostic evidence even when the batch cannot be analyzed.
                log = directory / "errors" / f"{stage}_{k:05d}_{time.time_ns()}.txt"
                log.parent.mkdir(exist_ok=True, parents=True)
                log.write_text(traceback.format_exc(), encoding="utf8", newline="\n")
                raise RuntimeError(f"Inspect {stage} index {k} before continuing") from exc
            if count % 25 == 0 or count == len(jobs):
                print(f"{stage} {count}/{len(jobs)}, {time.monotonic()-start:.1f}s", flush=True)
    assert set(out.glob("*.json.gz")) == set(paths)
    results, times = [], []
    for k, path in enumerate(paths):
        obj = p.read(path)
        assert obj["tag"] == [tag, k] and obj["cpu_s"] >= 0
        results.append(obj["result"])
        times.append(obj["cpu_s"])
    if not meta.exists():
        p.save(meta, dict(tag=tag, input_sha256=dependency, sha256=digest_list(paths), cpu_s=times,
                          wall_s=time.monotonic()-start, new_jobs=len(jobs)))
    return results, p.file_hash(meta)


def audit_inputs(panel, plan, digest, spec):
    count = len(plan["jobs"])
    assert set((p.folder(panel) / "raw").glob("*.json.gz")) == {
        p.jobfile(panel, j) for j in range(count)}, "Incomplete planning"
    args = []
    for j in spec["audit"]["jobs"]:
        job = plan["jobs"][j]
        p.read_job(j, plan, digest)
        args.append((panel, j, job, plan["inputs"][job["iid"]], digest, p.file_hash(p.jobfile(panel, j))))
    return args


def join(panel, plan, digest, args, reports, imports):
    robust, small = {}, {}
    for key, pair in imports.items():
        robust[key[0], 0, *key[1:]] = pair
    for arg, report in zip(args, reports, strict=True):
        _, j, job, desc, _, sha = arg
        assert report["source_sha256"] == p.file_hash(p.jobfile(panel, j)) == sha
        rows = p.read_job(j, plan, digest)["rows"]
        for row, summary in zip(rows, report["rows"], strict=True):
            assert all(row[k] == summary[k] for k in ("iid", "method", "seed", "feasible", "layout", "m"))
            assert summary["original_cost"] == row["cost"]
            if row["method"] in p.u.RA:
                continue
            if desc["kind"] == "robust":
                # Drop full logs after checking them. The original gzip remains authoritative.
                key = row["iid"], row["m"], row["method"], row["seed"]
                assert key not in robust
                robust[key] = compact(row), summary
            else:
                key = archive_x.identity(row)
                assert key not in small
                small[key] = dict(summary, solution=row["solution"])
    expected = {(iid, name, seed) for iid, desc in plan["inputs"].items() if desc["kind"] == "small"
                for name in p.SCORED for seed in ([None] if name == p.SCORED[-1] else p.w.SEEDS[panel])}
    assert set(small) == expected
    return robust, small

def compact(row):
    return {k: row[k] for k in (*AGGREGATES, "layout", "timed_out", "solution")}


def choose_witnesses(small, iids):
    winners = {}
    for iid in iids:
        candidates = [r for r in small.values() if r["iid"] == iid and r["feasible"]]
        winners[iid] = min(candidates, key=lambda r: (
            r["cost"], p.SCORED.index(r["method"]), r["seed"] or 0), default=None)
    return winners


def arrange(entries, robust, old, plan):
    rows, records = [], []
    for obj in entries:
        k = obj["iid"], obj["m"], obj["method"], obj["seed"]
        row, check = robust[k]
        assert all(obj[f] == row[f] for f in (*AGGREGATES, "layout"))
        assert obj["i"] == plan["inputs"][k[0]]["i"]
        if row["feasible"]:
            assert [(r["s"], r["b"], r["d"]) for r in obj["draws"]] == replay.draws()
            assert check["slow_feasible"] and not row["timed_out"]
        else:
            assert obj["draws"] == []
        obj.update({f: old[k[0]][f] for f in ("w", "g", "graph", "family")})
        rows.append(obj)
    rows.sort(key=lambda r: (r["i"], r["m"], p.SCORED.index(r["method"]), r["seed"] or 0))
    for row in rows:
        for draw in row["draws"]:
            records.append((row, draw))
    return rows, records


def sample_tasks(records, robust, plan):
    trace, jobs = [], []
    for idx in replay.sample_indices(len(records)):
        row, draw = records[idx]
        key = row["iid"], row["m"], row["method"], row["seed"]
        raw = robust[key][0]["solution"]
        trace.append(dict(index=idx, iid=row["iid"], i=row["i"], method=row["method"], m=row["m"],
                          seed=row["seed"], layout=row["layout"], s=draw["s"], b=draw["b"], d=draw["d"]))
        jobs.append((plan["inputs"][key[0]], raw, row["i"], draw))
    return trace, jobs


def pipeline(panel, workers, verify):
    p.committed(panel)
    plan, digest = archive_x.completed_plan(panel)
    out = p.folder(panel)
    prior, imported, index = archive_x.checked_import(panel)
    spec = processing_spec(panel, plan)
    if panel == "dry":
        path = out / "pipeline.json"
        if not verify:
            p.save(path, spec)
        assert p.read(path) == spec
    else:
        assert p.read(p.manifest(panel))["pipeline"] == spec
    args = audit_inputs(panel, plan, digest, spec)
    config = p.content_hash([digest, spec, [arg[-1] for arg in args]])
    os.environ["PYTHONHASHSEED"] = "0"
    directory = out / "checks"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        audits, audit_sha = run_block("audit", spec["audit"], directory, config, args, pool, verify)
        robust, small = join(panel, plan, digest, args, audits, imported)
        ordered = [tuple(key) for key in spec["robust"]["jobs"]]
        assert set(ordered) == set(robust)
        proof_ids = spec["proof"]["jobs"]
        winners = choose_witnesses(small, proof_ids)
        requests = [(plan["inputs"][k[0]], compact(robust[k][0]), robust[k][1], k[1]) for k in ordered]
        entries, fast_sha = run_block("robust", spec["robust"], directory, audit_sha, requests, pool, verify)
        rows, records = arrange(entries, robust, prior, plan)
        sample, jobs = sample_tasks(records, robust, plan)
        sampling = dict(N=len(records), actual_count=len(sample), rng=spec["sample_rng"], sample=sample,
                        reason="all eligible records (N < 500)" if len(records) < 500 else "without replacement",
                        indices=[i for i in spec["sample"]["jobs"] if i < len(jobs)])
        sample_path = directory / "sample_order.json"
        if not verify:
            p.save(sample_path, sampling)
        assert p.read(sample_path) == sampling
        slow, slow_sha = run_block("sample", sampling, directory, fast_sha,
                                   [jobs[j] for j in sampling["indices"]], pool, verify)
        for actual, j in zip(slow, sampling["indices"], strict=True):
            assert actual == jobs[j][-1], f"Full replay differs for sample {j}"
        proof_args = [(plan["inputs"][iid], winners[iid], spec["proof_limit_s"]) for iid in proof_ids]
        proofs, proof_sha = run_block("proof", spec["proof"], directory, audit_sha, proof_args, pool, verify)
    for pr, iid in zip(proofs, proof_ids, strict=True):
        assert pr["iid"] == iid
        if pr["status"] == "optimal":
            assert pr["deployment"] and (not winners[iid] or pr["cost"] <= winners[iid]["cost"])
        if pr["status"] == "infeasible":
            assert winners[iid] is None and not pr["deployment"]
    # Infinities on disk are explicit strings, never nonstandard JSON numbers.
    for row in rows:
        for draw in row["draws"]:
            for field in ("r_max", "c_worst", "overrun"):
                if draw[field] == "inf":
                    draw[field] = math.inf
    assert p.file_hash(p.manifest(panel)) == digest and processing_spec(panel, plan) == spec
    assert config == p.content_hash([digest, spec, [p.file_hash(p.jobfile(panel, j)) for j in spec["audit"]["jobs"]]])
    trimmed = [{k: r[k] for k in (*AGGREGATES, "original_cost")} for r in small.values()]
    return rows, trimmed, proofs, dict(config=config, audit=audit_sha, fast=fast_sha,
                                      slow=slow_sha, proof=proof_sha, sample=p.file_hash(sample_path))


def analyze_checked(panel, result, verify):
    from results.f43_followup.analyze import analyze
    record = (p.read(p.folder(panel) / "pipeline.json") if panel == "dry"
              else p.read(p.manifest(panel))["pipeline"])
    assert all(p.file_hash(p.ROOT / k) == v for k, v in record["processing_code"].items())
    rows, small, proofs, hashes = result
    output = p.folder(panel) / "analysis"
    with tempfile.TemporaryDirectory(prefix="task_x_analysis_") as base:
        tmp = Path(base)
        analyze(rows, small, proofs, tmp, panel=panel)
        files = sorted(x for x in tmp.rglob("*") if x.is_file())
        assert files
        report = {}
        for path in files:
            key = path.relative_to(tmp)
            target = output / key
            if not target.exists() and not verify:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(path.read_bytes())
            assert path.read_bytes() == target.read_bytes(), key
            report[key.as_posix()] = p.file_hash(target)
        assert set(report) == {f.relative_to(output).as_posix() for f in output.rglob("*") if f.is_file()}
    result = dict(inputs=hashes, analyzer=p.file_hash(p.HERE / "analyze.py"), outputs=report)
    receipt = p.folder(panel) / "analysis.json"
    if not verify:
        p.save(receipt, result)
    assert p.read(receipt) == result
    print(f"{panel}: validated {len(rows)} planning rows, {len(small)} small runs, "
          f"{len(proofs)} proof records, {len(report)} analysis files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=p.SEEDS)
    parser.add_argument("--workers", type=int, choices=range(1, 30), default=29)
    parser.add_argument("--verify", action="store_true", help="Read existing checks and reproduce analysis")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O")
    result = pipeline(args.panel, args.workers, args.verify)
    analyze_checked(args.panel, result, args.verify)
