"""Re-run the first W *development* instance only, to check the m=0 entry point."""
from concurrent.futures import ProcessPoolExecutor
import os
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from results.f43_followup import planning as p
from results.f43_formal import offline_audit as audit


def prefix(row):
    # Compare early decisions, never wall/CPU timestamps or the end of a timed search.
    def events(name):
        return [{k: v for k, v in e.items() if k not in ("cpu", "wall")}
                for e in row.get(name, [])[:3]]

    return dict(improvements=events("log"), trials=events("internal"),
                evaluations=[tuple(e[2:]) for e in row.get("eval_log", [])[:32]])


def compare(job):
    plan, digest, j, sha = job
    old = p.w.read_job(j, plan, digest)
    cfg = p.u.load_f43_config()
    base = p.w.base_row(plan, j)
    desc = plan["inputs"][base["iid"]]
    assert desc["role"] == "f43dry" and base["seed"] in (1901, None)
    assert p.file_hash(p.w.jobfile("dry", j)) == sha
    inst = p.load(desc, cfg, 0)
    started = time.process_time()
    rows = p.json_safe(p.produce(dict(base, m=0), inst, cfg))
    evidence = []
    if base["method"] in p.u.RA:
        audit.checks.check_ra(*rows, time.process_time() - started)
    for x, y in zip(old["rows"], rows, strict=True):
        assert x["method"] == y["method"]
        before, after = prefix(x), prefix(y)
        assert before == after, (base["method"], j, "prefix mismatch")
        assert any(before.values()) or x["method"].removesuffix("+R1") in p.u.RA, (j, "empty prefix")
        check = audit.replay(inst, cfg, j, y)
        evidence.append(dict(method=x["method"], seed=x["seed"], source=j, sha=sha,
                             prefix_sha256=p.content_hash(before), verified=check["slow_feasible"] is not None,
                             counts={k: len(v) for k, v in before.items()}))
    return evidence


def main(workers):
    os.environ["PYTHONHASHSEED"] = "0"
    plan = p.frozen("dry")
    digest, audit_sha = p.W_DIGESTS["dry"]
    loc = p.w.folder("dry") / "audit.json"
    assert p.file_hash(loc) == audit_sha
    hashes = p.read(loc)["raw_sha256"]
    iid = next(iter(plan["inputs"]))
    indices = [j for j, r in enumerate(plan["jobs"]) if r["iid"] == iid and r["method"] in p.NAMES]
    assert len(indices) == 5
    tasks = [(plan, digest, j, hashes[p.w.jobfile("dry", j).name]) for j in p.ordered(indices)["jobs"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(compare, tasks) for row in group]
    assert len(rows) == 7
    p.save(p.folder("dry") / "prefix.json", dict(iid=iid, plan_sha256=digest, jobs=p.ordered(indices), rows=rows))
    print("Verified development non-timing prefixes:", len(rows))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    main(2)
