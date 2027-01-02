"""Import exactly the W deployments named in X. No planning or execution checks on W here."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from results.f43_followup import planning as p
from gcnalns.core.model import Solution
from results.f43_formal import analyze as wa


def solution(raw):
    # Rebuild integer keys without changing either the mapping order or the replica order.
    return Solution(**{k: {int(i): v for i, v in raw[k].items()}
                       for k in ("placement", "mode", "order")})


def identity(r):
    return r["iid"], r["method"], r["seed"]


def import_rows(panel):
    prior = p.frozen(panel)
    digest, audit_sha = p.W_DIGESTS[panel]
    auditpath = p.w.folder(panel) / "audit.json"
    assert p.file_hash(auditpath) == audit_sha
    audit = p.read(auditpath)
    assert audit["plan_sha256"] == digest and audit["fast"] is audit["feasibility_only"] is False
    assert list(prior["inputs"].values()) == audit["instances"]
    wa.validate(audit, panel)
    summaries = {identity(row): row for row in audit["rows"]}
    assert len(summaries) == len(audit["rows"]) == audit["row_count"]
    expected = {(iid, method, seed) for iid in prior["inputs"] for method in p.SCORED
                for seed in ([None] if method == p.SCORED[-1] else p.SEEDS[panel])}
    indices = {iid: i for i, iid in enumerate(prior["inputs"])}
    lock = p.read(p.w.folder(panel) / "lock.json")
    assert list(prior["inputs"].values()) == lock["cases"]
    imports, evidence = {}, []
    for j, job in enumerate(prior["jobs"]):
        if job["method"] not in p.NAMES or job["seed"] not in [None, *p.SEEDS[panel]]:
            continue
        path = p.w.jobfile(panel, j)
        sha = p.file_hash(path)
        assert sha == audit["raw_sha256"][path.name]
        item = p.w.read_job(j, prior, digest)
        for k, row in enumerate(item["rows"]):
            key = identity(row)
            check = summaries[key]
            assert check["job"] == j and row["external_retry"] == "file"
            assert all(row[f] == check[f] for f in
                       ("cpu_s", "limit", "iterations", "feasible", "cost", "layout", "timed_out"))
            assert row["feasible"] == (bool(check["slow_feasible"]) and not row["timed_out"])
            if row["feasible"]:
                assert row["solution"] and row["cost"] == check["nominal_cost"]
                sol = solution(row["solution"])
                for name in ("placement", "mode", "order"):
                    assert list(getattr(sol, name).items()) == [
                        (int(i), val) for i, val in row["solution"][name].items()]
            if row["method"] in p.u.RA:
                continue  # the archived original is checked but never scored in X
            assert key in expected and key not in imports
            keep = ("iid", "method", "seed", "feasible", "sla", "n", "layout", "solution", "cost", "timed_out")
            imports[key] = ({f: row[f] for f in keep}, check)
            evidence.append(dict(i=indices[row["iid"]], iid=row["iid"], method=row["method"],
                                 seed=row["seed"], w_job=j, w_row=k, sha256=sha))
    assert set(imports) == expected
    index = dict(panel=panel, w_plan_sha256=digest, w_audit_sha256=audit_sha,
                 w_lock_sha256=prior["lock_sha256"], source_count=len(imports),
                 entries=evidence, entries_sha256=p.content_hash(evidence))
    return prior["inputs"], imports, index


def completed_plan(panel):
    """The completed dry batch predates a one-literal fix to the formal count assertion."""
    if panel != "dry":
        return p.checked(panel)
    path = p.manifest(panel)
    prior = p.read(path)["planning"]
    expected = p.json_safe(p.specification(panel))
    if prior["driver_sha256"] != expected["driver_sha256"]:
        import hashlib
        source = Path(p.__file__).read_bytes()
        before = b'105 if panel == "dry" else 3810'
        after = b'105 if panel == "dry" else 5592'
        # Reconstruct the exact historical bytes. No other changed bytes are accepted.
        assert source.count(after) == 1
        original = hashlib.sha256(source.replace(after, before)).hexdigest()
        assert original == "dc3252f5324c736b5e97c2458677ab227d855efce9f8dcfe9dbd6731a80335bf"
        expected["driver_sha256"] = original
    assert prior == expected
    return prior, p.file_hash(path)


def checked_import(panel):
    inputs, imports, index = import_rows(panel)
    assert p.read(p.folder(panel) / "import.json") == index
    return inputs, imports, index


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    for panel in p.SEEDS:
        _, _, index = import_rows(panel)
        p.save(p.folder(panel) / "import.json", index)
        print(panel, "validated archived m=0 rows", index["source_count"], index["entries_sha256"])
