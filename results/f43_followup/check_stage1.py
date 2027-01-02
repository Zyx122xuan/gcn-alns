"""Read-only Task X preparation checks. Recalculate tables without launching any formal runs."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from results.f43_followup import planning as p
from results.f43_followup import archive_x, inputs, pipeline


def check_proofs(proofs):
    dry = p.folder("dry")
    descs = {row["iid"]: row for row in inputs.audit("dry")["cases"]}
    assert set(descs) == {row["iid"] for row in proofs} and len(proofs) == 6
    verified = 0
    for row in proofs:
        stats = row["proof"]
        assert stats["status"] == row["status"]
        assert (stats["cpu_s"] >= pipeline.DRY_LIMIT) == (row["status"] == "timeout")
        if row["deployment"] is not None:
            # The only actual simulation here uses the six W-development subgraphs.
            desc = descs[row["iid"]]
            assert (p.ROOT / desc["path"]).resolve().is_relative_to((dry / "small").resolve())
            cfg = p.u.load_f43_config()
            inst = p.load(desc, cfg, 0)
            sol = archive_x.solution(row["deployment"])
            assert pipeline.opt.witness_cost(inst, cfg, sol) == row["cost"]
            verified += 1
        else:
            assert row["cost"] is None and row["status"] != "optimal"
    return verified


def check():
    for line in (p.HERE / "REFERENCE_SHA256.txt").read_text().splitlines():
        sha, name = line.split()
        assert p.file_hash(p.HERE / name) == sha
    dry = p.folder("dry")
    prefix = p.read(dry / "prefix.json")
    assert len(prefix["rows"]) == 7 and all(any(r["counts"].values()) for r in prefix["rows"])
    assert prefix["plan_sha256"] == p.W_DIGESTS["dry"][0]
    frozen = p.frozen("dry")
    from results.f43_followup.check_prefix import prefix as early
    for r in prefix["rows"]:
        j = r["source"]
        assert p.file_hash(p.w.jobfile("dry", j)) == r["sha"]
        raw = p.w.read_job(j, frozen, prefix["plan_sha256"])
        row, = [v for v in raw["rows"] if v["method"] == r["method"]]
        assert p.content_hash(early(row)) == r["prefix_sha256"]
    result = pipeline.pipeline("dry", 1, verify=True)
    pipeline.analyze_checked("dry", result, verify=True)
    robust, small, proofs, _ = result
    verified = check_proofs(proofs)
    checks = dry / "checks"
    rows = [r for path in (checks / "audit").glob("*.json.gz") for r in p.read(path)["result"]["rows"]]
    assert len(rows) == 147 and sum(r["method"] in p.u.RA for r in rows) == 42
    sample = p.read(checks / "sample_order.json")
    assert sample["N"] == sum(len(r["draws"]) for r in robust)
    assert len(sample["sample"]) == min(500, sample["N"])
    print("Dry audits", len(rows), "deployments", sum(r["slow_feasible"] is not None for r in rows),
          "crashes", sum(r["crashed"] for r in rows))
    print("Dry replay records", sample["N"], "slow checks", len(sample["sample"]))
    print("Dry proofs", dict(Counter(r["status"] for r in proofs)), "witness rechecks", verified)
    # Only static checks on formal inputs, source file metadata and old W archives.
    cases = inputs.audit("formal")["cases"]
    _, imported, _ = archive_x.checked_import("formal")
    assert len(imported) == 1782 and len(cases) == 156
    plan = p.specification("formal")
    assert Counter(j["m"] for j in plan["jobs"]) == {10: 1782, 20: 1782, 0: 2028}
    assert all((j["m"] == 0) == (plan["inputs"][j["iid"]]["kind"] == "small") for j in plan["jobs"])
    spec = pipeline.processing_spec("formal", plan)
    assert len(spec["robust"]["jobs"]) == 5346 and len(spec["proof"]["jobs"]) == 156
    print("Formal static check only:", len(imported), "imports,", len(cases), "small cases,",
          len(plan["jobs"]), "future planning jobs")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check()
