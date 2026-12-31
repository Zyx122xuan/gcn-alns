"""Compare only the two prescribed constructions at all three service levels."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev import HERE, cases, config, save
from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.core.recovery_f4 import EPS, verify_f4
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import content_hash, instance_record

LIMITS = {"tight": (1.75, .35), "medium": (2., .60), "loose": (3., 1.5)}
EXPECTED = {"tight": [0, 3, 45, 60], "medium": [11, 20, 45, 60], "loose": [45, 56, 45, 60]}


def select():
    groups = defaultdict(list)
    medium = []
    for case in cases().values():
        if case["group"] == "medium60":
            medium.append(case)
        else:
            groups[instance_record(case["path"])["content_sha256"]].append(case)
    assert len(groups) == 45 and len(medium) == 60
    assert all(len(g) == 3 and {c["sla"] for c in g} == LIMITS.keys() for g in groups.values())
    return sorted(medium + [next(c for c in g if c["sla"] == "tight") for g in groups.values()],
                  key=lambda c: c["iid"])


def evaluate(case):
    cfg = config()
    assert cfg["sla"]["scenarios"] == {t: dict(alpha=a, beta=b) for t, (a, b) in LIMITS.items()}
    inst = load_instance(case["path"], cfg)
    fac = get_factory(inst, cfg)
    ref = inst.meta["f4"]["sla"]["t_ref"]
    rows = []
    for backup in (False, True):
        sol = ba_heft(inst, cfg) if backup else ba_heft(inst, cfg, backup=False)
        assert all(v == backup for v in sol.mode.values())
        # Both constructors and the complete two-sided fault grid are independent
        # of D and W. Apply all three inequalities to those same peaks.
        result = verify_f4(inst, sol, fac, cfg, fast=True)
        assert result.events and not result.screened
        for tier, (alpha, beta) in LIMITS.items():
            d, w = alpha * ref, beta * ref
            ok = result.c_worst <= d + EPS and result.r_max <= w + EPS
            if tier == case["sla"]:
                assert ok == result.feasible
            rows.append(dict(iid=inst.iid, input_sha256=case["sha"], group=case["group"],
                             family=case["workflow"], tier=tier, external_retry="file",
                             backup=backup, layout=content_hash(sol.placement), t_ref=ref, D=d, W=w,
                             worst=result.c_worst, delay=result.r_max, feasible=ok))
    return rows


def main():
    assert __debug__
    with ProcessPoolExecutor(max_workers=20) as pool:
        rows = [r for batch in pool.map(evaluate, select()) for r in batch]
    summary = {}
    for tier in LIMITS:
        summary[tier] = [sum(r["feasible"] for r in rows if
                             (r["tier"], r["backup"], r["group"]) == (tier, backup, group))
                         for backup in (False, True) for group in ("small", "medium60")]
    print(summary)
    assert len(rows) == 630 and summary == EXPECTED, summary
    out = HERE / "sla"
    save(out / "checks.json", rows)
    save(out / "summary.json", dict(external_retry="file", alpha_beta=LIMITS,
         columns=["single_small", "single_medium60", "full_small", "full_medium60"],
         denominators=[45, 60, 45, 60], counts=summary))


if __name__ == "__main__":
    main()
