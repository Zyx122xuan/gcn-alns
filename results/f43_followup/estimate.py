"""Resource envelope from saved development timers and task counts. No algorithm calls."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from results.f43_followup import planning as p


def estimate():
    dry = p.folder("dry")
    plan = p.read(dry / "planning.json")["planning"]
    wall = sum(p.read(f)["elapsed_s"] for f in (dry / "timings").glob("planning_*.json"))
    elapsed, fixed = [], {"small": 0., "robust": 0.}
    for j, job in enumerate(plan["jobs"]):
        item = p.read(p.jobfile("dry", j))
        cpu = item["job_cpu_s"] or 0.
        elapsed.append(cpu)
        if job["method"] == p.NAMES[-1]:
            fixed[plan["inputs"][job["iid"]]["kind"]] += cpu
    # Use the observed throughput, including the short batch's start/tail idle time.
    throughput = sum(elapsed) / wall
    totals = {k: [r["n"] for r in p.read(p.w.folder(k) / "lock.json")["cases"]]
              for k in ("dry", "formal")}
    small_budget = 156 * 7 * 2 * 4 * 3 / 3600 * 1.05
    fixed_h = (fixed["robust"] * 2 * sum(totals["formal"]) / sum(totals["dry"])
               + fixed["small"] * 156 / 6) / 3600
    plan_h = 227.52 + 11.376 + fixed_h + small_budget
    stages = {k: p.read(dry / "checks" / (k + ".json")) for k in ("audit", "robust", "sample", "proof")}
    cpu_s = {k: sum(v["cpu_s"]) for k, v in stages.items()}
    check_wall_s = {k: v["wall_s"] for k, v in stages.items()}
    calculations = []
    for power in (2, 3):
        scale = sum(n**power for n in totals["formal"]) / sum(n**power for n in totals["dry"])
        # 2 margins x 13 result rows in formal vs one x 7 in dry.
        # Conservatively scale all dry planning audits as large instances.
        audit_h = cpu_s["audit"] * scale * 26 / 7 / 3600
        fast_h = cpu_s["robust"] * scale * 27 / 10 / 3600
        sampled_h = cpu_s["sample"] * scale * 15 / 198 / 3600
        no_proofs = (plan_h + audit_h + fast_h + sampled_h) / throughput
        calculations.append(dict(power=power, audit_cpu_h=audit_h, replay_cpu_h=fast_h,
                                 sample_cpu_h=sampled_h, excluding_proofs_wall_h=no_proofs,
                                 all_proofs_at_limit_wall_h=no_proofs + 156 / throughput))
    return dict(dry_planning_wall_s=wall, dry_planning_cpu_s=sum(elapsed), throughput=throughput,
                checks_cpu_s=cpu_s, checks_wall_s=check_wall_s, planning_cpu_h=plan_h,
                small_search_with_tail_cpu_h=small_budget, fixed_estimate_cpu_h=fixed_h,
                projections=calculations)


if __name__ == "__main__":
    import json
    print(json.dumps(estimate(), indent=2))
