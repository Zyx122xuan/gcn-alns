"""Read-only observations of the frozen trajectory, including exact R1 trials."""
from __future__ import annotations

from ..algorithms.rc_alns import RCALNS
from ..utils.provenance import content_hash
from .budget_panel import Clock, Cutoff, RATES, check, exact, fresh, journal


class ObservedRC(RCALNS):
    def _search(self, instance):
        self.event_step = 0
        return super()._search(instance)

    def _destroy(self, *args):
        self.clock.read()
        self.event_step += 1
        return super()._destroy(*args)

    def _full_eval(self, instance, sol, factory):
        self.clock.read()
        result, price = super()._full_eval(instance, sol, factory)
        cpu, wall = self.clock.read(stop=False)
        if cpu <= self.clock.limits[-1] and result.feasible and (
                not self.events or price < self.events[-1][2]):
            # Initialization is step zero. R1 keeps the final search step.
            self.events.append((cpu, wall, price, sol.clone(), self.event_step))
        if cpu >= self.clock.limits[-1]:
            raise Cutoff
        return result, price


def run_rc(case, cfg):
    rows, curves = [], []
    for rep, ref in sorted(case["reference"].items()):
        inst = fresh(case)
        s = ObservedRC(cfg, seed=int(ref["offset"]))
        s.events = []
        clock = s.clock = Clock(case["n"])
        try:
            final = s.schedule(inst)
        except Cutoff:
            final = None
        end, _ = clock.finish()
        check(s._verification_cache is None, "unreleased cache")
        if final is not None:
            dep = {k: getattr(final, k) for k in ("placement", "mode", "order", "meta")}
            check(content_hash(dep) == ref["solution"], "frozen trajectory", rep)
            check(bool(s.events) == (ref["feasible"] == "True"), "frozen feasibility", rep)
            if s.events:
                check(s.events[-1][2] == float(ref["cost"]), "frozen total", rep)
        curves.append(dict(rep=rep, end=end, completed=final is not None,
                           events=[(*e[:3], e[4]) for e in s.events]))
        for c, limit in zip(RATES, clock.limits):
            cpu, wall = clock.times[limit]
            best = next((event for event in reversed(s.events) if event[0] <= limit), None)
            row = dict(method="RC-ALNS", rep=rep, offset=int(ref["offset"]), c=c, budget=limit,
                       search_cpu=cpu, search_wall=wall, search_overrun=max(0., cpu-limit),
                       cpu=cpu, wall=wall, first_cpu=best and s.events[0][0],
                       last_cpu=best and best[0], completed=final is not None and end <= limit)
            if best:
                metrics = exact(inst, best[3], cfg)
                check(metrics["feasible"] and metrics["cost"] == best[2], "RC final", rep, c)
                row.update(metrics)
            else:
                # No solution may be promoted by an out-of-budget final check.
                row.update(feasible=False, cost=None, r_max=None, c_base=None, extra=None,
                           solution=None, final_cpu=0., final_wall=0.)
                if final is not None and end <= limit:
                    metrics = exact(inst, final, cfg)
                    check(not metrics["feasible"] and metrics["cost"] == float(ref["cost"]),
                          "RC infeasible fallback", rep)
                    row.update(metrics)
            rows.append(row)
    return dict(rows=rows, curves=curves)


if __name__ == "__main__":
    journal("rc", run_rc)
