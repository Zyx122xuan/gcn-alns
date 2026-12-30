"""RA-MOMA with exact recovery risk and verifier-based feasibility."""
from __future__ import annotations

from ..algorithms.alns.solver import ALNS
from ..core.cost import compute_cost
from ..core.schedule_eval import compute_schedule
from .ra_moma import RAMOMA


class RAMOMAExact(RAMOMA):
    name = "RA-MOMA-exact"

    def schedule(self, instance, *, on_generation=None):
        # Use exactly the frozen verifier cache, including order-sensitive keys
        # and fault summation. The ALNS search and R1 are never invoked.
        verifier = self.verifier = ALNS(self.cfg)
        verifier._verification_cache = {}
        verifier._order_sensitive_resources = any(
            not float(x).is_integer() for t in instance.workflow.tasks.values()
            for x in (t.resource, t.mem))
        try:
            return super().schedule(instance, on_generation=on_generation)
        finally:
            verifier._verification_cache = None

    def _objectives(self, sol):
        sched = compute_schedule(self.instance, sol, self.factory, self.cfg)
        result = self.verifier._verify_deployment(self.instance, sol, self.factory, sched)
        # Preserve RA-MOMA's original cost objective. The independent final
        # assessment includes recovery cost for every method.
        cost = compute_cost(self.instance, sol, sched, self.factory, self.cfg).total
        end = result.c_worst if self.cfg.get("recovery.model") == "f4" else sched.cmax
        violation = (max(0., end-self.instance.deadline)
                     + max(0., result.r_max-result.r_eff))
        return (sched.cmax, cost, result.r_max), bool(result.feasible), violation, cost
