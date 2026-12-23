"""Corrected A1 (no verification in the loop) for RC-ALNS v1.2.

ablations/v12.py declared alns.verification_in_loop=false, but no v1.2 code read the
key, so the executed A1 was RC-ALNS-B itself. This module applies the registered
definition (preregistration v3.5, section 12.1), carrying the v1.1 EstimateStart
over to the v1.2 round class. No frozen or locked file is modified.
"""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from gcnalns.algorithms import rc_alns_b_v12 as v12
from gcnalns.data.links import get_factory


class EstimateStart(v12._Start):
    traces = []

    def _quick_eval(self, instance, sol, factory):
        result = super()._quick_eval(instance, sol, factory)
        self.latest = sol, result[1], result[5]
        return result

    def _full_eval(self, instance, sol, factory):
        if self.phase != "search":
            return super()._full_eval(instance, sol, factory)
        self.clock.read()
        candidate, price, feasible = self.latest
        if candidate is not sol or not feasible:
            raise RuntimeError("estimate gate")
        self.audit["estimate_updates"] += 1
        # The search reads only .feasible and the price. No confirmed event is recorded.
        return SimpleNamespace(feasible=True), price

    def _verify_deployment(self, *args, pool=None):
        if self.phase == "search":
            raise RuntimeError("A1 search verification")
        if self.phase == "end":
            pool = None                     # one complete verification, E1 disabled
        before = self.verification_misses
        result = super()._verify_deployment(*args, pool=pool)
        self.audit[self.phase+"_requests"] += 1
        self.audit[self.phase+"_calls"] += self.verification_misses-before
        if self.phase == "end":
            if getattr(result, "feasibility_only", False):
                raise RuntimeError("partial end verification")
            self.audit["end_feasible"] = bool(result.feasible)
        return result

    def _search(self, instance):
        self.phase = "search"
        self.audit = dict(seed=self.seed, estimate_updates=0, search_calls=0, end_requests=0,
                          end_calls=0, r1_requests=0, r1_calls=0, natural=False, end_feasible=None)
        self.traces.append(self.audit)
        out = super()._search(instance)
        self.audit["natural"] = True
        if out.meta["found_feasible"]:
            self.phase = "end"
            result, _ = self._full_eval(instance, out, get_factory(instance, self.cfg))
            out.meta["found_feasible"] = bool(result.feasible)
        self.phase = "r1"
        return out


@contextmanager
def variant(cfg, name):
    if name != "A1" or cfg.get("alns.verification_in_loop", True):
        raise ValueError("this adapter only serves A1", name)
    traces = []
    with patch.object(EstimateStart, "traces", traces), patch.object(v12, "_Start", EstimateStart):
        yield traces
