"""Ablations of RC-ALNS v2.1. Each changes one thing and every switch is checked at run time.

no_verify     full verification only once, at the end of each round
passive_only  no active backups in either phase
no_improve    never switch to the cost phase (V2-lite throughout)
no_feedback   pooled violations locate the fault but do not enter objective or acceptance
no_operators  without the violated and promote operators
single        one round per phase, no independent restarts
The seventh ablation, no find phase, is RC-ALNS v1.2 itself and is run as a method.
"""
from dataclasses import replace
from types import SimpleNamespace

from ..algorithms import rc_alns_b_v12 as v12
from ..algorithms.rc_alns_v2 import RCALNSV2, Start
from ..algorithms.rc_alns_v21 import FIND, RCALNSV21
from ..data.links import get_factory

NAMES = ("no_verify", "passive_only", "no_improve", "no_feedback", "no_operators", "single")


class _Estimate:
    """Search on the quick estimate only (definition of A1 in preregistration v3.5, 12.1)."""
    phase = "search"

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
        return SimpleNamespace(feasible=True), price

    def _verify_deployment(self, *args, pool=None):
        if self.phase == "search":
            raise RuntimeError("no_verify verified inside the search")
        return super()._verify_deployment(*args, pool=None if self.phase == "end" else pool)

    def _search(self, instance):
        self.phase = "search"
        out = super()._search(instance)
        if out.meta["found_feasible"]:
            self.phase = "end"
            result, _ = self._full_eval(instance, out, get_factory(instance, self.cfg))
            out.meta["found_feasible"] = bool(result.feasible)
        self.phase = "r1"
        return out


class _EstimateV12(_Estimate, v12._Start):
    pass


class _EstimateV2(_Estimate, Start):
    pass


class Variant(RCALNSV21):
    def __init__(self, cfg, seed, name):
        super().__init__(cfg, cfg, seed)
        if name not in NAMES or name == "no_improve":
            raise ValueError(name)
        self.variant = name
        o = self.finder.options
        if name == "no_feedback":
            self.finder.options = replace(o, objective_feedback=False)
        elif name == "no_operators":
            self.finder.options = replace(o, guide=False)

    def _round(self, instance, phase, j):
        mode, cur = super()._round(instance, phase, j)
        if self.variant == "passive_only":
            data = self.improver._round_config("passive")
            seed = cur.seed
            if phase == FIND:
                cur = Start(data, seed, self.finder.ablation, empty_fix=True, options=self.finder.options)
            else:
                mode, cur = "passive", v12._Start(data, seed, empty_fix=self.improver.empty_fix)
            if cur.m_max != 1:
                raise RuntimeError("passive_only")
        elif self.variant == "no_verify":
            if phase == FIND:
                cur = _EstimateV2(cur.cfg, cur.seed, self.finder.ablation, empty_fix=True,
                                  options=self.finder.options)
            else:
                cur = _EstimateV12(cur.cfg, cur.seed, empty_fix=self.improver.empty_fix)
        return mode, cur

    def schedule(self, instance, **limits):
        if self.variant == "single":
            limits = dict(max_find=1, max_improve=1)
        return super().schedule(instance, **limits)


def make(cfg, seed, name=None):
    """The method itself for None, V2-lite for no_improve, otherwise the adapted variant."""
    if name is None:
        return RCALNSV21(cfg, cfg, seed)
    if name == "no_improve":
        return RCALNSV2(cfg, seed)
    return Variant(cfg, seed, name)
