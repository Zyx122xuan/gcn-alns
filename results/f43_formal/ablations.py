"""Pre-registered V3.3 variants. All changes are local to one scheduler."""
from __future__ import annotations

from dataclasses import replace

from gcnalns.algorithms.rc_alns_v33 import RCALNSV33, V33Options, V33Round

METHODS = ("V3.3", "A1", "A2", "A3", "A4", "A5")


def _location_only(inst, e, excess, key):
    # Match V3Round._search's feedback=False branch. The failed scenario
    # still guides proposals. It cannot enter the objective or certify a plan.
    e[6] = key


class _NoFeedback(RCALNSV33):
    """Extend the inherited feedback switch to the V3.3 recovery loop."""

    def _plan(self, instance):
        for mode, current in super()._plan(instance):
            if isinstance(current, V33Round) and current.info.regression:
                # V33Round._check unconditionally calls _apply_excess here.
                # Shadow this instance only, leaving every frozen class intact.
                current._apply_excess = _location_only
            yield mode, current


def scheduler(method, cfg, seed):
    """Return an unstarted solver with the usual rounds and v33 metadata.

    The run record should capture both solver.policy (V33Options) and
    solver.v3 (V3Options), which owns the joint and feedback switches.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown V3.3 method: {method!r}")
    policy = V33Options()
    if method in ("A1", "A2"):
        policy = replace(policy, scarcity_probability=0., chain_probability=0.)
    elif method == "A3":
        policy = replace(policy, group_probability=0.)
    elif method == "A5":
        # The frozen class delegates the complete plan to V3.2 in this mode.
        policy = replace(policy, enabled=False)
    cls = _NoFeedback if method == "A4" else RCALNSV33
    run = cls(cfg, seed=seed, options=policy)
    if method == "A1":
        run.v3 = replace(run.v3, joint=False)
    elif method == "A4":
        run.v3 = replace(run.v3, feedback=False)
    return run
