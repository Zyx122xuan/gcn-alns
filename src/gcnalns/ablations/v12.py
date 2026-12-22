"""Configuration-checked adapters for the RC-ALNS v1.2 ablations.

The v1.2 freeze remains the base.  Each adapter loads one new configuration
and records exactly the declared delta.  Search implementation changes are
kept in this new module so the v1.1 fingerprint is untouched.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from gcnalns.algorithms import rc_alns_b_v12 as v12
from gcnalns.algorithms.alns import solver
from gcnalns.config import load_config
from gcnalns.utils.provenance import content_hash

MAIN = Path("config/frozen/rc_alns_v12_r3.yaml")
CHANGES = {
    "A1": {"alns.verification_in_loop": False},
    "A2": {"alns.r1": False},
    "A3": {"alns.recovery_penalty_weight": 0},
    "A4": {"alns.recovery_operators": False},
    "A5": {"v12.max_rounds": 1},
    "A6": {"verifier_impl": "v1", "verifier_e1": False},
    "A7": {"v12.round_mode": "passive"},
    "A8": {"v12.round_mode": "hybrid"},
}


def path(name: str) -> Path:
    return MAIN.parent / "ablations_v12_r3" / (name + ".yaml")


def _put(data, dotted, value):
    node = data
    fields = dotted.split(".")
    for field in fields[:-1]:
        node = node.setdefault(field, {})
    node[fields[-1]] = value


def check(name: str):
    if name not in CHANGES:
        raise KeyError(name)
    expected = deepcopy(load_config(MAIN).data)
    diffs = {}
    for key, value in CHANGES[name].items():
        node = expected
        fields = key.split(".")
        for field in fields[:-1]:
            node = node.setdefault(field, {})
        old = node.get(fields[-1])
        if old == value:
            raise ValueError("ablation delta is empty", name, key)
        diffs[key] = [old, value]
        node[fields[-1]] = value
    cfg = load_config(path(name))
    if content_hash(cfg.data) != content_hash(expected):
        raise ValueError("unexpected ablation delta", name)
    return cfg, diffs


class Scheduler(v12.RCALNSBv12):
    """Small named wrapper used by the ablation runner and dry-run."""

    def __init__(self, cfg=None, seed=0, ablation=None, *, name=None):
        super().__init__(cfg, seed, ablation, variant=(name or "A8"))


@contextmanager
def variant(cfg, name):
    """Install the declared v1.2 adapter for the duration of one trajectory."""
    if name not in CHANGES:
        raise KeyError(name)
    with ExitStack() as stack:
        # A4 removes the recovery-aware destroy/repair choices.  The base
        # implementation keeps the remaining four operators in their order.
        if name == "A4":
            for module in (solver, v12):
                for attr, keys in (("DESTROY_OPS", ("random", "criticality", "congested")),
                                   ("REPAIR_OPS", ("insert", "min_cost"))):
                    ops = getattr(module, attr, None)
                    if ops is not None:
                        stack.enter_context(patch.object(module, attr,
                                                         {k: ops[k] for k in keys if k in ops}))
        yield
