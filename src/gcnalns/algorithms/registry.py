"""Registry mapping algorithm names to Scheduler classes."""
from __future__ import annotations

from .base import Scheduler
from .baselines import (
    CriticalityHybrid,
    CriticalPathBackup,
    FullProactive,
    NoFT,
    ReactiveOnly,
    ReliabilityAware,
)
from .heft import HEFT, PEFT

# Baseline registry. ALNS / GCN-ALNS are registered lazily to avoid importing
# torch when only baselines are needed.
_BASE: dict[str, type[Scheduler]] = {
    "HEFT": HEFT,
    "PEFT": PEFT,
    "No-FT": NoFT,
    "Reactive-Only": ReactiveOnly,
    "Full-Proactive": FullProactive,
    "Critical-Path Backup": CriticalPathBackup,
    "Criticality-Based Hybrid": CriticalityHybrid,
    "Reliability-Aware": ReliabilityAware,
}


def get_scheduler(name: str):
    """Return the Scheduler class for ``name`` (incl. ALNS / GCN-ALNS)."""
    if name in _BASE:
        return _BASE[name]
    if name.endswith(("+RA", "+RA+R1")):
        from .ra_repair import repair_scheduler
        return repair_scheduler(name)
    if name == "ALNS":
        from .alns.solver import ALNS
        return ALNS
    if name == "RC-ALNS":
        from .rc_alns import RCALNS
        return RCALNS
    if name == "RC-ALNS-B":
        from .rc_alns_b import RCALNSBudget
        return RCALNSBudget
    if name in ("RC-ALNS-v2", "RC-ALNS-B-v2"):
        from .rc_alns_v2 import RCALNSV2
        return RCALNSV2
    if name == "GCN-ALNS":
        from .gcn_alns import GCNALNS
        return GCNALNS
    # External paper-reproduction baselines (lazy-loaded from the new package to
    # keep the baselines import chain clean).
    if name == "RECR-D":
        from ..reproductions.recr_d import RECRD
        return RECRD
    if name == "HFWPF":
        from ..reproductions.hfwpf import HFWPF
        return HFWPF
    if name == "Standard-GA":
        from ..reproductions.ga_placement import StandardGA
        return StandardGA
    if name == "RA-MOMA-exact":
        from ..reproductions.ra_moma_exact import RAMOMAExact
        return RAMOMAExact
    if name == "RA-MOMA":
        from ..reproductions.ra_moma import RAMOMA
        return RAMOMA
    raise KeyError(f"unknown algorithm: {name}")


def baseline_names() -> list[str]:
    return list(_BASE.keys())
