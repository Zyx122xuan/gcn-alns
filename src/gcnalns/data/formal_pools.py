"""Read only the preregistered eligible hour/tier pairs. No sampling or writes."""
from pathlib import Path

import pandas as pd

from .real_inputs import CACHE
from ..utils.io import load_json
from ..utils.provenance import file_hash


REGISTERED = (("low", (138, 143, 166)),
              ("medium", (133, 159, 180)),
              ("high", (177, 179, 188)))


def _read(cfg, windows, role, allowed, cache):
    # Freeze a copy of the request before doing any I/O. Subsets are useful
    # for the large appendix. No implicit widening to a complete tier.
    if not isinstance(windows, dict) or not windows:
        raise ValueError("explicit tier to hours mapping required")
    pairs = []
    for tier, hours in windows.items():
        if not isinstance(hours, (list, tuple)) or not hours:
            raise ValueError("empty or invalid hours")
        for hour in hours:
            if type(hour) is not int or (tier, hour) not in allowed:
                raise ValueError("unregistered tier/hour")
            pairs.append((tier, hour))
    flat = [h for _, h in pairs]
    if len(set(flat)) != len(flat):
        raise ValueError("duplicate hour")
    cache = Path(cache)
    manifest = load_json(cache.with_name("alibaba_manifest.json"))
    if manifest["cache_sha256"] != file_hash(cache) or manifest["config"] != cfg.get("real_v1.trace"):
        raise ValueError("P3 inputs changed")
    rows = pd.read_parquet(cache, filters=[("window", "in", flat), ("reason", "==", "eligible")])
    pools = {int(w): g.sort_values("machine_id").reset_index(drop=True) for w, g in rows.groupby("window")}
    if set(pools) != set(flat):
        raise ValueError("missing or unexpected hour")
    for tier, w in pairs:
        pool = pools[w]
        if (not pool.tier.eq(tier).all() or pool.machine_id.duplicated().any()
                or not pool.role.eq(role).all()):
            raise ValueError(f"Invalid machine pool {w}")
    return pools, manifest


def read_formal_pools(cfg, windows, *, role):
    """Explicit, nonempty subset of the registered pairs; original P3 role required."""
    if role != "unused":
        raise ValueError("formal role must be unused")
    return _read(cfg, windows, role, {(t, h) for t, hours in REGISTERED for h in hours}, CACHE)
