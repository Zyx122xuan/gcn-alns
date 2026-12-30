"""Resolve measured CPU and memory utilization without changing archived SLAs.

The default for legacy data is the original, shared utilization. New snapshots
can carry both measurements directly. A request for separate utilization on
an older snapshot requires the exact machine/window pair in the Alibaba trace.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..config import Config, REPO_ROOT
from ..utils.io import load_json
from ..utils.provenance import file_hash


TRACE = REPO_ROOT / "data/real/alibaba_v2018_machine_windows.parquet"


def separate_utilization(cfg: Config | None, *, embedded: bool = False) -> bool:
    default = "separate" if embedded else "shared"
    mode = cfg.get("resources.utilization", default) if cfg is not None else default
    if mode not in ("shared", "separate"):
        raise ValueError(f"Unknown resources.utilization: {mode!r}")
    return mode == "separate"


@lru_cache(maxsize=4)
def _digest(path: Path, mtime_ns: int, size: int) -> str:
    # Cache only while the file identity is unchanged.
    return file_hash(path)


@lru_cache(maxsize=24)
def _window(path: Path, digest: str, window: int):
    import pandas as pd

    frame = pd.read_parquet(
        path, filters=[("window", "==", window), ("reason", "==", "eligible")],
        columns=["window", "machine_id", "cpu_cap", "mem_cap", "cpu_util", "mem_util",
                 "start_s", "end_s"],
    )
    if frame.empty or not frame.window.eq(window).all():
        raise ValueError(f"No eligible records for Alibaba window {window}")
    if frame.machine_id.duplicated().any():
        raise ValueError(f"Duplicate machine ID in Alibaba window {window}")
    return {r.machine_id: r for r in frame.itertuples(index=False)}


def _trace_rows(doc: dict, cfg: Config):
    meta = doc.get("meta", {})
    window, ids = meta.get("window"), meta.get("machine_ids")
    if (type(window) is not int or window < 0 or not isinstance(ids, list) or not ids
            or not all(isinstance(m, str) and m for m in ids) or len(set(ids)) != len(ids)
            or set(doc["nodes"]) != {str(i) for i in range(len(ids))}):
        raise ValueError(f"{doc['iid']} needs a window and one distinct machine_id per node "
                         "for separate utilization. Regenerate synthetic data with both measurements.")

    path = Path(cfg.get("resources.trace_path", TRACE)).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing utilization trace for {doc['iid']}: {path}")
    stat = path.stat()
    digest = _digest(path, stat.st_mtime_ns, stat.st_size)
    expected = cfg.get("resources.trace_sha256")
    if expected is not None and digest != expected:
        raise ValueError("Utilization trace SHA-256 mismatch")
    if path == TRACE:
        manifest = load_json(path.with_name("alibaba_manifest.json"))
        if digest != manifest["cache_sha256"] or meta.get("raw", manifest["raw"]) != manifest["raw"]:
            raise ValueError("Alibaba utilization trace does not match the original snapshot")
    rows = _window(path, digest, window)
    for k, n in doc["nodes"].items():
        mid = ids[int(k)]
        r = rows.get(mid)
        if r is None:
            raise ValueError(f"Missing eligible machine {mid} in window {window}")
        if (n["cpu_cap"] != r.cpu_cap or n["mem_cap"] != r.mem_cap
                or meta.get("start_s", r.start_s) != r.start_s
                or meta.get("end_s", r.end_s) != r.end_s):
            raise ValueError(f"Snapshot capacity or time mismatch for {mid} in window {window}")
        # Node.__post_init__ checks the original aggregate load and both measurements.
        yield k, (float(r.cpu_util), float(r.mem_util))


def resolve_utilization(doc: dict, cfg: Config | None) -> dict:
    """Return a complete map of node keys to measurement pairs, or {} for shared."""
    nodes = doc["nodes"]
    embedded = any("cpu_util" in n or "mem_util" in n for n in nodes.values())
    if not separate_utilization(cfg, embedded=embedded):
        return {}
    if not embedded:
        return dict(_trace_rows(doc, cfg))
    if any(n.get("cpu_util") is None or n.get("mem_util") is None for n in nodes.values()):
        raise ValueError("Incomplete embedded CPU/memory utilization")
    return {k: (n["cpu_util"], n["mem_util"]) for k, n in nodes.items()}
