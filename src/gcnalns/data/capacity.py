"""Resolve measured CPU and memory utilization without changing archived SLAs.

The default for legacy data is the original, shared utilization. New snapshots
can carry both measurements directly. A request for separate utilization on
an older snapshot requires the exact machine/window pair in the Alibaba trace.
"""
from __future__ import annotations

import csv
import gzip
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from ..config import Config, REPO_ROOT
from ..utils.io import load_json
from ..utils.provenance import file_hash


TRACE = REPO_ROOT / "data/real/alibaba_v2018_machine_windows.parquet"
TRACE_MANIFEST = TRACE.with_name("alibaba_manifest.json")
DEV_TRACE = TRACE.with_name("dev195_utilization.csv.gz")
DEV_INPUTS = TRACE.with_name("dev195_inputs.json")


class Measurement(NamedTuple):
    window: int
    machine_id: str
    cpu_cap: float
    mem_cap: float
    cpu_util: float
    mem_util: float
    start_s: int
    end_s: int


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
        columns=list(Measurement._fields),
    )
    if frame.empty or not frame.window.eq(window).all():
        raise ValueError(f"No eligible records for Alibaba window {window}")
    if frame.machine_id.duplicated().any():
        raise ValueError(f"Duplicate machine ID in Alibaba window {window}")
    return {r.machine_id: r for r in frame.itertuples(index=False)}


@lru_cache(maxsize=1)
def _dev_windows(path: Path, digest: str):
    """The export contains only eligible (window, machine_id) pairs in the frozen panel."""
    windows = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != list(Measurement._fields):
            raise ValueError("Invalid development utilization header")
        for w, mid, cpu, mem, u, v, start, end in rows:
            row = Measurement(int(w), mid, float(cpu), float(mem), float(u), float(v),
                              int(start), int(end))
            machines = windows.setdefault(row.window, {})
            if mid in machines:
                raise ValueError(f"Duplicate machine {mid} in window {w}")
            machines[mid] = row
    return windows


def _trace_rows(doc: dict, cfg: Config):
    meta = doc.get("meta", {})
    window, ids = meta.get("window"), meta.get("machine_ids")
    if (type(window) is not int or window < 0 or not isinstance(ids, list) or not ids
            or not all(isinstance(m, str) and m for m in ids) or len(set(ids)) != len(ids)
            or set(doc["nodes"]) != {str(i) for i in range(len(ids))}):
        raise ValueError(f"{doc['iid']} needs a window and one distinct machine_id per node "
                         "for separate utilization. Regenerate synthetic data with both measurements.")

    path = Path(cfg.get("resources.trace_path", TRACE)).resolve()
    expected = cfg.get("resources.trace_sha256")
    if ("trace_path" not in cfg.get("resources", {}) and expected is None
            and not path.exists()):
        path = DEV_TRACE
    if not path.is_file():
        raise FileNotFoundError(f"Missing utilization trace for {doc['iid']}: {path}")
    stat = path.stat()
    digest = _digest(path, stat.st_mtime_ns, stat.st_size)
    if expected is not None and digest != expected:
        raise ValueError("Utilization trace SHA-256 mismatch")
    if path in (TRACE, DEV_TRACE):
        manifest = load_json(TRACE_MANIFEST)
        source = digest
        if path == DEV_TRACE:
            info = load_json(DEV_INPUTS)
            if digest != info["utilization_sha256"]:
                raise ValueError("Development utilization SHA-256 mismatch")
            source = info["source_cache_sha256"]
        if source != manifest["cache_sha256"] or meta.get("raw", manifest["raw"]) != manifest["raw"]:
            raise ValueError("Alibaba utilization trace does not match the original snapshot")
    rows = (_dev_windows(path, digest).get(window, {}) if path == DEV_TRACE
            else _window(path, digest, window))
    for k, n in doc["nodes"].items():
        mid = ids[int(k)]
        r = rows.get(mid)
        if r is None:
            hint = f". For other instances supply the full trace at {TRACE}" if path == DEV_TRACE else ""
            raise ValueError(f"Missing eligible machine {mid} in window {window}{hint}")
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
