"""Check the frozen 195 development inputs, or extract them from the local sources.

No sampling, configuration fitting, solver runs or archived result writes.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gcnalns.config import load_f43_config
from gcnalns.data.capacity import DEV_INPUTS, DEV_TRACE, TRACE, Measurement, _dev_windows
from gcnalns.data.f4_inputs import DAX_DIR, dax_graph_hash
from gcnalns.data.instance_builder import instance_to_dict, load_instance
from gcnalns.experiments.budget_panel import panel
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import content_hash, file_hash

# Historical Windows digest from 0117fb33, retained on cross-platform rebuilds.
LEGACY_F42_SHA256 = "8301dd186af0fb9fa7d59675ca4cb4285e4b8b9957dd143ccb39f7c37cc71c43"


def _portable(value):
    """Round only the fingerprint input, leaving the actual instance untouched."""
    if isinstance(value, dict):
        return {k: _portable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_portable(v) for v in value]
    if isinstance(value, float):
        return float(format(value, ".12g"))
    return value


def instance_digest(inst, *, legacy=False):
    doc = instance_to_dict(inst)
    if legacy:
        # Pre-F4.3 Windows check, before new optional fields and rounding.
        doc = deepcopy(doc)
        for sources in doc["meta"]["f4"]["external"].values():
            for source in sources:
                source.pop("files_bytes", None)
        return content_hash(doc)
    return content_hash(_portable(doc))


def _external_bytes(sources):
    if not sources:
        return []
    source, = sources
    sizes = source.get("files_bytes", [round(source["mb"] * 1e6)])
    if sum(sizes) / 1e6 != source["mb"]:
        raise ValueError("DAX byte counts disagree with external MB")
    return sizes


def collect(build, *, legacy=False):
    # Explicit paths make a missing full trace fatal during extraction and
    # exercise the small file during checks even on the original workstation.
    cfg = load_f43_config()
    cfg["resources"]["trace_path"] = TRACE if build else DEV_TRACE
    rows, dax, fingerprints, original = {}, {}, {}, {}
    for case in panel():
        path = case["path"]
        if build and case["group"] == "small":
            xml = DAX_DIR / load_json(path)["meta"]["file"]
            if not xml.is_file():
                raise FileNotFoundError(xml)
        inst = load_instance(path, cfg)
        meta = inst.meta
        fingerprints[inst.iid] = instance_digest(inst)
        if legacy:
            original[inst.iid] = instance_digest(inst, legacy=True)
        for i, mid in enumerate(meta["machine_ids"]):
            n = inst.continuum.nodes[i]
            value = Measurement(meta["window"], mid, n.cpu_cap, n.mem_cap, n.cpu_util,
                                n.mem_util, meta["start_s"], meta["end_s"])
            if rows.setdefault((value.window, mid), value) != value:
                raise ValueError(f"Inconsistent source for {mid} in {value.window}")
        if case["group"] == "small":
            f4 = meta["f4"]
            record = dict(
                sha256=meta["sha256"], graph_sha256=dax_graph_hash(inst.workflow),
                output_mb=f4["output_mb"],
                external_mb={k: files[0]["mb"] if files else 0
                             for k, files in f4["external"].items()},
                external_files_bytes={k: _external_bytes(files)
                                      for k, files in f4["external"].items()},
            )
            if dax.setdefault(meta["file"], record) != record:
                raise ValueError(f"Inconsistent volumes for {meta['file']}")
    counts = dict(instances=len(fingerprints), windows=len({w for w, _ in rows}),
                  machines=len({m for _, m in rows}), pairs=len(rows), workflows=len(dax))
    if tuple(counts.values()) != (195, 18, 3221, 9823, 5):
        raise ValueError(f"Unexpected panel coverage: {counts}")
    info = dict(counts=counts, f43_sha256=content_hash(fingerprints), dax=dax)
    if legacy:
        info["f42_sha256"] = content_hash(original)
    return rows, info


def export(rows, info):
    # csv.writer preserves the round-trip precision of Python floats.
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(Measurement._fields)
    writer.writerows(rows[k] for k in sorted(rows))
    with DEV_TRACE.open("wb") as out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as compressed:
            compressed.write(stream.getvalue().encode("utf-8"))
    info.update(source_cache_sha256=file_hash(TRACE), utilization_sha256=file_hash(DEV_TRACE),
                f42_sha256=LEGACY_F42_SHA256)
    DEV_INPUTS.write_text(json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="rebuild from full Parquet and XML")
    parser.add_argument("--legacy", action="store_true",
                        help="also require the original unrounded Windows F4.2 digest")
    args = parser.parse_args()
    rows, info = collect(args.build, legacy=args.legacy)
    if args.legacy and info["f42_sha256"] != LEGACY_F42_SHA256:
        raise ValueError("Legacy unrounded F4.2 digest differs from the original Windows export")
    if args.build:
        export(rows, info.copy())
    saved = load_json(DEV_INPUTS)
    if saved["f42_sha256"] != LEGACY_F42_SHA256 or any(saved[k] != v for k, v in info.items()):
        raise ValueError("Development inputs differ from the full-source export")
    digest = file_hash(DEV_TRACE)
    if digest != saved["utilization_sha256"]:
        raise ValueError("Development utilization SHA-256 mismatch")
    actual = _dev_windows(DEV_TRACE, digest)
    if {(w, mid): row for w, machines in actual.items() for mid, row in machines.items()} != rows:
        raise ValueError("Utilization records missing, extra or changed")
    print("Exported" if args.build else "Verified", info["counts"])
    print("F4.3 instance SHA-256 (12 significant digits)", info["f43_sha256"])
    if args.legacy:
        print("F4.2 instance SHA-256 (legacy)", info["f42_sha256"])


if __name__ == "__main__":
    main()
