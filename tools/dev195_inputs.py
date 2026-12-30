"""Check the frozen 195 development inputs, or extract them from the local sources.

No sampling, configuration fitting, solver runs or archived result writes.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gcnalns.config import load_f42_config
from gcnalns.data.capacity import DEV_INPUTS, DEV_TRACE, TRACE, Measurement, _dev_windows
from gcnalns.data.f4_inputs import DAX_DIR, dax_graph_hash
from gcnalns.data.instance_builder import instance_to_dict, load_instance
from gcnalns.experiments.budget_panel import panel
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import content_hash, file_hash


def collect(build):
    # Explicit paths make a missing full trace fatal during extraction and
    # exercise the small file during checks even on the original workstation.
    cfg = load_f42_config()
    cfg["resources"]["trace_path"] = TRACE if build else DEV_TRACE
    rows, dax, fingerprints = {}, {}, {}
    for case in panel():
        path = case["path"]
        if build and case["group"] == "small":
            xml = DAX_DIR / load_json(path)["meta"]["file"]
            if not xml.is_file():
                raise FileNotFoundError(xml)
        inst = load_instance(path, cfg)
        meta = inst.meta
        fingerprints[inst.iid] = content_hash(instance_to_dict(inst))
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
            )
            if dax.setdefault(meta["file"], record) != record:
                raise ValueError(f"Inconsistent volumes for {meta['file']}")
    counts = dict(instances=len(fingerprints), windows=len({w for w, _ in rows}),
                  machines=len({m for _, m in rows}), pairs=len(rows), workflows=len(dax))
    if tuple(counts.values()) != (195, 18, 3221, 9823, 5):
        raise ValueError(f"Unexpected panel coverage: {counts}")
    return rows, dict(counts=counts, f42_sha256=content_hash(fingerprints), dax=dax)


def export(rows, info):
    # csv.writer preserves the round-trip precision of Python floats.
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(Measurement._fields)
    writer.writerows(rows[k] for k in sorted(rows))
    with DEV_TRACE.open("wb") as out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as compressed:
            compressed.write(stream.getvalue().encode("utf-8"))
    info.update(source_cache_sha256=file_hash(TRACE), utilization_sha256=file_hash(DEV_TRACE))
    DEV_INPUTS.write_text(json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="rebuild from full Parquet and XML")
    args = parser.parse_args()
    rows, info = collect(args.build)
    if args.build:
        export(rows, info)
    saved = load_json(DEV_INPUTS)
    if any(saved[k] != v for k, v in info.items()):
        raise ValueError("Development inputs differ from the full-source export")
    digest = file_hash(DEV_TRACE)
    if digest != saved["utilization_sha256"]:
        raise ValueError("Development utilization SHA-256 mismatch")
    actual = _dev_windows(DEV_TRACE, digest)
    if {(w, mid): row for w, machines in actual.items() for mid, row in machines.items()} != rows:
        raise ValueError("Utilization records missing, extra or changed")
    print("Exported" if args.build else "Verified", info["counts"])
    print("F4.2 instance SHA-256", info["f42_sha256"])


if __name__ == "__main__":
    main()
