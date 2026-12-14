"""Validate the approved DAX batch against the preflight and conflict audit."""
import csv
import math
from pathlib import Path

from gcnalns.data.dax_parser import parse_with_metadata


def main():
    out = Path("results/real_v1")
    with (out / "dax_conflicts.csv").open(encoding="utf8") as f:
        comparisons = {r["workflow"]: r for r in csv.DictReader(f)}
    with (out / "dax_preflight.csv").open(encoding="utf8") as f:
        manifest = list(csv.DictReader(f))
    rows, changes = [], []
    for entry in manifest:
        path = Path("data/raw/pegasus_dax") / entry["file"]
        raw, meta = parse_with_metadata(path)
        if any(str(meta[k]) != entry[k] for k in ("sha256", "tasks", "edges", "entries", "exits")):
            raise ValueError(f"Preflight mismatch for {path}")
        for side, workflow in (("parent", raw), ("child", parse_with_metadata(path, size_source="child")[0])):
            expected = float(comparisons[path.name][f"estimated_{side}_MB"])
            if not math.isclose(sum(workflow["files"].values()), expected, abs_tol=1e-8):
                raise ValueError(f"Volume mismatch for {path} ({side})")
        changes.extend(dict(file=path.name, **c) for c in meta.pop("changes"))
        rows.append(dict(workflow=raw["name"], **meta))
    for filename, table in [("dax_summary.csv", rows), ("dax_imputations.csv", changes)]:
        with (out / filename).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(f"Checked {len(rows)} graphs and {len(changes)} replacements")


if __name__ == "__main__":
    main()
