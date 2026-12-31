"""Recreate the nominal control on the 195 development inputs using 0117fb33.

Run from the repository root after 'git archive --format=zip
--output=.test_tmp/U_0117fb33_src.zip 0117fb33 src/gcnalns'. The archive
provides only Python code. All input paths still point at this checkout.
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    src = ROOT / ".test_tmp/U_0117fb33_src.zip"
    assert src.is_file()
    sys.path.insert(0, str(src / "src"))
    import gcnalns.config as config
    assert str(src) in config.__file__
    config.REPO_ROOT = ROOT
    config.FROZEN_CONFIG_PATH = ROOT / "config/frozen/rc_alns_v1.yaml"
    from gcnalns.algorithms.ba_heft import ba_heft
    from gcnalns.core.cost import compute_cost
    from gcnalns.core.schedule_eval import compute_schedule
    from gcnalns.data.capacity import DEV_TRACE
    from gcnalns.data.instance_builder import instance_to_dict, load_instance
    from gcnalns.data.links import get_factory
    from gcnalns.experiments.budget_panel import panel
    from gcnalns.utils.provenance import content_hash

    cfg = config.load_f42_config()
    cfg["resources"]["trace_path"] = DEV_TRACE
    rows = {}
    for case in panel():
        inst = load_instance(case["path"], cfg)
        record = dict(external_retry="request", sla=inst.meta["f4"]["sla"],
                      sha256=content_hash(instance_to_dict(inst)))
        if case["group"] == "small":
            fac = get_factory(inst, cfg)
            for backup, key in [(False, "single"), (True, "full")]:
                sol = ba_heft(inst, cfg, backup=backup)
                base = compute_schedule(inst, sol, fac, cfg)
                record[key] = compute_cost(inst, sol, base, fac, cfg).as_dict()
        rows[inst.iid] = record
    assert len(rows) == 195
    out = HERE / "reference_f42.json"
    if out.exists():
        assert rows == json.loads(out.read_bytes())
    else:
        out.write_text(json.dumps(rows, sort_keys=True, allow_nan=False, indent=1) + "\n",
                       encoding="utf8", newline="\n")
    print("0117fb33", len(rows), content_hash({k: r["sha256"] for k, r in rows.items()}))


if __name__ == "__main__":
    main()
