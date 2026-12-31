"""The F4.2 development inputs must load without either local raw data source."""
import json

import pytest

from gcnalns.config import REPO_ROOT, load_f42_config
from gcnalns.data import capacity, f4_inputs
from gcnalns.data.instance_builder import instance_from_dict, instance_to_dict, load_instance
from gcnalns.utils.provenance import content_hash


PILOT = REPO_ROOT / "results/v32_dev/pilot_f42_01"
SMALL = "train_SIPHT_small_medium_r3_tight_draw1_real"


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(capacity, "TRACE", tmp_path / "missing.parquet")
    monkeypatch.setattr(f4_inputs, "DAX_DIR", tmp_path / "dax")
    return load_f42_config()


@pytest.fixture
def small_doc():
    return json.loads((REPO_ROOT / f"data/protocols/real_v1_gcn3/train/{SMALL}.json").read_bytes())


@pytest.mark.parametrize("iid", sorted(json.loads((PILOT / "manifest.json").read_bytes())["inputs"]))
def test_offline_inputs_match_archived_audit_and_sla(offline, iid):
    plan = json.loads((PILOT / "manifest.json").read_bytes())
    index = next(i for i, job in enumerate(plan["jobs"])
                 if job == {"iid": iid, "method": "v32", "seed": 970})
    row, = json.loads((PILOT / "raw" / f"{index:03d}.json").read_bytes())
    expected = json.loads((PILOT / "audit.json").read_bytes())[iid]

    inst = load_instance(REPO_ROOT / plan["inputs"][iid]["path"], offline)
    doc = instance_to_dict(inst)
    f4 = doc["meta"]["f4"]
    # The archived offline_audit.py hashed the aggregate DAX MB before file
    # boundaries were retained. Project out only the new optional field.
    external = {k: [{key: v for key, v in src.items() if key != "files_bytes"}
                    for src in sources] for k, sources in f4["external"].items()}
    inputs = ([doc[k] for k in ("nodes", "tasks", "edges", "data")] +
              [external, f4["resident_mem"], f4["output_mb"]])
    assert content_hash(inputs) == expected["data_hash_excluding_sla"]
    assert inst.iid == row["iid"] == iid
    assert f4["provenance"]["files"] == row["input_kind"]
    assert f4["sla"] == row["sla"]
    assert inst.deadline == row["sla"]["deadline_s"]
    assert inst.recovery_window == row["sla"]["task_delay_s"]


@pytest.mark.parametrize("source", ["trace", "dax"])
def test_missing_explicit_source_does_not_use_bundled_data(offline, small_doc, tmp_path, source):
    if source == "trace":
        offline["resources"]["trace_path"] = tmp_path / "custom.parquet"
    else:
        offline["f4"]["inputs"]["dax_dir"] = tmp_path / "custom_dax"
    with pytest.raises(FileNotFoundError):
        instance_from_dict(small_doc, offline)


@pytest.mark.parametrize("field,reason", [
    ("machine_order", "load"), ("window", "Missing eligible machine"),
    ("start_s", "capacity or time"), ("cpu_cap", "capacity or time"),
    ("mem_cap", "capacity or time"), ("load", "load"),
])
def test_bundled_utilization_rejects_inconsistent_snapshot(offline, small_doc, field, reason):
    meta = small_doc["meta"]
    if field == "machine_order":
        ids = meta["machine_ids"]
        ids[0], ids[1] = ids[1], ids[0]
    elif field == "window":
        meta["window"] = 999999
    elif field == "start_s":
        meta["start_s"] += 1
    else:
        small_doc["nodes"]["0"][field] += .01
    with pytest.raises(ValueError, match=reason):
        instance_from_dict(small_doc, offline)


def test_bundled_utilization_digest_checked(offline, small_doc, monkeypatch, tmp_path):
    damaged = tmp_path / "damaged.csv.gz"
    damaged.write_bytes(capacity.DEV_TRACE.read_bytes()[:-1])
    monkeypatch.setattr(capacity, "DEV_TRACE", damaged)
    with pytest.raises(ValueError, match="SHA-256"):
        instance_from_dict(small_doc, offline)


def test_pinned_full_trace_cannot_be_replaced(offline, small_doc):
    offline["resources"]["trace_sha256"] = "0" * 64
    with pytest.raises(FileNotFoundError):
        instance_from_dict(small_doc, offline)


def test_subset_cannot_substitute_another_machine_or_trace(offline, small_doc):
    small_doc["meta"]["machine_ids"][0] = "unknown"
    with pytest.raises(ValueError, match="Missing eligible machine"):
        instance_from_dict(small_doc, offline)
    small_doc["meta"]["raw"]["usage_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="original snapshot"):
        instance_from_dict(small_doc, offline)


def test_derived_dax_uses_configured_input_layer(offline, small_doc):
    offline["f4"]["inputs"]["dax_layer"] = "edge"
    inst = instance_from_dict(small_doc, offline)
    inputs = inst.meta["f4"]["external"].values()
    assert {x["layer"] for sources in inputs for x in sources} == {"edge"}


@pytest.mark.parametrize("field", ["sha256", "edge_volume", "original_xml"])
def test_bundled_dax_requires_matching_source_and_dependencies(offline, small_doc, field):
    meta = small_doc["meta"]
    if field == "sha256":
        meta["sha256"] = "0" * 64
    elif field == "edge_volume":
        small_doc["data"]["2,0"] += 1.
    else:
        # A locally present but corrupt XML must never be masked by the extract.
        f4_inputs.DAX_DIR.mkdir()
        (f4_inputs.DAX_DIR / meta["file"]).write_bytes(b"<adag/>")
    reason = "producer volumes" if field == "edge_volume" else "SHA-256"
    with pytest.raises(ValueError, match=reason):
        instance_from_dict(small_doc, offline)
