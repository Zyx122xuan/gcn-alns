"""Task X input lock tests. Only the two development samples may be loaded."""
from __future__ import annotations

import pytest

from results.f43_followup import inputs as x
from gcnalns.data.instance_builder import load_instance


def test_dry_lock_and_reload():
    lock = x.audit("dry")
    assert len(lock["cases"]) == 6
    assert [r["seed"] for r in lock["cases"]] == [139000000]*3 + [139000001]*3
    cfg = x.load_f43_config()
    for row in lock["cases"]:
        path = x.ROOT / row["path"]
        assert path.parent == x.HERE / "dry/small/instances"
        assert x.instance_to_dict(load_instance(path, cfg)) == x.load_json(path)


def test_audit_does_not_generate_or_schedule(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Audit should only read snapshots and source files")

    monkeypatch.setattr(x.reference, "small_triplet", forbidden)
    monkeypatch.setattr(x.reference, "instance_from_dict", forbidden)
    monkeypatch.setattr(x, "put", forbidden)
    x.audit("dry")


@pytest.fixture
def sample():
    out, plan = x.panel("dry")
    row = x.load_json(out / "lock.json")["cases"][0]
    return plan[0], x.load_json(x.ROOT / row["path"])


def test_reject_same_total_different_file_order(sample):
    plan, doc = sample
    rows = doc["meta"]["sample"]["external_sources"]
    files = next(items for items in rows.values() if len({r["file"] for r in items}) > 1)
    k = next(i for i, row in enumerate(files) if row["file"] != files[0]["file"])
    files[0], files[k] = files[k], files[0]
    with pytest.raises(ValueError, match="External file provenance"):
        x.check_sample(*plan, doc)


def test_reject_collapsed_multifile_input(sample):
    plan, doc = sample
    cloud = next(items[0] for items in doc["meta"]["f4"]["external"].values()
                 if items and "files_bytes" in items[0])
    del cloud["files_bytes"]
    with pytest.raises(ValueError, match="Cloud file boundaries"):
        x.check_sample(*plan, doc)


@pytest.mark.parametrize("attribute,error", [
    ("machine", "Machine IDs"), ("edge", "Retained edge bytes"),
    ("resident_mem", "resident_mem"), ("node", "Node attributes"), ("workload", "Task attributes"),
])
def test_reject_changed_mapping_or_resource(sample, attribute, error):
    plan, doc = sample
    if attribute == "machine":
        doc["meta"]["sample"]["machine_ids"].reverse()
    elif attribute == "edge":
        doc["data"][next(iter(doc["data"]))] += 1e-6
    elif attribute == "node":
        doc["nodes"]["0"]["mem_util"] += 0.01
    elif attribute == "workload":
        doc["tasks"]["0"]["workload"] += 1
    else:
        doc["meta"]["f4"][attribute]["0"] += 1
    with pytest.raises(ValueError, match=error):
        x.check_sample(*plan, doc)


def test_reject_wrong_service_tier(sample):
    _, doc = sample
    with pytest.raises(ValueError, match="SLA mismatch"):
        x.check_sla(doc, "medium", x.load_f43_config())


def test_retry_record_constraints():
    first = 139000000
    failures = [dict(seed=first + 1000*i, error="no capacity for F4 HEFT task 0") for i in range(20)]
    last = dict(seed=first + 20000, error=None)
    record = dict(first_seed=first, seed=last["seed"], attempts=[*failures, last])
    x.check_seeds(record, first)
    with pytest.raises(ValueError, match="attempt count"):
        x.check_seeds(dict(record, attempts=[*failures, last, last]), first)
    with pytest.raises(ValueError, match="Retry seed"):
        x.check_seeds(dict(record, attempts=[*failures[1:], last]), first)
    failures[0]["error"] = "corrupt source"
    with pytest.raises(ValueError, match="Unregistered retry"):
        x.check_seeds(record, first)
