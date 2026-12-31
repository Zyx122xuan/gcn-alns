"""Task W input tests use toy data, public registration and dry snapshots only."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from results.f43_formal import inputs as w


def toy():
    tasks = [
        dict(id="A", name="work_ID1", outputFiles=["middle", "other"]),
        dict(id="B", name="work_ID2", parents=["A"],
             inputFiles=["z", "middle", "empty", "a"]),
        dict(id="C", name="step", parents=["B"], inputFiles=["empty", "a"]),
    ]
    sizes = dict(middle=10, other=95, empty=0, a=3, z=11)
    return dict(workflow=dict(
        specification=dict(tasks=tasks, files=[dict(id=f, sizeInBytes=b) for f, b in sizes.items()]),
        execution=dict(tasks=[dict(id="A", runtimeInSeconds=7), dict(id="B", runtimeInSeconds=0),
                              dict(id="C", runtimeInSeconds=3)])))


def convert(doc, tmp_path):
    src = tmp_path / "toy.json"
    src.write_text(json.dumps(doc), encoding="utf8")
    return w.convert(src, "toy")


def test_input_order_control_edges_outputs_and_replacement(tmp_path):
    raw, meta = convert(toy(), tmp_path)
    assert raw["files"] == {(0, 1): 10 / 1e6, (1, 2): 0.}
    assert raw["jobs"][1]["runtime"] == 7
    assert meta["changes"] == [dict(target="B", kind="work", method="job_type", unit="s",
                                     original=0., replacement=7.)]
    assert meta["f4"]["output_mb"] == {"0": 105 / 1e6, "1": 0., "2": 0.}
    assert meta["f4"]["external"] == {
        "0": [], "1": [dict(layer="cloud", mb=14 / 1e6, files_bytes=[11, 3])],
        "2": [dict(layer="cloud", mb=3 / 1e6)]}


@pytest.mark.parametrize("problem", ["negative", "fraction", "absent", "nonparent", "unknown"])
def test_bad_file_metadata_fails(tmp_path, problem):
    doc = toy()
    spec = doc["workflow"]["specification"]
    if problem == "nonparent":
        spec["tasks"][2]["inputFiles"].append("middle")
    elif problem == "unknown":
        spec["tasks"][1]["inputFiles"].append("unknown")
    else:
        spec["files"][-1]["sizeInBytes"] = {"negative": -1, "fraction": .5, "absent": None}[problem]
    with pytest.raises(ValueError):
        convert(doc, tmp_path)


@pytest.mark.parametrize("request_hours", [
    None, {}, {"low": []}, {"medium": [7]}, {"low": [138]}, {"low": [2, 9]},
    {"medium": [2]}, {"high": [29, 29]}, {"low": [2.]}, {"low": ["2"]},
])
def test_reject_before_io(monkeypatch, request_hours):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid hour reached I/O")

    monkeypatch.setattr(w.formal_pools, "load_json", unexpected)
    monkeypatch.setattr(w.formal_pools, "file_hash", unexpected)
    monkeypatch.setattr(pd, "read_parquet", unexpected)
    with pytest.raises(ValueError):
        w.read_formal_pools(w.load_f43_config(), request_hours)


def test_filtered_read_with_only_mock_records(monkeypatch):
    cfg = w.load_f43_config()
    monkeypatch.setattr(w.formal_pools, "load_json", lambda p: {
        "cache_sha256": "test", "config": cfg.get("real_v1.trace")})
    monkeypatch.setattr(w.formal_pools, "file_hash", lambda p: "test")

    def stub(path, *, filters):
        assert filters == [("window", "in", [47, 99]), ("reason", "==", "eligible")]
        return pd.DataFrame(dict(window=[47, 99], role=["unused"] * 2,
                                 tier=["low", "high"], machine_id=["m1", "m2"]))

    monkeypatch.setattr(pd, "read_parquet", stub)
    pools, _ = w.read_formal_pools(cfg, {"low": [47], "high": [99]})
    assert set(pools) == {47, 99}


def test_registered_metadata_and_historical_separation():
    rows = w.graphs("formal")
    assert len(rows) == 22 and len({r["family"] for r in rows}) == 13
    assert sum(r["n"] for r in rows) * 9 == 25596
    assert len(w.USED) == 56
    assert min(abs(h - old) for _, hours in w.WINDOWS for h in hours for old in w.USED) == 2


def test_dry_lock_and_diagnostics():
    root = w.HERE / "dry"
    lock = w.load_json(root / "lock.json")
    assert lock["config_hash"] == w.config_hash(w.load_f43_config())
    assert lock["cases_sha256"] == w.content_hash(lock["cases"])
    w.check_panel("dry", lock["cases"], w.graphs("dry"))
    assert (root / "input_table.csv").read_bytes() == w.table(lock["cases"])
    assert [r["window"] for r in lock["cases"][::3]] == [7, 33, 72, 7, 33]


def test_locked_file_never_replaced(tmp_path):
    path = tmp_path / "lock.json"
    w.write_once(path, b"first")
    w.write_once(path, b"first")
    with pytest.raises(ValueError, match="Refusing"):
        w.write_once(path, b"other")
    assert path.read_bytes() == b"first"
