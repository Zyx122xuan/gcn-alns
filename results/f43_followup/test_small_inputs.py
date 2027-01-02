"""Run from the repository root. Only W dry inputs and in-memory fixtures are used."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path.cwd()
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "src")]
import small_opt_reference as ref
from gcnalns.config import load_f43_config
from gcnalns.data.instance_builder import instance_from_dict, instance_to_dict


DRY = ROOT / "results/f43_formal/dry"
ROW = json.loads((DRY / "lock.json").read_bytes())["cases"][0]
PARENT = ROOT / ROW["path"]
assert PARENT.parent == DRY / "instances" and ROW["sla"] == "tight"


@pytest.fixture
def toy(monkeypatch):
    """Two writers of one file, repeated references, native inputs and a zero file."""
    doc = json.loads(PARENT.read_bytes())
    tasks = [
        dict(id="A", outputFiles=["u", "shared"]),
        dict(id="B", outputFiles=["shared", "v"]),
        dict(id="C", parents=["B", "A"], inputFiles=[
            "z", "u", "shared", "zero", "shared", "a", "v"]),
    ]
    sizes = dict(shared=11, v=13, a=73, u=7, z=71, zero=0)
    files = [dict(id=f, sizeInBytes=b) for f, b in sizes.items()]
    graph = json.dumps(dict(workflow=dict(specification=dict(tasks=tasks, files=files)))).encode()
    doc.update(iid="toy", tasks={str(i): doc["tasks"][str(i)] for i in range(3)},
               edges=[[0, 2], [1, 2]], data={"0,2": 18 / 1e6, "1,2": 24 / 1e6})
    doc["meta"].update(file="toy.json", graph="toy.json", sha256=hashlib.sha256(graph).hexdigest())
    f4 = doc["meta"]["f4"]
    f4["provenance"]["proxy_tasks"] = [0, 1, 2]
    f4["output_mb"] = {"0": 18 / 1e6, "1": 24 / 1e6, "2": 0.}
    f4["external"] = {"0": [], "1": [],
                      "2": [dict(layer="cloud", mb=144 / 1e6, files_bytes=[71, 73])]}
    snapshot = Path("synthetic-w.json")
    original = Path.read_bytes

    def read(path):
        if path == snapshot:
            return json.dumps(doc).encode()
        if path == ROOT / "data/wfinstances/toy.json":
            return graph
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    return snapshot, doc


@pytest.mark.parametrize("n,seed,part,expected,sources", [
    (1, 5, [2], [71, 7, 11, 11, 73, 13], [None, 0, 1, 0, None, 1]),
    (2, 0, [1, 2], [71, 7, 11, 73], [None, 0, 0, None]),
    (3, 0, [0, 1, 2], [71, 73], [None, None]),
])
def test_native_and_cut_files_in_declaration_order(toy, n, seed, part, expected, sources):
    path, _ = toy
    inst = ref.small_instance(path, n, 2, "tight", seed, load_f43_config())
    sample = inst.meta["sample"]
    assert sample["task_indices"] == part
    row, = inst.meta["f4"]["external"][str(n - 1)]
    assert row == dict(layer="cloud", mb=sum(expected) / 1e6, files_bytes=expected)
    assert [u["parent"] for u in sample["external_sources"][str(n - 1)]] == sources
    assert sum(expected) + sum(round(mb * 1e6) for mb in inst.workflow.data.values()) == 186


def test_source_digest_and_edge_size_are_checked_before_sampling(toy, monkeypatch):
    path, doc = toy
    monkeypatch.setattr(ref.random, "Random", lambda *_: pytest.fail("draw on corrupt data"))
    digest = doc["meta"]["sha256"]
    doc["meta"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        ref.small_triplet(path, 2, 0, load_f43_config())
    doc["meta"]["sha256"] = digest
    doc["data"]["1,2"] += 1e-6
    with pytest.raises(ValueError, match="aggregate edge bytes"):
        ref.small_triplet(path, 2, 0, load_f43_config())


def test_all_dry_graphs_keep_w_edge_and_native_file_totals():
    for row in json.loads((DRY / "lock.json").read_bytes())["cases"]:
        path = ROOT / row["path"]
        assert path.parent == DRY / "instances"
        _, digest, ids, reads = ref._small_source(path)
        assert digest == row["sha"] and len(ids) == len(reads) == row["n"]


def test_domain_shortage_does_not_silently_reduce_node_count(toy):
    path, doc = toy
    for node in doc["nodes"].values():
        if node["layer"] == "edge":
            node["fault_domain"] = "one"
    with pytest.raises(ValueError, match="distinct fault domains"):
        ref.small_instance(path, 2, 2, "medium", 0, load_f43_config())


def test_w_dry_source_mapping_limits_and_round_trip():
    cfg = load_f43_config()
    original = json.loads(PARENT.read_bytes())
    graph = ROOT / "data/wfinstances" / original["meta"]["file"]
    tasks = json.loads(graph.read_bytes())["workflow"]["specification"]["tasks"]
    group = ref.small_triplet(PARENT, 6, 0, cfg, first_seed=139000000)
    assert set(group) == {"tight", "medium", "loose"}
    assert len({i.iid for i in group.values()}) == 3
    for tier, inst in group.items():
        s = inst.meta["sample"]
        assert s == group["tight"].meta["sample"]
        assert s["attempts"] == [{"seed": 139000000, "error": None}]
        assert s["source_sha256"] == ROW["sha"] and s["source_iid"] == ROW["iid"]
        assert s["task_ids"] == [tasks[i]["id"] for i in s["task_indices"]]
        assert s["machine_ids"] == [original["meta"]["machine_ids"][k] for k in s["node_indices"]]
        doc = instance_to_dict(inst)
        assert len(doc["tasks"]) == len(doc["nodes"]) == 6
        assert list(doc["tasks"].values()) == [original["tasks"][str(i)] for i in s["task_indices"]]
        assert list(doc["nodes"].values()) == [original["nodes"][str(i)] for i in s["node_indices"]]
        for layer in ("cloud", "edge", "device"):
            assert len({v["fault_domain"] for v in doc["nodes"].values() if v["layer"] == layer}) == 2
        t = group["tight"].meta["t_ref"]
        sc = cfg["sla"]["scenarios"][tier]
        assert inst.deadline == t * sc["alpha"]
        assert inst.recovery_window == t * sc["beta"]
        assert inst.meta["f4"]["original_sla"]["deadline"] == inst.deadline
        assert instance_to_dict(instance_from_dict(json.loads(json.dumps(doc)), cfg)) == doc


def test_heft_capacity_failure_retries_whole_triplet(monkeypatch):
    calls = []

    def once(doc, cfg):
        calls.append(doc["meta"]["sla_scenario"])
        if len(calls) == 2:
            raise RuntimeError("no capacity for F4 HEFT task 3")
        return instance_from_dict(doc, cfg)

    monkeypatch.setattr(ref, "instance_from_dict", once)
    group = ref.small_triplet(PARENT, 6, 1, load_f43_config())
    assert calls == ["tight", "medium", "tight", "medium", "loose"]
    for inst in group.values():
        s = inst.meta["sample"]
        assert s["r"] == 1 and s["seed"] == 130001061
        assert s["attempts"] == [
            dict(seed=130000061, error="no capacity for F4 HEFT task 3"),
            dict(seed=130001061, error=None)]
    # A retry and another sample may have the same actual RNG seed.
    other = ref.small_triplet(PARENT, 6, 0, load_f43_config(), first_seed=130001061)
    assert group["tight"].iid != other["tight"].iid


def test_exhaustion_reports_initial_draw_plus_twenty_retries(monkeypatch):
    def no_capacity(*_):
        raise ValueError("F4 reference HEFT could not construct a capacity-feasible placement")

    monkeypatch.setattr(ref, "instance_from_dict", no_capacity)
    with pytest.raises(ref.SmallDrawError) as err:
        ref.small_triplet(PARENT, 8, 0, load_f43_config())
    assert [a["seed"] for a in err.value.attempts] == [130000080 + i * 1000 for i in range(21)]


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_unrelated_errors_are_never_retried(monkeypatch, error):
    calls = []

    def bad(*_):
        calls.append(1)
        raise error("broken model data")

    monkeypatch.setattr(ref, "instance_from_dict", bad)
    with pytest.raises(error, match="broken model data"):
        ref.small_triplet(PARENT, 6, 0, load_f43_config())
    assert calls == [1]
