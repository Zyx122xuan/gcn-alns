"""Separate static deployment capacities for newly built and legacy snapshots."""

from copy import deepcopy
from dataclasses import replace
import json

import pandas as pd
import pytest

from gcnalns.config import Config, load_config, load_f3_config
from gcnalns.core.model import Solution
from gcnalns.core.schedule_eval import check_resource_feasibility
from gcnalns.data.instance_builder import (
    build_instance, generate_instances, instance_from_dict, instance_to_dict, load_instance,
)
from gcnalns.utils.provenance import file_hash


def config(**resources):
    return Config({**load_config().data, "resources": {"utilization": "separate", **resources}})


def machines():
    return [
        dict(machine_id=mid, cpu_cap=10., mem_cap=10., cpu_util=cpu, mem_util=mem,
             cpu_var=0., mem_var=0., window=7, start_s=700, end_s=800, reason="eligible")
        for mid, cpu, mem in [("A", .1, .9), ("B", .9, .1)]
    ]


def sample(cfg):
    wf = dict(name="pair", jobs={i: dict(runtime=1) for i in range(2)}, edges=[], files={})
    return build_instance(wf, machines(), cfg, "demo",
                          meta=dict(window=7, machine_ids=["A", "B"], start_s=700, end_s=800))


def test_constructor_and_round_trip_use_embedded_values_without_external_table(tmp_path):
    cfg = config(trace_path=tmp_path/"unused.parquet")
    inst = sample(cfg)
    a, b = inst.continuum.nodes.values()
    assert a.load == b.load == .5
    assert (a.res_cpu, a.res_mem, b.res_cpu, b.res_mem) == pytest.approx((9, 1, 1, 9))
    for host in [0, 1]:
        both = Solution(placement={0: [host], 1: [host]})
        assert not check_resource_feasibility(inst, both)
        assert check_resource_feasibility(sample(load_config()), both)
    assert check_resource_feasibility(inst, Solution(placement={0: [0], 1: [1]}))
    a.queue_wait = 2.5
    doc = instance_to_dict(inst)
    assert doc["nodes"]["0"]["cpu_util"] == .1
    assert "queue_wait" not in doc["nodes"]["1"]
    assert instance_to_dict(instance_from_dict(doc)) == doc
    path = tmp_path/"pair.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert instance_to_dict(load_instance(path, cfg)) == doc
    legacy = load_instance(path, config(utilization="shared"))
    assert legacy.continuum.nodes[0].res_mem == 5


def test_synthetic_f3_profile_needs_no_trace(tmp_path):
    cfg = load_f3_config()
    cfg.data["resources"]["trace_path"] = tmp_path/"unused.parquet"
    cfg.data["workflow_types"] = ["Montage"]
    cfg["scales"]["workflow_tasks"]["small"] = 6
    cfg["scales"]["resource_nodes"]["small"] = 4
    path, = generate_instances(cfg, tmp_path, n=1, scenarios=["medium"])
    inst = load_instance(path, cfg)
    assert len(inst.continuum.nodes) == 4
    for n in inst.continuum.nodes.values():
        assert n.cpu_util != n.mem_util
        assert n.res_mem == pytest.approx(n.mem_cap*(1-n.mem_util))


@pytest.mark.parametrize("cpu,mem", [(.1, None), (None, .9), (-.1, 1.1),
                                      (float("nan"), .5), (.1, .1)])
def test_invalid_node_rejected(cpu, mem):
    node = sample(load_config()).continuum.nodes[0]
    with pytest.raises(ValueError):
        replace(node, cpu_util=cpu, mem_util=mem)


def test_no_silent_fallback_on_missing_measurements():
    doc = instance_to_dict(sample(config()))
    del doc["nodes"]["1"]["cpu_util"]
    with pytest.raises(ValueError, match="Incomplete"):
        instance_from_dict(doc, config())
    doc = instance_to_dict(sample(load_config()))
    doc["meta"] = {}
    with pytest.raises(ValueError, match="Regenerate"):
        instance_from_dict(doc, config())
    with pytest.raises(ValueError, match="resources.utilization"):
        instance_from_dict(doc, config(utilization="typo"))


@pytest.fixture
def trace(tmp_path):
    # The same machine in another window has the same mean and opposite utilization.
    a, b = machines()
    rows = [b, dict(a, window=6, cpu_util=.9, mem_util=.1), a, dict(b, reason="excluded")]
    path = tmp_path/"trace.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return config(trace_path=path, trace_sha256=file_hash(path))


def test_legacy_lookup_preserves_archive_and_sla(trace):
    doc = instance_to_dict(sample(load_config()))
    assert "cpu_util" not in doc["nodes"]["0"] and "mem_util" not in doc["nodes"]["0"]
    original = deepcopy(doc)
    upgraded = instance_from_dict(doc, trace)
    assert upgraded.continuum.nodes[0].res_mem == pytest.approx(1.)
    assert upgraded.continuum.nodes[1].res_mem == pytest.approx(9.)
    assert doc == original == instance_to_dict(instance_from_dict(doc))
    upgraded_dict = instance_to_dict(upgraded)
    for n in upgraded_dict["nodes"].values():
        del n["cpu_util"], n["mem_util"]
    assert upgraded_dict == original


@pytest.mark.parametrize("override", [
    {"window": 8}, {"machine_ids": ["A", "A"]}, {"machine_ids": ["A", "Z"]},
    {"machine_ids": ["A"]}, {"end_s": 801},
])
def test_unknown_or_inconsistent_snapshot(trace, override):
    doc = instance_to_dict(sample(load_config()))
    doc["meta"].update(override)
    with pytest.raises(ValueError):
        instance_from_dict(doc, trace)


def test_capacity_or_aggregate_mismatch(trace):
    for key in ("cpu_cap", "mem_cap", "load"):
        doc = instance_to_dict(sample(load_config()))
        doc["nodes"]["0"][key] += .01
        with pytest.raises(ValueError, match="capacity|load"):
            instance_from_dict(doc, trace)


def test_changed_and_duplicate_trace_records_rejected(trace):
    doc = instance_to_dict(sample(load_config()))
    instance_from_dict(doc, trace)
    path = trace.get("resources.trace_path")
    pd.DataFrame(machines()+machines()).to_parquet(path)
    with pytest.raises(ValueError, match="SHA-256"):
        instance_from_dict(doc, trace)
    with pytest.raises(ValueError, match="Duplicate"):
        instance_from_dict(doc, config(trace_path=path))
