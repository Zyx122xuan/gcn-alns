"""Small F4 input and profile tests. No search, archived runs or batch generation."""
from copy import deepcopy
import json

import pytest

from gcnalns.config import load_f3_config, load_f4_config
from gcnalns.data.dax_parser import parse_with_metadata
from gcnalns.data.instance_builder import (
    build_instance, instance_from_dict, instance_to_dict, load_instance,
)


def machines():
    return [dict(machine_id=str(i), cpu_cap=32. + i, mem_cap=100.,
                 cpu_util=i / 20, mem_util=i / 30, cpu_var=0., mem_var=0.,
                 cost_coef=10. + i) for i in range(6)]


def graph():
    return dict(name="fork", jobs={0: dict(runtime=10.), 1: dict(runtime=20.),
                                   2: dict(runtime=1., cpu=2., mem=3.)},
                edges=[(0, 1), (0, 2)], files={(0, 1): 99., (0, 2): 20.})


def test_graph_with_proxy_preserves_nonunit_demands_and_varies_price():
    cfg = load_f4_config()
    inst = build_instance(graph(), machines(), cfg, "test")
    f4 = inst.meta["f4"]
    assert f4["provenance"]["files"] == "graph_prefix_proxy"
    assert f4["provenance"]["proxy_tasks"] == [0, 1]
    assert f4["output_mb"] == {"0": 99., "1": 1., "2": 1.}
    assert f4["external"] == {"0": [{"layer": "edge", "mb": 1.}], "1": [], "2": []}
    tasks = inst.workflow.tasks
    assert tasks[0].resource == 2.5
    assert tasks[0].mem == 3.25
    assert f4["resident_mem"]["0"] == pytest.approx(.05 * 3.25)
    assert tasks[1].resource > tasks[0].resource
    assert (tasks[2].resource, tasks[2].mem) == (2., 3.)
    nodes = sorted(inst.continuum.nodes.values(), key=lambda n: n.compute)
    assert nodes[-1].compute > nodes[0].compute
    assert nodes[-1].cost_coef / nodes[-1].compute > nodes[0].cost_coef / nodes[0].compute
    cfg["f4"]["inputs"]["cpu_range"][1] = 7.
    assert f4["provenance"]["options"]["cpu_range"] == [1., 4.]


def test_legacy_to_f4_both_loaders_apply_sla_once_and_preserve_original(tmp_path):
    legacy = build_instance(graph(), machines(), load_f3_config(), "demo", "tight",
                            node_options={"capacity_mode": "synthetic", "fd_source": "hash"})
    doc = instance_to_dict(legacy)
    original = deepcopy(doc)
    cfg = load_f4_config()
    converted = instance_from_dict(doc, cfg)
    assert converted.recovery_window == cfg["sla"]["scenarios"]["tight"]["resume_s"]
    assert converted.meta["f4"]["original_sla"]["recovery_window"] == doc["recovery_window"]
    assert doc == original
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(doc), encoding="utf8")
    snapshot = instance_to_dict(converted)
    assert instance_to_dict(load_instance(path, cfg)) == snapshot
    cfg["f4"]["inputs"]["price_reference"] *= 2
    assert instance_to_dict(instance_from_dict(snapshot, cfg)) == snapshot
    for profile in (None, load_f3_config()):
        with pytest.raises(ValueError, match="explicit F4"):
            instance_from_dict(snapshot, profile)
    del snapshot["meta"]["f4"]["resident_mem"]["1"]
    with pytest.raises(ValueError, match="resident_mem"):
        instance_from_dict(snapshot, cfg)


def test_explicit_files_prices_demand_and_sla():
    cfg = load_f4_config()
    cfg["f4"]["inputs"].update(demand_mode="provided", price_mode="provided")
    cfg["sla"]["mode"] = "explicit"
    files = dict(output_mb={"0": 120., "1": 0., "2": 0.},
                 external={"0": [], "1": [{"layer": "device", "mb": 2.}], "2": []},
                 resident_mem={"0": .2, "1": .3, "2": .1})
    inst = build_instance(graph(), machines(), cfg, "test", meta={"f4": files},
                          deadline=7., recovery_window=.2)
    assert inst.deadline == 7. and inst.recovery_window == .2
    assert inst.workflow.tasks[0].mem == inst.workflow.tasks[0].resource == 1.
    assert inst.continuum.nodes[1].cost_coef == 11.
    assert inst.meta["f4"]["provenance"]["files"] == "provided"
    assert all(inst.meta["f4"][k] == v for k, v in files.items())
    with pytest.raises(ValueError, match="requires both"):
        build_instance(graph(), machines(), cfg, "missing")
    files["output_mb"]["0"] = 1.
    with pytest.raises(ValueError, match="exceeds committed"):
        build_instance(graph(), machines(), cfg, "bad", meta={"f4": files},
                       deadline=7., recovery_window=.2)


def test_dax_external_and_distinct_outputs_checked_against_snapshot(tmp_path):
    path = tmp_path / "sample.xml"
    path.write_text('''<adag>
      <job id="A" name="a" runtime="1">
        <uses link="output" file="x" size="2000000"/>
        <uses link="output" file="y" size="3000000"/>
      </job>
      <job id="B" name="b" runtime="1">
        <uses link="input" file="x" size="500000"/>
        <uses link="input" file="w" size="1000000"/>
        <uses link="input" file="z" size="2000000"/>
      </job>
      <job id="C" name="c" runtime="1">
        <uses link="input" file="x" size="2000000"/>
        <uses link="output" file="result" size="1000000"/>
      </job>
      <child ref="B"><parent ref="A"/></child>
      <child ref="C"><parent ref="A"/></child>
    </adag>''', encoding="utf8")
    raw, meta = parse_with_metadata(path)
    cfg = load_f4_config()
    cfg["f4"]["inputs"].update(dax_dir=tmp_path, dax_layer="edge")
    inst = build_instance(raw, machines(), cfg, "dax", meta=meta)
    f4 = inst.meta["f4"]
    assert f4["output_mb"] == {"0": 5., "1": 0., "2": 1.}
    assert f4["external"] == {"0": [], "1": [{"layer": "edge", "mb": 3.}], "2": []}
    assert inst.workflow.data[0, 1] == inst.workflow.data[0, 2] == 2.
    doc = json.loads(json.dumps(instance_to_dict(inst)))
    raw["files"][0, 1] = 42.
    with pytest.raises(ValueError, match="producer volumes"):
        build_instance(raw, machines(), cfg, "dax", meta=meta)
    path.write_text("<adag/>", encoding="utf8")
    with pytest.raises(ValueError, match="SHA-256"):
        build_instance(raw, machines(), cfg, "dax", meta=meta)
    assert instance_to_dict(instance_from_dict(doc, cfg)) == doc


@pytest.mark.parametrize("option,value", [
    ("price_mode", "legacy"), ("entry_layer", "unknown"), ("price_exponent", float("nan")),
    ("resident_share", -1.), ("cpu_range", [4., 1.]), ("entry_mb", -1.),
])
def test_invalid_input_parameters(option, value):
    cfg = load_f4_config()
    cfg["f4"]["inputs"][option] = value
    with pytest.raises(ValueError):
        build_instance(graph(), machines(), cfg, "bad")
