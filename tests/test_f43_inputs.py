"""F4.3 input identity, ordered external file boundaries and offline loading."""
from copy import deepcopy
import json

import pytest

from gcnalns.config import external_retry, load_f41_config, load_f42_config, load_f43_config
from gcnalns.data import f4_inputs
from gcnalns.data.capacity import DEV_INPUTS
from gcnalns.data.dax_parser import parse_with_metadata
from gcnalns.data.instance_builder import build_instance, instance_from_dict, instance_to_dict
from gcnalns.utils.provenance import config_hash, content_hash
from tools.dev195_inputs import _portable, instance_digest


def test_policy_and_config_hash_are_independent_of_dax_location():
    cfg, legacy = load_f43_config(), load_f42_config()
    assert cfg.get("f4.revision") == "4.2"
    assert external_retry(cfg) == "file"
    assert external_retry(legacy) == "request"
    assert config_hash(cfg) != config_hash(legacy)
    cfg["f4"]["external_retry"] = "request"
    assert cfg.data == legacy.data
    cfg["f4"]["inputs"]["dax_dir"] = "/tmp/elsewhere"
    assert config_hash(cfg) == config_hash(legacy)
    assert content_hash(cfg.data) != content_hash(legacy.data)
    cfg["f4"]["inputs"]["dax_layer"] = "device"
    assert config_hash(cfg) != config_hash(legacy)
    del legacy["f4"]["external_retry"]
    assert external_retry(legacy) == "request"
    for cfg, value in [(load_f41_config(), "file"), (load_f42_config(), "unknown")]:
        cfg["f4"]["external_retry"] = value
        with pytest.raises(ValueError, match="external_retry"):
            external_retry(cfg)


def test_portable_digest_rounds_only_floats_to_twelve_significant_digits():
    source = {"values": [0.0001234567891234567, 1234567891234567, 1234567891234.9]}
    assert _portable(source) == {"values": [0.000123456789123, 1234567891234567, 1234567891230.]}
    assert source["values"][0] == 0.0001234567891234567


def _dax(tmp_path, *, multi=True):
    path = tmp_path / "example.xml"
    extra = '<uses link="input" file="a" size="1000000"/>' if multi else ""
    path.write_text(f"""<adag>
        <job id="A" name="A" runtime="1">
          <uses link="input" file="x" size="2000000"/>
          <uses link="output" file="y" size="3000000"/>
        </job>
        <job id="B" name="B" runtime="2">
          <uses link="input" file="z" size="2000001"/>
          <uses link="input" file="y" size="500000"/>
          <uses link="input" file="empty" size="0"/>
          {extra}
        </job>
        <child ref="B"><parent ref="A"/></child>
    </adag>""", encoding="utf8")
    raw, meta = parse_with_metadata(path)
    machines = [dict(machine_id=str(i), cpu_cap=32. + i, mem_cap=100.,
                     cpu_util=i / 20, mem_util=i / 30, cpu_var=0., mem_var=0.)
                for i in range(6)]
    cfg = load_f43_config()
    cfg["f4"]["inputs"].update(dax_dir=tmp_path, dax_layer="edge")
    return build_instance(raw, machines, cfg, "dax", meta=meta), cfg


def test_uses_order_single_request_ignores_zero_and_parent_files(tmp_path):
    inst, cfg = _dax(tmp_path)
    doc = instance_to_dict(inst)
    expected = {"0": [dict(layer="edge", mb=2.)],
                "1": [dict(layer="edge", mb=3.000001, files_bytes=[2000001, 1000000])]}
    assert inst.meta["f4"]["external"] == expected
    assert inst.workflow.data[0, 1] == 3.
    old = deepcopy(doc)
    del old["meta"]["f4"]["external"]["1"][0]["files_bytes"]
    assert instance_digest(inst, legacy=True) == content_hash(old)
    assert instance_to_dict(instance_from_dict(old, cfg)) == doc
    # The read layer and aggregate come from the snapshot even with new defaults.
    cfg["f4"]["inputs"]["dax_layer"] = "device"
    assert instance_from_dict(old, cfg).meta["f4"]["external"] == expected
    old["meta"]["f4"]["external"]["1"][0]["mb"] += 1.
    with pytest.raises(ValueError, match="aggregate volumes"):
        instance_from_dict(old, cfg)
    (tmp_path / "example.xml").write_bytes(b"<adag/>")
    with pytest.raises(ValueError, match="SHA-256"):
        instance_from_dict(old, cfg)
    assert instance_to_dict(instance_from_dict(doc, cfg)) == doc


def test_single_file_keeps_original_instance_hash(tmp_path):
    inst, cfg = _dax(tmp_path, multi=False)
    doc = instance_to_dict(inst)
    assert doc["meta"]["f4"]["external"]["1"] == [dict(layer="edge", mb=2.000001)]
    assert instance_digest(inst, legacy=True) == content_hash(doc)
    cfg["f4"]["external_retry"] = "request"
    assert instance_to_dict(instance_from_dict(doc, cfg)) == doc


@pytest.mark.parametrize("sizes", [
    None, [], [3000001], (1, 3000000), [0, 3000001], [-1, 3000002],
    [True, 3000000], [1., 3000000], [2000001, 999999],
])
def test_snapshot_refuses_invalid_file_boundaries(tmp_path, sizes):
    inst, cfg = _dax(tmp_path)
    doc = instance_to_dict(inst)
    doc["meta"]["f4"]["external"]["1"][0]["files_bytes"] = sizes
    with pytest.raises(ValueError, match="files_bytes"):
        instance_from_dict(doc, cfg)


def test_bundled_dax_file_bytes_cover_all_tasks():
    workflows = json.loads(DEV_INPUTS.read_bytes())["dax"]
    assert len(workflows) == 5
    for record in workflows.values():
        sizes = record["external_files_bytes"]
        assert sizes.keys() == record["output_mb"].keys() == record["external_mb"].keys()
        for key, files in sizes.items():
            assert all(type(b) is int and b > 0 for b in files)
            assert sum(files) / 1e6 == record["external_mb"][key]
            sources = f4_inputs._dax_sources("cloud", files, include_files=True)
            assert len(sources) == bool(files)
            if files:
                assert ("files_bytes" in sources[0]) == (len(files) > 1)
