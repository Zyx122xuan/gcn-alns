"""Unit tests for the P2 communication audit. No raw data needed."""
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

spec = importlib.util.spec_from_file_location(
    "audit_dax_conflicts", Path(__file__).resolve().parents[1] / "tools/audit_dax_conflicts.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_intersection_includes_equal_files_in_total_but_not_ratio():
    root = ET.fromstring("""
    <adag xmlns="urn:dax">
      <job id="a" name="make">
        <uses file="unused" link="output" size="999"/>
        <uses file="x" link="output" size="20"/>
        <uses file="y" link="output" size="10"/>
      </job>
      <job id="b" name="read">
        <uses file="x" link="input" size="10"/>
        <uses file="y" link="input" size="10"/>
        <uses file="other" link="input" size="100"/>
      </job>
      <child ref="b"><parent ref="a"/></child>
    </adag>""")
    row = audit.compare(audit.transfers(audit.read_jobs(root), root))
    assert row[1] == [("a", "b", "x", 20, 10, 0.5)]
    report = audit.summarize("sample", [row])
    assert report["observed_change_pct"] == 50
    assert report["estimated_parent_MB"] == 30 / 1e6
    assert report["ratio_p99"] == 0.5


def test_medians_use_observed_edges_only_and_each_side_independently():
    kind = ("a", "b")
    other = ("a", "c")
    totals, pairs = audit.compare([
        ("1", "2", kind, [("m", 10, 5), ("n", 10, 5)]),
        ("1", "3", other, [("x", 100, 100)]),
        ("1", "4", kind, [("bad", -5, -5)]),
        ("1", "5", ("c", "d"), [("bad2", -2, -2)]),
        ("1", "6", kind, []),
        ("1", "7", ("d", "e"), []),
    ])
    assert len(pairs) == 2
    assert totals["type_median"] == totals["dag_median"] == 1
    assert totals["control"] == 2
    assert totals["estimated_parent"] == 120 + 20 + 60
    assert totals["estimated_child"] == 110 + 10 + 55


def test_no_conflict_or_observations():
    row = audit.compare([("a", "b", ("a", "b"), [("f", 0, 0), ("g", 1, 1)])])
    summary = audit.summarize("sample", [row])
    assert summary["ratio_p50"] is None
    assert summary["observed_change_pct"] == 0
    with pytest.raises(ValueError, match="No observed transfers"):
        audit.compare([("a", "b", ("a", "b"), [("f", -2, -2)])])


@pytest.mark.parametrize("child_input", ["", '<uses link="input" file="other" size="40"/>'])
def test_no_shared_file_retains_zero_byte_dependency(child_input):
    root = ET.fromstring(f"""
    <adag xmlns="urn:dax">
      <job id="p" name="make"><uses link="output" file="x" size="24000"/></job>
      <job id="c" name="zip">{child_input}
        <uses link="output" file="archive.zip" size="202"/>
      </job>
      <child ref="c"><parent ref="p"/></child>
    </adag>""")
    edges = list(audit.transfers(audit.read_jobs(root), root))
    volume = audit.edge_volumes(edges)["p", "c"]
    assert volume.source == "control"
    assert volume.parent_bytes == volume.child_bytes == 0
    report = audit.summarize("zip", [audit.compare(edges)])
    assert report["control_edges"] == 1
    assert report["type_median"] == report["dag_median"] == 0
    assert report["estimated_change_pct"] is None


def test_pooled_ratios_and_byte_weighted_percent_change():
    rows = [audit.compare([("a", "b", ("a", "b"), [("x", p, c)])])
            for p, c in [(10, 5), (100, 200)]]
    summary = audit.summarize("both", rows)
    assert summary["ratio_p50"] == 1.25
    assert summary["ratio_p90"] == pytest.approx(1.85)
    assert summary["ratio_p100"] == 2
    assert summary["estimated_change_pct"] == pytest.approx(100 * (110 - 205) / 205)
