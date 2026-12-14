from graphlib import CycleError

import pytest

from gcnalns.data.dax_parser import parse, parse_with_metadata


def test_golden_workflow(tmp_path):
    path = tmp_path / "Inspiral_3.xml"
    path.write_text("""<adag xmlns="urn:dax" jobCount="3">
      <job id="p" name="run" runtime="3">
        <uses file="data" size="2500000" link="output"/>
        <uses file="extra" size="500000" link="output"/>
      </job>
      <job id="q" name="run" runtime="-1">
        <uses file="data" size="2000000" link="input"/>
      </job>
      <job id="z" name="zip" runtime="1"/>
      <child ref="q"><parent ref="p"/></child>
      <child ref="z"><parent ref="q"/></child>
    </adag>""")
    raw, meta = parse_with_metadata(path)
    assert raw == dict(name="LIGO", jobs={i: dict(runtime=t, cpu=1, mem=1)
                                         for i, t in enumerate([3, 3, 1])},
                       edges=[(0, 1), (1, 2)], files={(0, 1): 2.5, (1, 2): 0})
    assert parse(path, size_source="child")["files"][0, 1] == 2
    assert meta["imputed"] and meta["runtime_imputed"] == 1
    assert meta["edges_imputed"] == 0 and meta["control_edges"] == 1
    assert meta["critical_path_s"] == 7 and meta["entries"] == meta["exits"] == 1
    path.write_text(path.read_text().replace("</adag>", '<child ref="p"><parent ref="q"/></child></adag>'))
    with pytest.raises(CycleError):
        parse(path)


def test_cross_size_fallback_is_only_for_large_epigenomics(tmp_path):
    for size, runtime in [(24, 0), (46, 3), (100, 7), (997, -1)]:
        (tmp_path / f"Epigenomics_{size}.xml").write_text(
            f'<adag><job id="x" name="map" runtime="{runtime}"/></adag>')
    raw, meta = parse_with_metadata(tmp_path / "Epigenomics_997.xml")
    assert raw["jobs"][0]["runtime"] == 5
    assert meta["changes"][0]["method"] == "other_sizes"
    with pytest.raises(ValueError, match="No positive runtime"):
        parse(tmp_path / "Epigenomics_24.xml")
