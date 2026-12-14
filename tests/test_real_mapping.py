from pathlib import Path

import pytest

from gcnalns.config import load_config, load_real_config
from gcnalns.data.layering import build_nodes


def machines():
    return [dict(machine_id=f"m{i}", cpu_cap=96, mem_cap=100,
                 cpu_util=i/10, mem_util=i/10, cpu_var=i/100, mem_var=i/100,
                 failure_domain_1=0, failure_domain_2="abc") for i in range(10)]


def test_real_mapping_keeps_cross_layer_domains_and_rates():
    rows, cfg = machines(), load_real_config()
    nodes = build_nodes(rows, cfg, cap_ref=.5)
    alt = build_nodes(rows, cfg, fd_source="trace2", cap_ref=.5)
    control = build_nodes(rows, cfg, capacity_mode=cfg.get("layering.sensitivity_mode"))
    assert {n.layer for n in nodes.values()} == {"cloud", "edge", "device"}
    assert {n.fault_domain for n in nodes.values()} == {"fd1-0"}
    assert {n.fault_domain for n in alt.values()} == {"fd2-abc"}
    for i, n in nodes.items():
        base = {"cloud": 3000, "edge": 1750, "device": 500}[n.layer]
        assert n.compute == pytest.approx(base * max(.7, min(1.3, (1-i/10)/.5)))
        assert control[i].layer == n.layer
        assert control[i].compute == pytest.approx(500 + 2500*(1-i/10))
        layer = cfg["layering"]["layers"][n.layer]
        assert n.failure_rate == pytest.approx(layer["base_failure_rate"]*(1+.5*i/10+.5*i/9))
        assert n.cost_coef == layer["cost_coef"]
        assert n.res_mem == pytest.approx(100*(1-i/10))
    for bad in (None, 0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cap_ref"):
            build_nodes(rows, cfg, cap_ref=bad)
    with pytest.raises(ValueError, match="domain source"):
        build_nodes(rows, cfg, fd_source="trace3", cap_ref=.5)


def test_hash_fallback_and_synthetic_isolation():
    rows = machines()
    assert build_nodes(rows, load_config()) == build_nodes(rows, load_config(), fd_source="hash")
    for i, missing in enumerate([None, "", float("nan"), "<NA>"]):
        rows[i]["failure_domain_1"] = missing
    del rows[4]["failure_domain_1"]
    rows[0]["failure_rate"] = 0.002
    cfg = load_real_config()
    fallback = build_nodes(rows, cfg, cap_ref=.35)
    hashed = build_nodes(rows, cfg, fd_source="hash", cap_ref=.35)
    assert all(fallback[i] == hashed[i] for i in range(5))
    assert fallback[5].fault_domain != hashed[5].fault_domain
    assert build_nodes(rows, load_config())[0].failure_rate == 0.002


def test_event_and_domain_limits(monkeypatch):
    import pandas as pd
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.audit_real_domains import domain_stats, event_stats
    cfg = load_real_config()
    end = cfg.get("real_v1.trace.duration_s")
    events = pd.DataFrame(dict(machine_id=["a", "b", "b", "b", "a"], time_stamp=[0, 1, 2, 3, end],
                               status=["USING", "INSTALL", "USING", "INSTALL", "INSTALL"]))
    stats = event_stats(events, cfg["real_v1"]["trace"])
    assert stats["losses"] == stats["affected"] == 1
    rows = machines()
    assert domain_stats(build_nodes(rows, cfg, cap_ref=.5))["max_pairs"] == 0
    rows[-1]["failure_domain_1"] = 1
    audit = domain_stats(build_nodes(rows, cfg, cap_ref=.5))
    assert audit["domains"] == 2 and audit["largest"] == 9
    assert audit["max_pairs"] == 9


@pytest.mark.skipif(not Path("data/real/alibaba_v2018_machine_windows.parquet").exists(),
                    reason="Requires P3 local inputs")
def test_mapping_matches_both_preview_profiles(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.preview_real_capacity import preview_cases
    cfg = load_real_config()
    checked = 0
    for _, key, sample, expected, _, _, ref, _ in preview_cases():
        if key["method"] in ("absolute", "hybrid"):
            actual = build_nodes(sample.to_dict("records"), cfg, capacity_mode=key["method"], cap_ref=ref)
            for i, node in actual.items():
                assert (node.layer, node.compute) == (expected[i].layer, expected[i].compute)
                assert node.fault_domain == f"fd1-{sample.iloc[i].failure_domain_1}"
            checked += len(actual)
    assert checked == 300
