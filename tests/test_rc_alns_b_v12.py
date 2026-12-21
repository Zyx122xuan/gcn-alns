"""Unit-level checks for the development-only v1.2 candidates."""
from gcnalns.algorithms.rc_alns_b_v12 import _Start, RCALNSBv12
from gcnalns.config import load_config
from gcnalns.core.model import Solution


def _weights():
    return {"random": 1.0, "criticality": 1.0, "high_risk": 1.0,
            "congested": 1.0, "over_backup": 1.0}


def test_v12b_excludes_empty_over_backup_without_step_score():
    s = _Start(load_config("config/dev/rc_alns_v12b.yaml"), empty_fix=True)
    calls = []

    def pick(names, weights):
        calls.append(tuple(names))
        return "over_backup" if "over_backup" in names else "random"

    s._roulette = pick
    current = Solution({0: [1]}, mode={0: False})
    assert s.choose_destroy(list(_weights()), _weights(), current) == "random"
    assert s.over_backup_excluded == 1
    assert calls == [tuple(_weights()), tuple(x for x in _weights() if x != "over_backup")]


def test_v12b_keeps_over_backup_draw_when_active():
    s = _Start(load_config("config/dev/rc_alns_v12b.yaml"), empty_fix=True)
    s._roulette = lambda names, weights: "over_backup"
    current = Solution({0: [1, 2]}, mode={0: True})
    assert s.choose_destroy(list(_weights()), _weights(), current) == "over_backup"
    assert s.over_backup_excluded == 0


def test_v12_round_modes_and_metadata():
    s = RCALNSBv12(load_config("config/dev/rc_alns_v12a.yaml"), seed=3, variant="a")
    assert s._round_config("hybrid").get("alns.m_max") == 2
    assert s._round_config("passive").get("alns.m_max") == 1
