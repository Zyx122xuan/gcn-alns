from pathlib import Path

import pytest

from gcnalns.algorithms.heft import HEFT
from gcnalns.config import Config, load_config, load_real_config
from gcnalns.core.dag import schedule_order, topological_order
from gcnalns.core.model import Task, Workflow


def test_execution_ties_and_defaults():
    wf = Workflow("ties", {i: Task(i, 1) for i in range(4)}, [(2, 0)], {})
    original = topological_order(wf)
    assert original == [3, 2, 0, 1]
    real = load_real_config()
    assert schedule_order(wf, real) == original
    wf.tasks[1].ranku = wf.tasks[2].ranku = 5
    assert schedule_order(wf, real) == [2, 1, 3, 0]
    assert schedule_order(wf, load_config()) == schedule_order(wf, Config({})) == original
    with pytest.raises(ValueError, match="schedule.order"):
        schedule_order(wf, Config({"schedule": {"order": "invalid"}}))


@pytest.mark.skipif(not Path("data/real/alibaba_v2018_machine_windows.parquet").exists(),
                    reason="Requires local P3 cache and raw DAX files")
def test_heft_eft_matches_every_preview_task(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.check_schedule_order import audit
    rows = list(audit((HEFT,)))
    assert len(rows) == len({r["iid"] for r in rows}) == 60
    assert sum(r["tasks"] for r in rows) == 3060
    for r in rows:
        assert r["order_matches"] and r["resource_ok"], r
        assert r["different_tasks"] == 0 and r["max_error_s"] < 1e-9, r
