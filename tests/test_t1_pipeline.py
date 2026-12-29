"""Isolated pipeline smoke test. Use a small fixture and end the search early."""
import json

import pytest

from gcnalns.experiments.budget_panel import Clock, Cutoff
from results.v3_dev import run_t1 as run
from results.v3_dev.audit_t1 import audit_record
from test_v3_operators_f2 import fixture


@pytest.mark.parametrize("phase,method", [
    *((phase, method) for phase in ("main", "cross") for method in run.METHODS[:2]),
    *(("main", method) for method in run.METHODS[2:]),
])
def test_pipeline(monkeypatch, phase, method):
    _, cfg = run.configs(phase)
    inst = fixture(cfg, tree=True)
    original = Clock.read

    def short(self, *, stop=True):
        values = original(self, stop=stop)
        if stop and values[0] >= .35:
            raise Cutoff
        return values

    monkeypatch.setattr(Clock, "read", short)
    monkeypatch.setattr(run, "load_instance", lambda *a: inst)
    job = dict(method=method, iid=inst.iid, n="4", path="dummy", offset=970)
    raw = run.one_job((phase, job))
    record = json.loads(json.dumps(raw, allow_nan=False))
    assert record["history"] and record["deployments"]
    audit_record(record, inst, cfg)
    if method in run.RA:
        assert len(record["r1_history"]) == 4 and record["r1_stats"][-1]["complete"]


def test_pick_ties_and_cutoff():
    events = [(.1, None, 3), (.2, None, 3), (1.0000000001, None, 1)]
    assert run.best(events, .01) is None
    assert run.best(events, 1.) == events[0]
    assert run.best(events, 2.) == events[-1]
