"""Check the same T1 calls with and without T2 logging on controlled synthetic data."""
from collections import Counter
from itertools import islice
import json
import multiprocessing as mp
from unittest.mock import patch

import pytest

from results.v3_dev.ablation import audit, run
from test_v3_operators_f2 import fixture


@pytest.mark.parametrize("method", run.METHODS)
def test_trajectory(method):
    def execute(cls):
        class Short(cls):
            def _plan(self, instance):
                yield from islice(super()._plan(instance), 3)
        a, b, opts = run.configure(method)
        for cfg in a,b:
            cfg.data["alns"].update(max_iter=35, no_improve_stop=5)
        inst = fixture(b, n=5, tree=True)
        alg = (Short(a, b, 973, opts, method) if cls is run.Observed else
               Short(a, b, 973, options=opts))
        alg.schedule(inst)
        if cls is run.Observed:
            assert len(alg.details) == len(alg.rounds)
            for r, detail in zip(alg.rounds, alg.details):
                audit.check_controls(dict(mode=r.mode, iterations=r.iterations, events=len(r.events),
                                          r1=[r.r1_calls,r.r1_removed], **detail), audit.controls(method))
        return [(r.mode, r.seed, r.iterations, r.r1_calls, r.r1_removed,
                 [(e[2], run.pr.deployment(e[3])) for e in r.events]) for r in alg.rounds]
    assert execute(run.Observed) == execute(run.RCALNSV3)


def _smoke(method):
    _, cfg, _ = run.configure(method)
    inst = fixture(cfg, n=4, tree=True)
    with patch.object(run, "load_instance", return_value=inst):
        data = run.one_job(dict(iid=inst.iid, path="synthetic", method=method, n="4", offset=973))
    record = json.loads(json.dumps(data, allow_nan=False))
    totals, counters = audit.audit_record(record, inst, cfg)
    return method, totals["feasible_rows"], counters["steps"]


def test_production_clock_and_replay():
    with mp.get_context("spawn").Pool(10) as pool:
        rows = pool.map(_smoke, run.METHODS)
    assert len(rows) == 10
    assert all(count > 0 and steps > 0 for method, count, steps in rows)


def test_pilot_coverage():
    jobs = run.make_jobs()
    pilot = run.pilot_jobs(jobs)
    assert len(pilot) == 26 and len(jobs) == 7200
    counts = Counter(j["method"] for j in pilot)
    assert set(counts) == set(run.METHODS) and min(counts.values()) >= 2
    assert all(j in jobs for j in pilot)
    assert len({(j["iid"], j["offset"], j["method"]) for j in pilot}) == 26
