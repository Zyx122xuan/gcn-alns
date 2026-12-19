"""Sampling and prospective decision rules use constructed data only."""
from collections import Counter

import numpy as np

from gcnalns.experiments.run_budget_v2c import RC, RA, EXACT, SLAS, sample
from gcnalns.experiments.budget_report_v2c import thresholds, vector


def test_stratified_draw_is_stable():
    pool = [dict(workflow=str(w), sla=s, iid=f"{w}/{s}/{i}")
            for w in range(5) for s in SLAS for i in range(9)]
    selected = sample(pool)
    assert selected == sample(reversed(pool))
    assert len({r["iid"] for r in selected}) == 45
    assert set(Counter((r["workflow"], r["sla"]) for r in selected).values()) == {3}


def test_instance_vector_skips_unpaired_repeats():
    rows = {}
    for r in range(3):
        rows["a", RC, r, 2.] = dict(feasible=True, cost=[80., 110., 900.][r])
        rows["a", RA, r, 2.] = dict(feasible=r < 2, cost=100.)
        rows["a", EXACT, r, 2.] = dict(feasible=True)
        rows["a", RC, r, .5] = dict(feasible=r == 1)
        rows["a", EXACT, r, .5] = dict(feasible=False)
    assert vector(rows, "a") == [1,-5.,1,0,1]


def test_two_conjunctive_rules_and_strict_boundaries():
    samples = np.zeros((6,100,5))
    samples[:,:,:] = [1,-2,1,0,1]
    samples[1,:,0] = 0
    samples[2,:,1] = 0
    samples[3,:,1:3] = 0
    samples[4,:9,3] = -1  # exactly -3 pp
    samples[5,:,4] = 0
    flags = thresholds(samples, np.ones((20,100)))
    assert flags[:,0].tolist() == [True,False,False,False,True,True]
    assert flags[:,1].tolist() == [True,True,True,True,False,False]
    assert flags[:,2].tolist() == [True,False,False,False,False,False]
