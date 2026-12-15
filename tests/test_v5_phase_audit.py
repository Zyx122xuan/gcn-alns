import math
from copy import deepcopy

import pytest

from scripts.v5_phase import ALNS, PHASE, Prefix, Audit
from scripts.v5_phase_summary import check_pair, retention
from test_v4_cache import fixture_data, solver


@pytest.mark.parametrize("deadline,first",[(0.01,None),(100.,0)])
def test_prefix_observer(deadline, first):
    cfg,inst,_ = fixture_data()
    inst.deadline = deadline
    cfg["alns"].update(max_iter=4,no_improve_stop=1,restarts=1)
    traces = []
    for _ in range(2):
        s = solver.ALNS(cfg,seed=55)
        audit = Audit(s)
        trace = Prefix(s,audit,traces[0] if traces else None)
        s.schedule(inst)
        trace.finish()
        assert (audit.records[0][0] if audit.records else None) == first
        assert len(trace.rows)==(1 if first==0 else audit.step+1)
        traces.append(trace.rows)
    assert traces[0] == traces[1]


def test_reject_mismatch_even_when_feasibility_matches():
    common = dict(iid="i",rep=0,offset=0,first=1,feasible=True,sha="input",steps=3,
                  group="small",sla="tight")
    pair = [dict(**common,method=ALNS,guided=0),
            dict(**common,method=PHASE,activation=2,guided=2)]
    h = "0"*64
    trace = [[h,None,h,None,h,h],[h]*6]
    other = deepcopy(trace)
    assert check_pair(pair,[trace,other])["checks"]==2
    for i in range(6):
        other[1][i] = "a"*64
        with pytest.raises(AssertionError):
            check_pair(pair,[trace,other])
        other[1][i] = h


def test_negative_retention_and_absent_denominator():
    assert retention(-2.,1.)==-50
    assert retention(-2.,-3.)==150
    assert math.isnan(retention(0.,-1.)) and math.isnan(retention(1.,-1.))
