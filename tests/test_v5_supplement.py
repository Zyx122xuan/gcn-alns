from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import v5_supplement as study
from test_v4_cache import fixture_data,get_factory


@pytest.mark.parametrize("method,offer,restart",[("P2",False,False),("P2+L",True,False),
                                                ("P2+S",False,True),("P3",True,True)])
def test_independent_entry_controls(method,offer,restart):
    s,cfg=study.scheduler(method,0)
    assert s.ablation.get("gcn_destroy",True)==offer
    assert s.ablation.get("gcn_mode",True)
    _,inst,sol=fixture_data()
    s.phase_start=1
    a=SimpleNamespace(records=[[0,1]],restarts=1)
    o=study.Observation(s,a,method)
    with patch.object(study.operators,"repair_insert",o.restart):
        s._restart_solution(inst,get_factory(inst,cfg),sol,lambda i,k:0.,None)
    assert o.counts["restart_calls"]==1 and o.counts["guided_restarts"]==int(restart)


def test_last_outcome_and_weight(monkeypatch):
    s,_=study.scheduler("P3",0)
    s._roulette=lambda *args:"low_gcn"
    s.guided_steps=0
    monkeypatch.setattr(study,"stop",SimpleNamespace(value=0),raising=False)
    o=study.Observation(s,SimpleNamespace(records=[[0,1]],restarts=0),"P3")
    def _search():
        weights={"random":1.,"low_gcn":1.}
        for value in ("best","better","accepted"):
            d_name=s._roulette(list(weights),weights)
            outcome=s.scores[value]
        weights["low_gcn"]=5.
    _search()
    row=o.finish()
    assert row["selected"]==row["available"]==3
    assert row["best"]==row["better"]==1 and row["final_weight"]==5.


def test_weight_and_selection_denominators():
    import pandas as pd
    from scripts.v5_supplement_report import operator
    df=pd.DataFrame({"available":[0,4,8],"selected":[0,1,3],"best":[0,1,0],
                     "better":[0,0,1],"final_weight":[None,2.,4.]})
    row=operator(df)
    assert row["activated"]==2 and row["weight_mean"]==3.
    assert row["select_pct"]==pytest.approx(100/3) and row["improvement_pct"]==50.


def test_interaction_uses_p2_denominator_and_equal_instances():
    import pandas as pd
    from scripts.v5_supplement_report import interaction,weights
    block={}
    for method,cost in [("P2",[100,100,200,100]),("P2+L",[90,90,200,100]),
                        ("P2+S",[95,95,200,100]),("P3",[80,80,220,900])]:
        df=pd.DataFrame(dict(iid=["a","a","b","b"],rep=[1,2,1,2],cost=cost,
                             feasible=[True,True,True,False],comm=cost,primary=0,backup=0,reserve=0,recovery=0))
        block[method]=df.set_index(["iid","rep"])
    row=interaction(block,weights(2))
    assert row["cost"]==row["comm"]==2.5 and row["used"]==2
    assert row["cost_lo"]==-5 and row["cost_hi"]==10
