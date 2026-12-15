import numpy as np
import pandas as pd
import pytest

from scripts.v5_medium_summary import block_stats, pair, ALNS, GCN
from scripts.v5_static import measure


def test_ccr_static_includes_control_edges():
    cfg={"links":{"table":{"a":{"bw":10},"b":{"bw":30}}},"f_std":1000}
    d=measure("x","synthetic","medium","x",[1000,3000],[0,40],cfg)
    assert d["zeros"]==1 and d["p50"]==20 and d["ccr"]==0.5


def test_bootstrap_keeps_pairs_and_does_not_weight_by_success_count():
    rows=[]
    for i in range(2):
        for r in range(5):
            for m in (ALNS,GCN):
                ok=(i==0 or r==0 or m==ALNS)
                p=10 if m==ALNS else (9 if i==0 else 12)
                rows.append(dict(iid=i,rep=r,method=m,feasible=ok,primary=p,cost=p,ccr=0.4,
                        comm=0.,backup=0.,reserve=0.,recovery=0.,workflow="w",load="low",hour=1,sla="tight"))
    pairs=pair(pd.DataFrame(rows))
    result=block_stats(pairs,2000)
    assert result["both"]==6 and result["a_n"]==10 and result["g_n"]==6
    assert result["pct_pairs"]==pytest.approx(-5.)
    assert result["pct"]==pytest.approx(5.)
    assert result["primary_pp"]==pytest.approx(5.)
    assert np.allclose([result["pct_lo"],result["pct_hi"]],[-10,20])
