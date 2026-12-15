import numpy as np
import pandas as pd
from scripts.v5_gate_summary import bootstrap, compare, PARTS


def test_paired_savings_condition_on_shared_success():
    index=pd.MultiIndex.from_product([["i","j","k"],range(5)],names=["iid","rep"])
    a=pd.DataFrame({"cost":100.,"extra":1.,"feasible":True},index=index)
    for key in PARTS:
        a[key]=20.
    b,c=a.copy(),a.copy()
    b.loc["i","cost"]=90.
    b.loc["j","cost"]=104.
    b.loc["k","feasible"]=False
    for j in range(1,5):
        b.loc[("j",j),"feasible"]=False
    c.loc["j","feasible"]=False
    stats=compare(a,b)
    assert stats["used"]==2 and stats["both"]==6 and stats["losses"]==9
    assert np.isclose(stats["pct"],-3.)
    assert np.isclose(stats["feas_pp"],-60.)
    assert np.isclose(compare(a,b,c)["pct"],-10.)
    assert np.isclose(stats["pct_lo"],-10.) and np.isclose(stats["pct_hi"],4.)


def test_no_paired_cost_is_not_zero():
    d=pd.DataFrame({"iid":["i","j"],"x":[np.nan,np.nan],"y":[0.,0.]}).set_index("iid")
    b=bootstrap(d,100)
    assert np.isnan(b["x"]) and np.isnan(b["x_lo"]) and b["y"]==0.
