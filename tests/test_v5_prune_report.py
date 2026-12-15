import numpy as np
import pandas as pd
from scripts.v5_prune_report import weights,bootstrap
from scripts.v5_gate_summary import bootstrap as legacy


def test_matched_instance_weights_and_missing():
    z=pd.DataFrame(dict(iid=["i1"]*5+["i2"]*5+["i3"]*5,rep=list(range(5))*3,
                        pct=[1.]+[np.nan]*4+[3.]*5+[np.nan]*5)).set_index(["iid","rep"])
    result=bootstrap(z,weights(3))
    assert result["used"]==2 and result["pct"]==2.
    for k,v in legacy(z).items():
        assert np.isclose(result[k],v)


def test_no_joint_feasibility():
    z=pd.DataFrame(dict(iid=["i1","i2"],rep=[1,1],pct=[np.nan,np.nan])).set_index(["iid","rep"])
    result=bootstrap(z,weights(2))
    assert result["used"]==0 and np.isnan(result["pct"])
