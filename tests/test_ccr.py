"""All reporting tests use invented costs. No holdout instance is opened."""
from pathlib import Path
import os
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from scripts import ccr_stats as stats,ccr_report as report
from scripts.ccr_build import build,ccr,condition,load_json,OUT
from scripts.ccr_seal import check_partition
from scripts import v5_supplement as study


def test_transform_only_input_pressure_and_sla():
    z=next(e for e in load_json(OUT/"inputs.json")["entries"] if e["group"]=="real_medium"
           and e["tag"]=="raw" and e["workflow"]=="CyberShake")
    x=load_json(z["path"])
    cfg=study.configuration(study.BASE)
    assert condition(x,"c10")["status"]=="above"
    y,rec=build(x,"c1",cfg)
    assert ccr(y)==pytest.approx(1) and rec["multiplier"]==pytest.approx(1/ccr(x))
    assert x["nodes"]==y["nodes"] and x["tasks"]==y["tasks"]
    assert [k for k,v in x["data"].items() if not v]==[k for k,v in y["data"].items() if not v]
    assert y["deadline"]==y["meta"]["t_ref"]*x["meta"]["alpha"]
    empty=dict(x,data=dict.fromkeys(x["data"],0))
    assert condition(empty,"c1")["status"]=="zero"


def test_partition_only_the_five_authorized_families():
    dev=[dict(group="real_medium",seed=i,resources=i,snapshot=i,hour=i,iid=i,sha=i,family=i,topology=i)
         for i in range(5)]
    other=[dict(t,seed=i+10,resources=i+10,snapshot=i+10,hour=i+10,iid=i+10,sha=i+10) for i,t in enumerate(dev)]
    check_partition(other,dev)
    for k in ["resources","snapshot","hour","seed","iid","sha","family","topology"]:
        with pytest.raises(AssertionError):
            check_partition([dict(other[0],**{k:dev[1][k]}),*other[1:]],dev)


def test_cluster_and_sign():
    assert stats.sign_flip(pd.Series([1.,1.,1.]))==.25
    np.testing.assert_allclose(stats.holm([.02,.01,.9]),[.04,.03,.9])
    p=pd.DataFrame(dict(group="g",method="m",parent=["a","a","b"],ccr=[.4,.5,.5],both=[1,5,3],
                        pct=[0,10,1],comm=1.,backup=1.,extra=0.))
    z=stats.binned(p).iloc[0]
    assert z.pct==3 and z.used==2 and z.both==9


def test_full_report(tmp_path):
    # Match the standalone reporting process. On Windows, mixing the training
    # and plotting stacks can abort the interpreter on the first BLAS call.
    root=Path(__file__).resolve().parents[1]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(root),str(root/"src"),os.getenv("PYTHONPATH","")]))
    subprocess.run([sys.executable,str(Path(__file__).resolve()),str(tmp_path)],check=True,cwd=root,env=env)
    assert (tmp_path/"CCR.png").is_file()


def _full_report(tmp_path):
    report.OUT=tmp_path
    rows=[]
    for g in stats.GROUPS:
        for i in range(3):
            for r in range(2):
                for j,t in enumerate(["raw","c1","c10x"]):
                    for m in stats.ARMS:
                        diff=0 if m==stats.BASE else i-j
                        parent=g+str(i)
                        rows.append(dict(group=g,method=m,iid=parent+t if j else parent,parent=parent,tag=t,rep=r,
                           feasible=i!=2 and (not r or j==1),cost=100.+diff,primary=92.,backup=5.,
                           comm=2.+diff,reserve=0.,recovery=1.,extra=1.,first=1,seconds=1.,
                           sla="tight",workflow="LIGO",hour=i,family=i,ccr=[.01,1.,10.][j]))
    df=pd.DataFrame(rows)
    methods,pairs,matched,points=stats.analyse(df)
    assert np.allclose(matched.pct,matched.tag.map({"c1":-1.,"c10x":-2.})) and matched.both.eq(2).all()
    b=stats.balanced(df)
    assert b.both.eq(2).all()
    report.tables(methods,pairs,matched,b)
    report.figure(points,pairs)
    assert (tmp_path/"CCR.png").is_file()


if __name__=="__main__":
    _full_report(Path(sys.argv[1]))
