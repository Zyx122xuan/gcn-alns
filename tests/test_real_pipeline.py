import pytest
import pandas as pd

from gcnalns.core.recovery import RecoveryResult
from gcnalns.eval.metrics import fault_metrics


@pytest.fixture
def pipeline(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import real_studies
    return real_studies


def test_real_plan_and_probe(pipeline):
    main=list(pipeline.jobs("main"))
    assert [len(x[1]) for x in main]==[45,30]
    assert len(list(pipeline.jobs("ablation")))==14
    assert all(len(job[1])==15 for job in pipeline.jobs("sensitivity"))
    for stage in pipeline.STAGES[:-1]:
        for job in pipeline.jobs(stage):
            assert all("_large_" not in iid for iid in job[1])
    probe,=pipeline.jobs("probe")
    assert len(probe[1])==3 and set(probe[1])<=set(pipeline.ids("large"))
    assert len(probe[2])==10 and probe[3:5]==(1,800)
    frame=pd.DataFrame(dict(algorithm=method,runtime=1,verify_time=2)
                       for method in probe[2] for _ in probe[1])
    assert pipeline.estimate_probe(frame).remaining_runs.sum()==180


def test_domain_recovery_fields_and_validation_gate(pipeline):
    from scripts.real_learn import choose
    from tools.diagnose_real_sla import classify
    fields=fault_metrics(RecoveryResult(by_kind={"task":[1,2],"node":[0],"link":[]}))
    assert fields["r_max_task"]==2 and fields["avg_r_task"]==1.5
    assert fields["r_max_link"] is None and fields["n_faults_by_kind"]["link"]==0
    r=dict(iid="a",rep=0,evaluation_split="val",feasible=True)
    assert choose(dict(a2_on=[r],a2_off=[r]))[0]=="a2_off"
    with pytest.raises(ValueError):
        choose(dict(a2_on=[dict(r,evaluation_split="test")],a2_off=[r]))
    row=dict(ALNS_cbase=9,ALNS_rmax=2,deadline_s=10,budget_s=3,ALNS=0)
    assert classify(row,"ALNS")==("deadline","recovered_only")
    assert classify(dict(row,deadline_s=12,budget_s=1),"ALNS")==("budget","budget")


def test_single_round_selection(pipeline):
    from scripts.select_real_v2 import OPTIONS,choose
    assert OPTIONS==[(mode,w) for mode in ("a2_on","a2_off") for w in (.25,.5,1.)]
    rows=[dict(mode=m,w6=w,passed=150,count=270,cost=10.) for m,w in OPTIONS]
    assert choose(rows) is rows[0]
    rows[2].update(passed=151,cost=90.)
    assert choose(rows) is rows[2]
    rows[-1].update(passed=151,cost=80.)
    assert choose(rows) is rows[-1]  # ALNS comparison does not veto the winner
    with pytest.raises(ValueError):
        choose(rows[:-1])
    rows[0]["count"]=269
    with pytest.raises(ValueError):
        choose(rows)


def test_expansion_train_only(pipeline):
    from scripts.expand_real_teacher import PROTOCOL,PROTOCOL2
    from gcnalns.utils.io import load_json
    from gcnalns.utils.provenance import assert_disjoint
    old=load_json(PROTOCOL)["splits"]
    new=load_json(PROTOCOL2)["splits"]
    assert_disjoint(new)
    for role in ("val","test"):
        assert [(r["iid"],r["sha256"]) for r in new[role]]==[
            (r["iid"],r["sha256"]) for r in old[role]]
    assert len(new["train"])==486
    assert len({r["resource_sha256"] for r in new["train"]})==162
    original={r["iid"]:load_json(PROTOCOL.parent/r["path"])["meta"] for r in old["train"]}
    draws=set()
    for r in new["train"]:
        m=load_json(PROTOCOL2.parent/r["path"])["meta"]
        parent=m.get("parent_iid",r["iid"])
        ref=original[parent]
        assert (m["sha256"],m["window"])==(ref["sha256"],ref["window"])
        draws.add((parent,m["seed"]-ref["seed"]))
    assert draws=={(key,d) for key in original for d in (0,100000,200000)}


def test_separate_main_queues(pipeline):
    from scripts import real_baselines
    assert pipeline.TEST!=real_baselines.TEST==pipeline.BASELINES
    assert "GCN-ALNS" not in real_baselines.METHODS
    for job in pipeline.jobs("main"):
        assert job[2:5]==(["GCN-ALNS"],10,1000)
        assert real_baselines.METHODS+job[2]==pipeline.DEFAULT_ALGORITHMS
    assert pipeline.MODEL.parent==pipeline.V2
    assert pipeline.STAGES[-1]=="probe"
