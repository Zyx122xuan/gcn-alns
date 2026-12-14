from collections import Counter
from pathlib import Path
import sys

import pandas as pd
import pytest

from gcnalns.config import load_config, load_real_config
from gcnalns.data.instance_builder import generate_instances, instance_from_dict
from gcnalns.data.layering import build_nodes
from gcnalns.data.protocol import load_protocol
from gcnalns.data.real_inputs import CACHE, sample_pool
from gcnalns.gcn.features import domain_index_map, num_domains
from gcnalns.utils.io import load_json


@pytest.fixture
def tooling(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


def test_cluster_draw_and_shortage():
    frame = pd.DataFrame(dict(machine_id=range(40),failure_domain_1=[str(i//10) for i in range(40)]))
    rows = sample_pool(frame,17,11,"cluster",5)
    assert rows == sample_pool(frame,17,11,"cluster",5)
    assert len(set(r["machine_id"] for r in rows)) == 17
    assert sorted(Counter(r["failure_domain_1"] for r in rows).values()) == [2,5,5,5]
    assert len(sample_pool(frame,25,11,"random")) == 25
    with pytest.raises(ValueError, match="Insufficient"):
        sample_pool(frame,21,11,"cluster",5)


def test_per_layer_denominators_and_limits():
    cfg = load_real_config()
    rows = [dict(machine_id=str(i),cpu_cap=96,mem_cap=100,cpu_util=i/10,mem_util=i/10,
                 cpu_var=i/100,mem_var=i/100,failure_domain_1=i) for i in range(10)]
    refs = dict(cloud=.4,edge=.55,device=.35)
    nodes = build_nodes(rows,cfg,cap_ref=refs,bounds=[.5,1.5])
    for k,node in nodes.items():
        f = dict(cloud=3000,edge=1750,device=500)[node.layer]
        assert node.compute == pytest.approx(f*max(.5,min(1.5,(1-k/10)/refs[node.layer])))
    with pytest.raises(ValueError,match="cap_ref"):
        build_nodes(rows,cfg,cap_ref={"cloud":.4})


def test_real_protocol_integrity_and_vocabulary(tooling):
    from tools.prepare_real import ROOT,P5,validate_boundaries
    cfg = load_config(P5/"real_config.yaml")
    assert cfg.get("schedule.order") == "ranku" and load_config().get("schedule.order") == "topo"
    protocol = load_protocol(ROOT/"protocol.json")
    splits = protocol["splits"]
    check = validate_boundaries(splits)
    assert check == protocol["manifest"]["metadata"]["boundaries"]
    assert [(check[r]["count"],len(check[r]["windows"])) for r in ("train","val","test")] == [
        (162,18),(54,9),(150,9)]
    vocab = set()
    for role,records in splits.items():
        for rec in records:
            item = load_json(rec["path"])
            m = item["meta"]
            assert item["iid"].endswith("_real")
            assert item["deadline"] == pytest.approx(m["alpha"]*m["t_ref"])
            assert item["recovery_window"] == pytest.approx(max(2,m["beta"]*m["t_ref"]))
            domains = Counter(n["fault_domain"] for n in item["nodes"].values())
            assert max(domains.values()) <= 5
            if role == "train":
                vocab.update(domains)
    assert set(domain_index_map(cfg)) == vocab
    assert set(domain_index_map(cfg).values()) == set(range(1,num_domains(cfg)))
    assert domain_index_map(cfg).get("fd1-new",0) == 0
    assert num_domains(load_config()) == 40


def test_necessary_bound_and_preregistered_selection(tooling):
    from tools.calibrate_real import lower_bound,choose
    from tools.prepare_real import ROOT,P5
    cfg = load_real_config()
    doc = next((ROOT/"val/small").glob("*Montage*"))
    inst = instance_from_dict(load_json(doc))
    lower,switch,passive = lower_bound(inst,cfg)
    assert switch == 2 and 1.5 < lower == passive < 2
    lock = load_json(P5/"frozen.json")
    rates = pd.read_csv(P5/"grid.csv").groupby("candidate").ALNS.mean().tolist()
    score = choose(rates,cfg.get("real_v1.protocol.calibration.targets"))
    assert score[0] == 0
    assert score[-1] == tuple(v["index"] for v in lock["selection"].values())


def test_time_overlap_rejected(tmp_path,tooling):
    from tools.prepare_real import validate_boundaries
    from gcnalns.utils.io import save_json
    splits = {}
    for i,role in enumerate(["train","test"]):
        p = tmp_path/(role+".json")
        save_json(dict(meta=dict(role=role,schedule_order="ranku",window=1,seed=i)),p)
        splits[role] = [dict(path=p,workflow_sha256=str(i),resource_sha256=str(i))]
    with pytest.raises(ValueError,match="windows"):
        validate_boundaries(splits)


@pytest.mark.skipif(not CACHE.exists(),reason="Requires local P3 cache")
def test_real_generator_controls(tmp_path):
    cfg = load_config("results/real_v1/p5/real_config.yaml")
    def sample(label,**options):
        path, = generate_instances(cfg,tmp_path/label,n=1,seed=42,wf_source="dax",
                                   res_source="alibaba",**options)
        return load_json(path)
    main = sample("main")
    assert main["meta"]["sampling"] == "cluster"
    other = sample("fd2",fd_source="trace2")
    assert all(n["fault_domain"].startswith("fd2-") for n in other["nodes"].values())
    ctrl = sample("linear",capacity_mode="absolute")
    assert main["meta"]["machine_ids"] == ctrl["meta"]["machine_ids"] == other["meta"]["machine_ids"]
    assert main["nodes"]["0"]["compute"] != ctrl["nodes"]["0"]["compute"]
    assert main["meta"]["machine_ids"] != sample("uniform",sampling="random")["meta"]["machine_ids"]
