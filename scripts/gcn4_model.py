"""Scale-aware v4. Same v3 encoders, sampler and loss. Use isolated single-threaded workers."""
import math
import pickle
import time
from unittest.mock import patch
import numpy as np
import torch

from gcnalns.core.schedule_eval import exec_time
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.gcn import features as ff, infer, model as net, train
from scripts.gcn4_teacher import (ROOT, TMP, CONFIG, load_config, parents, plan_hash, file_hash,
                                 load_json, content_hash, write_manifest, code_version)
from scripts.ccr_build import BANDWIDTH

MODEL = ROOT/"gcn_model.pt"


def levels(inst,cfg,f):
    wf = inst.workflow
    mb = np.zeros(f.num_tasks,dtype=np.float64)
    for (i,j),size in wf.data.items():
        mb[f.task_pos[i]] += size
        mb[f.task_pos[j]] += size
    compute = np.array([[inst.continuum.nodes[k].cost_coef*exec_time(inst,i,k)
                         for k in f.node_ids] for i in f.task_ids])
    assert (compute>0).all()
    ratio = np.log1p(mb[:,None]*cfg["cost"]["comm_cost_coef"]/compute)
    work = math.fsum(t.workload for t in wf.tasks.values())/1000
    graph = math.log10(math.fsum(wf.data.values())/BANDWIDTH/work)
    return ratio,graph


def statistics(values):
    ratio,graph = zip(*values)
    def stats(x):
        assert np.isfinite(x).all() and np.var(x)>0
        return dict(n=len(x),mean=float(np.mean(x)),variance=float(np.var(x)))
    return dict(log_fee_ratio=stats(np.concatenate([a.ravel() for a in ratio])),log_ccr=stats(graph))


def extend(f,raw,stats):
    assert f.inter.shape[-1]==ff.INTER_DIM
    def standardize(x,key):
        params = stats[key]
        return (x-params["mean"])/math.sqrt(params["variance"])
    ratio = standardize(raw[0],"log_fee_ratio")
    graph = np.full_like(ratio,standardize(raw[1],"log_ccr"))
    extra = np.stack((ratio,graph),axis=-1).astype(np.float32)
    assert np.isfinite(extra).all()
    f.inter = np.concatenate([f.inter,extra],axis=2)
    return f


def scorer(cfg,num_domains):
    # Only change the input width at construction. Keep v3 source and checkpoints intact.
    with patch.object(net,"INTER_DIM",ff.INTER_DIM+2):
        return net.GCNScorer(cfg,num_domains)


class Runner(infer.GCNScorerRunner):
    def __init__(self,model,cfg,stats):
        super().__init__(model,cfg,has_mode_head=False)
        self.stats = stats

    def features(self,inst,cfg,fac):
        f = ff.build_features(inst,cfg,fac)
        return extend(f,levels(inst,cfg,f),self.stats)

    def _tables(self,instance,factory):
        with patch.object(infer,"build_features",self.features):
            return super()._tables(instance,factory)

    def score_table(self,instance,factory):
        with patch.object(infer,"build_features",self.features):
            return super().score_table(instance,factory)


def load_runner(path,cfg):
    ckpt = torch.load(path,map_location="cpu",weights_only=False)
    assert not ckpt["has_mode_head"] and ckpt["meta"]["version"]==4
    model = scorer(cfg,ckpt["num_domains"])
    model.load_state_dict(ckpt["state_dict"],strict=True)
    return Runner(model,cfg,ckpt["meta"]["stats"])


def dataset():
    receipt = load_json(ROOT/"teacher.json")
    assert receipt["meta"]["config"]==file_hash(CONFIG) and receipt["meta"]["plan"]==plan_hash()
    assert receipt["meta"]["parents"]==content_hash(parents())
    entries = load_json(ROOT/"inputs.json")
    assert receipt["inputs"]==content_hash(entries)
    path = TMP/"dataset.pkl"
    assert receipt["sha256"]==file_hash(path)
    data = pickle.loads(path.read_bytes())
    split = data["split"]
    assert not split["test"] and set(split["train"]).isdisjoint(split["val"])
    assert set(data["samples"])==set(split["train"]+split["val"])
    for role in ("train","val"):
        assert split[role]==[r["iid"] for r in entries if r["valid"] and r["role"]==role]
    return data,{r["iid"]:r for r in entries},receipt


def prepare(data,entries,cfg):
    raw = {}
    for iid,sample in data["samples"].items():
        r = entries[iid]
        assert file_hash(r["path"])==r["sha"]
        inst = load_instance(r["path"],cfg)
        f = sample.feats
        assert f.iid==iid==inst.iid
        raw[iid] = levels(inst,cfg,f)
        assert raw[iid][1]==math.log10(r["ccr"])
    stats = statistics([raw[i] for i in data["split"]["train"]])
    for iid,sample in data["samples"].items():
        extend(sample.feats,raw[iid],stats)
    return stats


def fit():
    assert __debug__ and not MODEL.exists() and not (ROOT/"fit.json").exists()
    cfg = load_config(CONFIG)
    g = cfg["gcn"]
    assert g["mode_loss_weight"]==0 and g["max_epochs"]==100 and cfg["insert_cost"]["w6"]==.25
    data,entries,receipt = dataset()
    stats = prepare(data,entries,cfg)
    split = data["split"]
    seed = cfg.get("seeds.gcn_training")
    assert seed==2026 and torch.cuda.is_available()
    dev = torch.device("cuda:0")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tens = [train._to_tensors(data["samples"][i],dev) for i in split["train"]]
    model = scorer(cfg,data["num_domains"]).to(dev)
    opt = torch.optim.Adam(model.parameters(),lr=float(g["learning_rate"]),weight_decay=float(g["weight_decay"]))
    provenance = dict(dataset_sha256=receipt["sha256"],optimized_iids=split["train"],sample_splits=split,
                      config=file_hash(CONFIG),plan=plan_hash(),script=file_hash(__file__),source=code_version()["sha256"],
                      stats=stats,seed=seed,epochs=100,selection="none")
    # Do not silently start a second fit, including after a partial execution.
    with (TMP/"fit.started").open("x") as f:
        f.write(content_hash(provenance))
    start = time.time()
    model.train()
    steps = []
    print("fit",len(tens),stats,flush=True)
    for epoch in range(1,101):
        count = 0
        for sample in tens:
            pairs = train._sample_pairs(sample,int(g["neg_per_pos"]),int(g["batch_size"]),rng)
            if pairs is None:
                continue
            opt.zero_grad()
            loss = train._instance_loss(model,sample,*pairs,float(g["rank_loss_weight"]),0.,dev)
            assert torch.isfinite(loss).item()
            loss.backward()
            opt.step()
            count += 1
        assert count>0
        steps.append(count)
        print(epoch,count,round(time.time()-start,2),flush=True)
    meta = dict(num_domains=data["num_domains"],has_mode_head=False,version=4,stats=stats,provenance=provenance)
    train.save_model(model,meta,cfg,MODEL)
    seconds = time.time()-start
    valid = {i:train._to_tensors(data["samples"][i],dev) for i in split["val"]}
    metrics = train.evaluate_ranking(model,valid,split["val"])
    runner = load_runner(MODEL,cfg)
    iid = split["val"][0]
    inst = load_instance(entries[iid]["path"],cfg)
    fac = get_factory(inst,cfg)
    assert np.array_equal(runner.features(inst,cfg,fac).inter,data["samples"][iid].feats.inter)
    hook,mode = runner.make_hooks(inst,fac)
    assert mode is None and 0<=hook(next(iter(inst.workflow.tasks)),next(iter(inst.continuum.nodes)))<=1
    result = dict(model=file_hash(MODEL),stats=stats,epochs=len(steps),updates=sum(steps),seconds=seconds,
                  train=len(tens),validation=len(valid),heldout=metrics,
                  provenance=file_hash(str(MODEL)+".provenance.json"))
    write_manifest(result,ROOT/"fit.json")
    print(result,flush=True)


if __name__=="__main__":
    fit()
