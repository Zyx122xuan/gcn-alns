"""Compare actual v4 inputs to each model's own optimized training examples."""
import numpy as np
import pandas as pd

from scripts import removal_features as v3, gcn4_model as model
from scripts.gcn4_teacher import ROOT, CONFIG, load_config, file_hash, load_json
from scripts.gcn4_run import MODEL, old

NAMES = dict(v3.NAMES,interaction=(*v3.ff.INTERACTION_FEATURE_NAMES,"log_fee_ratio"),
             graph=("log_ccr",))


def extract(path,cfg,runner,expected=None):
    inst = model.load_instance(path,cfg)
    fac = model.get_factory(inst,cfg)
    f = runner.features(inst,cfg,fac)
    if expected is not None:
        assert f.iid==expected.iid
        for attr in ("task_feat","node_feat","node_domain","edge_index","inter"):
            assert np.array_equal(getattr(f,attr),getattr(expected,attr))
    assert np.all(f.inter[:,:,-1]==f.inter[0,0,-1])
    raw = v3.unscaled(inst,fac,f,cfg)
    return dict(task=f.task_feat,node=f.node_feat,interaction=f.inter[:,:,:-1].reshape(-1,len(NAMES["interaction"])),
                auxiliary=raw.reshape(-1,1),graph=f.inter[0,0,-1].reshape(1,1),domain=f.node_domain)


def audit():
    cfg = load_config(CONFIG)
    fit = load_json(ROOT/"fit.json")
    assert fit["model"]==file_hash(MODEL) and fit["provenance"]==file_hash(str(MODEL)+".provenance.json")
    runner = model.load_runner(MODEL,cfg)
    data,entries,receipt = model.dataset()
    ids = data["split"]["train"]
    prov = load_json(str(MODEL)+".provenance.json")["training"]
    assert prov["optimized_iids"]==ids and prov["dataset_sha256"]==receipt["sha256"]
    assert model.prepare(data,entries,cfg)==runner.stats==fit["stats"]
    training = v3.join([extract(entries[i]["path"],cfg,runner,data["samples"][i].feats) for i in ids])
    del data
    thresholds = {(k,j):np.percentile(training[k][:,j],[1,99]) for k,names in NAMES.items() for j in range(len(names))}
    seen = np.unique(training["domain"])
    records,domains = [],[]
    def panel(group,n,values):
        for k,names in NAMES.items():
            for j,feature in enumerate(names):
                lo,hi = thresholds[k,j]
                records.append(dict(version="v4",group=group,instances=n,unit=k,feature=feature,
                                    train_p01=lo,train_p99=hi,**v3.summary(values[k][:,j],lo,hi)))
        d = values["domain"]
        domains.append(dict(version="v4",group=group,n=len(d),zero_pct=100*np.mean(d==0),
                            unseen_positive_pct=100*np.mean((d!=0)&~np.isin(d,seen))))
    panel("train",len(ids),training)
    del training
    es = old.inputs()
    for group in old.GROUPS:
        sub = [e for e in es if e["tag"]=="c10x" and e["group"]==group]
        panel(group,len(sub),v3.join([extract(e["path"],cfg,runner) for e in sub]))
    tables = {}
    audit3 = load_json(old.ROOT/"feature_audit.json")
    assert audit3["model"]==file_hash(old.st.MODEL3)
    for name,rows in [("features",records),("domains",domains)]:
        path = old.ROOT/(name+".csv")
        assert file_hash(path)==audit3["tables"][name]
        df = pd.read_csv(path,float_precision="round_trip")
        legacy = df[(df.workflow=="all")&((df.tag=="c10x")|(df.group=="train"))].copy()
        legacy["version"] = "v3"
        new = pd.DataFrame(rows)
        both = pd.concat([legacy[new.columns],new],ignore_index=True)
        both["tag"] = np.where(both.group=="train",np.where(both.version=="v3","raw","all"),"c10x")
        both.to_csv(ROOT/(name+".csv"),index=False)
        tables[name] = both
    return tables["features"]


if __name__=="__main__":
    audit()
