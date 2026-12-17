"""Frozen v3 feature distribution audit, independent of any search outcomes."""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

from gcnalns.config import load_config
from gcnalns.data.links import get_factory
from gcnalns.gcn import features as ff
from scripts.removal_run import st,ROOT,inputs,content_hash,file_hash,load_json,write_manifest

GROUPS=["medium60","real_medium"]
NAMES={"task":ff.TASK_FEATURE_NAMES,"node":ff.NODE_FEATURE_NAMES,"interaction":ff.INTERACTION_FEATURE_NAMES,
       "auxiliary":("comm_raw",)}
V3=st.MODEL3.parent


def unscaled(inst,fac,features,cfg):
    lat,inv=ff._node_link_stats(inst,fac,features.node_ids,cfg)
    mb=np.zeros(features.num_tasks)
    edges=np.zeros_like(mb)
    for edge,size in inst.workflow.data.items():
        for i in edge:
            row=features.task_pos[i]
            mb[row]+=size
            edges[row]+=1
    value=mb[:,None]*inv[None,:]+edges[:,None]*lat[None,:]
    assert np.array_equal(ff._minmax(value).astype(np.float32),features.inter[:,:,ff.INTERACTION_FEATURE_NAMES.index("comm")])
    return value


def extract(path,cfg,expected=None):
    inst=st.load_instance(path,cfg)
    assert inst.meta["role"]=="train"
    fac=get_factory(inst,cfg)
    x=ff.build_features(inst,cfg,fac)
    if expected is not None:
        assert x.iid==expected.iid and x.task_ids==expected.task_ids and x.node_ids==expected.node_ids
        for k in ["task_feat","node_feat","node_domain","inter","edge_index"]:
            assert np.array_equal(getattr(x,k),getattr(expected,k)),(x.iid,k)
        x=expected
    raw=unscaled(inst,fac,x,cfg)
    return dict(task=x.task_feat,node=x.node_feat,interaction=x.inter.reshape(-1,ff.INTER_DIM),
                auxiliary=raw.reshape(-1,1),domain=x.node_domain)


def join(xs):
    return {k:np.concatenate([x[k] for x in xs]) for k in xs[0]}


def training(cfg):
    teacher=load_json(V3/"teacher.json")
    path=Path("data/real/teacher_v3/dataset.pkl")
    prov=V3/"gcn_model.pt.provenance.json"
    lock=load_json(V3/"freeze.json")
    p=load_json(prov)
    t=p["training"]
    assert file_hash(st.MODEL3)==p["checkpoint_sha256"]==lock["model_sha256"]
    assert file_hash(prov)==lock["provenance_sha256"]
    assert file_hash(path)==teacher["sha256"]==t["dataset_sha256"]
    assert content_hash(cfg.data)==t["config_sha256"]
    data=pickle.loads(path.read_bytes())
    ids=data["split"]["train"]
    assert ids==t["optimized_iids"] and len(set(ids))==len(ids)==646
    assert not data["split"]["test"]
    src={r["iid"]:r for r in t["dataset"]["source_splits"]["train"]}
    features=[]
    for i in ids:
        item=src[i]
        f=st.prior.PROTOCOL3.parent/"train"/(i+".json")
        assert file_hash(f)==item["sha256"]
        features.append(extract(f,cfg,data["samples"][i].feats))
    return join(features),dict(teacher=file_hash(path),ids=content_hash(ids),n=len(ids),model=file_hash(st.MODEL3))


def summary(x,lo,hi):
    assert np.isfinite(x).all() and lo<=hi
    q=np.percentile(x,[1,50,99])
    below=np.count_nonzero(x<lo)
    above=np.count_nonzero(x>hi)
    return dict(n=len(x),p01=q[0],p50=q[1],p99=q[2],mean=np.mean(x,dtype=np.float64),
                zero_pct=100*np.mean(x==0),below=below,above=above,
                below_pct=100*below/len(x),above_pct=100*above/len(x),outside_pct=100*(below+above)/len(x))


def one_panel(dataset,n,reference,seen,group,tag,workflow):
    identifiers=dict(group=group,tag=tag,workflow=workflow,instances=n)
    stats=[]
    for k,labels in NAMES.items():
        for j,label in enumerate(labels):
            lo,hi=reference[k,j]
            stats.append(dict(**identifiers,unit=k,feature=label,train_p01=lo,train_p99=hi,
                              **summary(dataset[k][:,j],lo,hi)))
    dom=dataset["domain"]
    miss=~np.isin(dom,seen)|(dom==0)
    return stats,dict(**identifiers,n=len(dom),unknown=int(miss.sum()),unknown_pct=100*miss.mean(),
        zero_pct=100*np.mean(dom==0),unseen_positive_pct=100*np.mean((dom!=0)&~np.isin(dom,seen)))


def main():
    cfg=load_config(st.CFG)
    orig,meta=training(cfg)
    seen=np.unique(orig["domain"])
    thresholds={(k,j):np.percentile(orig[k][:,j],[1,99]) for k,v in NAMES.items() for j in range(len(v))}
    values,domain=one_panel(orig,646,thresholds,seen,"train","raw","all")
    domains=[domain]
    es=inputs()
    change=[]
    print("verified all training features",flush=True)
    for g in GROUPS:
        panel={}
        for tag in ("raw","c10x"):
            subset=[e for e in es if e["group"]==g and e["tag"]==tag]
            ix={e["parent"]:extract(e["path"],cfg) for e in subset}
            panel[tag]=ix
            for w in ["all",*sorted({e["workflow"] for e in subset})]:
                xs=[ix[e["parent"]] for e in subset if w=="all" or e["workflow"]==w]
                vals,dom=one_panel(join(xs),len(xs),thresholds,seen,g,tag,w)
                values.extend(vals)
                domains.append(dom)
            if g=="medium60" and tag=="c10x":
                loose=[ix[e["parent"]] for e in subset if e["sla"]=="loose"]
                vals,dom=one_panel(join(loose),len(loose),thresholds,seen,g,tag,"all_loose")
                values.extend(vals)
                domains.append(dom)
            print(g,tag,len(ix),flush=True)
        assert panel["raw"].keys()==panel["c10x"].keys()
        for k,labels in NAMES.items():
            for j,label in enumerate(labels):
                blocks=[np.abs(x[k][:,j].astype(float)-panel["c10x"][i][k][:,j]) for i,x in panel["raw"].items()]
                d=np.concatenate(blocks)
                change.append(dict(group=g,unit=k,feature=label,n=len(d),mean=d.mean(),median=np.median(d),
                    p99=np.percentile(d,99),maximum=d.max(),unchanged_pct=100*np.mean(d==0)))
        del ix,panel
    tables=dict(features=values,domains=domains,shifts=change)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(ROOT/(name+".csv"),index=False)
    write_manifest(dict(**meta,script=file_hash(__file__),config=file_hash(st.CFG),
        tables={k:file_hash(ROOT/(k+".csv")) for k in tables}),ROOT/"feature_audit.json")


if __name__=="__main__":
    main()
