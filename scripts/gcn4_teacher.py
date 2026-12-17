"""One v3 teacher panel per authorized variant. Run as python -m scripts.gcn4_teacher."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import zipfile

from gcnalns.config import load_config
from gcnalns.gcn.dataset import build_instance_sample, _num_domains
from gcnalns.utils.provenance import code_version, content_hash, file_hash, write_manifest
from scripts.ccr_build import ccr, load_json, save_once, instance_from_dict, get_factory, compute_structural, generate_sla

ROOT = Path("results/real_v1/v5/gcn4")
TMP = ROOT/"work"
V3 = Path("results/real_v1/p6/v3")
CONFIG = V3/"fixed.yaml"
PROTO = Path("data/protocols/real_v1_gcn3/protocol.json")
SOURCE = "4d0e485114281fbf2e62e78d11664ec6f06bfff590052ec174f7e861e5453fc5"
TAGS = {"raw":None, "c10":.1, "c1":1., "c10x":10.}
WORKERS = 26


def frozen_source():
    # Historical checkout had mixed line endings. Reconstruct exactly, per file.
    target = Path(".test_tmp/teacher4")
    prov = V3/"gcn_model.pt.provenance.json"
    assert file_hash(prov) == load_json(V3/"freeze.json")["provenance_sha256"]
    files = load_json(prov)["training"]["code"]["files"]
    assert content_hash(files) == SOURCE
    data = subprocess.check_output(["git","archive","--format=zip","d2835a24","src"])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name, digest in files.items():
            raw = z.read(name).replace(b"\r\n",b"\n")
            if hashlib.sha256(raw).hexdigest() != digest:
                raw = raw.replace(b"\n",b"\r\n")
            assert hashlib.sha256(raw).hexdigest() == digest
            path = target/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
    return str(target/"src")


def plan_hash():
    path = ROOT/"PLAN_ZH.md"
    plan = subprocess.check_output(["git","show","e8c6121d:"+path.as_posix()])
    assert plan == path.read_bytes().replace(b"\r\n",b"\n")
    return hashlib.sha256(plan).hexdigest()


def parents():
    protocol = load_json(PROTO)
    assert protocol.pop("sha256") == content_hash(protocol) == load_json(V3/"freeze.json")["protocol_sha256"]
    dev_path = ROOT.parent/"ccr/inputs.json"
    assert file_hash(dev_path) == "2406a64ef299a5150b99f7301122a73ef2d504f85b53c3ac4c45c57335b31436"
    dev = load_json(dev_path)["entries"]
    excluded = {e["iid"] for e in dev if e["group"]=="small" and e["tag"]=="raw"}
    assert len(excluded)==135
    ids = {e["iid"] for e in dev}
    hashes = {e["sha"] for e in dev}
    resources = {e["resources"] for e in dev}
    rows = protocol["splits"]["train"]
    assert len(rows)==810 and excluded <= {x["iid"] for x in rows}
    result = []
    for r in rows:
        if r["iid"] in excluded:
            continue
        assert r["iid"] not in ids and r["sha256"] not in hashes and r["resource_sha256"] not in resources
        path = PROTO.parent/r["path"]
        assert path.parent == PROTO.parent/"train" and file_hash(path)==r["sha256"]
        x = load_json(path)
        h = x["meta"]["window"]
        assert x["meta"]["role"]=="train" and x["iid"]==r["iid"] and h not in (90,72,107)
        role = "val" if h in (66,63,102) else "train"
        result.append(dict(parent=x["iid"],role=role,hour=h,path=path.as_posix(),sha=r["sha256"],
                           resource=r["resource_sha256"]))
    assert Counter(x["role"] for x in result)=={"train":540,"val":135}
    for key in ("parent","resource","hour"):
        a,b = [{x[key] for x in result if x["role"]==role} for role in ("train","val")]
        assert a.isdisjoint(b)
    return result


def variant(x,tag,cfg):
    if tag=="raw":
        return x
    target = TAGS[tag]
    ratio = target/ccr(x)
    y = dict(x,iid=x["iid"]+"__"+tag,data={k:v*ratio for k,v in x["data"].items()},
             meta=dict(x["meta"],ccr_transform=dict(original_ccr=ccr(x),target=target,multiplier=ratio,tag=tag)))
    inst = instance_from_dict(y)
    compute_structural(inst.workflow,inst.continuum,cfg,get_factory(inst,cfg))
    ref,d,r = generate_sla(inst,cfg,x["meta"]["sla_scenario"])
    y.update(deadline=d,recovery_window=r)
    y["meta"]["t_ref"] = ref
    assert math.isclose(ccr(y),target,rel_tol=1e-12)
    assert all((v==0)==(y["data"][k]==0) for k,v in x["data"].items())
    return y


def generate(parent,tag,key):
    cfg = load_config(CONFIG)
    assert file_hash(parent["path"]) == parent["sha"]
    y = variant(load_json(parent["path"]),tag,cfg)
    iid = y["iid"]
    path = TMP/"inputs"/(iid+".json") if tag!="raw" else Path(parent["path"])
    sha = save_once(y,path) if tag!="raw" else parent["sha"]
    cache = TMP/"labels"/(iid+".pkl")
    if not cache.exists():
        sample = build_instance_sample(path,cfg,1000)
        tmp = cache.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps((key,sha,sample)))
        tmp.replace(cache)
    stamp,digest,sample = pickle.loads(cache.read_bytes())
    assert (stamp,digest)==(key,sha) and (sample is None or sample.feats.iid==iid)
    return dict(parent=parent["parent"],role=parent["role"],tag=tag,iid=iid,path=path.as_posix(),
                sha=sha,ccr=ccr(y),valid=sample is not None,positive=len(sample.pos) if sample else 0,
                label_sha=file_hash(cache))


def main():
    start = time.time()
    assert __debug__ and code_version()["sha256"]==SOURCE
    assert file_hash(CONFIG)==load_json(V3/"freeze.json")["selected_config_sha256"]
    rows = parents()
    meta = dict(plan=plan_hash(),source=SOURCE,config=file_hash(CONFIG),script=file_hash(__file__),
                parents=content_hash(rows),alns_iter=1000)
    key = content_hash(meta)
    TMP.mkdir(exist_ok=True)
    (TMP/".gitignore").write_text("*\n")
    (TMP/"labels").mkdir(exist_ok=True)
    target = TMP/"dataset.pkl"
    if (ROOT/"teacher.json").exists():
        prev = load_json(ROOT/"teacher.json")
        assert prev["meta"]==meta and prev["sha256"]==file_hash(target)
        return
    write_manifest(rows,ROOT/"parents.json")
    print("authorized",len(rows),"parents",len(rows)*4,"variants",key,flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(generate,x,t,key) for x in rows for t in TAGS]
        for n,future in enumerate(as_completed(jobs),1):
            future.result()
            if n==1 or n%25==0:
                print(n,len(jobs),round(time.time()-start,2),flush=True)
    entries = [f.result() for f in jobs]
    assert len({x["iid"] for x in entries})==2700
    split = {role:[] for role in ("train","val","test")}
    samples = {}
    for x in entries:
        if x["valid"]:
            iid = x["iid"]
            path = TMP/"labels"/(iid+".pkl")
            assert file_hash(path)==x["label_sha"]
            samples[iid] = pickle.loads(path.read_bytes())[2]
            split[x["role"]].append(iid)
    data = dict(samples=samples,split=split,num_domains=_num_domains(load_config(CONFIG)))
    target.write_bytes(pickle.dumps(data))
    write_manifest(entries,ROOT/"inputs.json")
    counts = []
    for role in ("train","val"):
        for tag in TAGS:
            sub = [x for x in entries if x["role"]==role and x["tag"]==tag]
            counts.append(dict(role=role,tag=tag,inputs=len(sub),valid=sum(x["valid"] for x in sub),
                               positives=sum(x["positive"] for x in sub)))
    receipt = dict(meta=meta,counts=counts,sha256=file_hash(target),inputs=content_hash(entries),
                   seconds=time.time()-start,workers=WORKERS,started=start)
    write_manifest(receipt,ROOT/"teacher.json")
    print(receipt,flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["frozen"]:
        main()
    else:
        env = dict(os.environ,PYTHONPATH=frozen_source(),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        subprocess.run([sys.executable,"-u","-m","scripts.gcn4_teacher","frozen"],env=env,check=True)
