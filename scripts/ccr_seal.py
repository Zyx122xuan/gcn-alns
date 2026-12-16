"""Input-only derivation in the sealed partition. Never produce test statistics."""
import sys
from pathlib import Path
from gcnalns.config import load_config
from scripts.ccr_build import (OUT,PLAN,load_json,file_hash,content_hash,code_version,
    build,keys,condition,save_once)

PARENT=Path("data/protocols/real_v1_test2")
DEST=PARENT.with_name("real_v1_test2_ccr")
RECEIPT=OUT/"seal_receipt.json"
ROOT=OUT.parents[1]
CFG=ROOT/"p6/v3/fixed.yaml"
TAGS=("raw","c10","c50","c1")


def check_partition(rows,dev):
    for k in ("resources","snapshot","hour","seed","iid","sha"):
        assert {x[k] for x in rows}.isdisjoint(x[k] for x in dev)
    for k in ("family","topology"):
        allowed={x[k] for x in dev if x["group"]=="real_medium"}
        actual={x[k] for x in rows}
        assert len(allowed)==5 and actual.intersection(x[k] for x in dev)==allowed
        assert actual.isdisjoint(x[k] for x in dev if x["group"]!="real_medium")


def file_at(folder,name):
    path=(folder/name).resolve()
    assert path.is_relative_to((folder/"instances").resolve()) and path.suffix==".json"
    return path


def seal():
    assert __debug__
    current=load_json(OUT/"inputs.json")
    assert file_hash(PLAN)==current["plan"] and code_version()["sha256"]==current["source"]
    assert current["config"]==file_hash(CFG) and current["generator"]==file_hash("scripts/ccr_build.py")
    assert content_hash(current["entries"])==current["inputs"]
    dev=[x for x in current["entries"] if x["tag"]=="raw"]
    assert len(dev)==330
    spec=dict(parent=file_hash(PARENT/"sealed.json"),config=file_hash(CFG),source=current["source"],
        dev=current["inputs"],plan=current["plan"],tags=TAGS,usage="sealed single final evaluation",evaluations=0,
        code={n:file_hash("scripts/ccr_"+n+".py") for n in ("build","seal","stats","run","report")})
    audit=load_json(ROOT/"redesign/test2_audit.json")
    assert spec["parent"]==audit["manifest_sha256"]
    parent=load_json(PARENT/"sealed.json")
    assert parent.pop("sha256")==content_hash(parent)
    assert parent["audit"]["evaluations"]==0 and parent["audit"]["frozen_sla"]==content_hash(load_json(ROOT/"p5/frozen.json"))
    cfg=load_config(CFG)
    rows=[]
    for rec in parent["files"]:
        p=file_at(PARENT,rec["path"])
        assert file_hash(p)==rec["sha256"]
        x=load_json(p)
        k=keys(x)
        assert x["iid"]==rec["iid"] and x["meta"]["role"]=="test2"
        assert k["family"]==rec["workflow_sha256"] and k["resources"]==rec["resource_sha256"]
        rows.append(dict(iid=x["iid"],sha=rec["sha256"],hour=x["meta"]["window"],
                         seed=x["meta"]["seed"],path=rec["path"],**k))
    check_partition(rows,dev)
    assert len(rows)==len({r["iid"] for r in rows})==parent["audit"]["instances"]
    dest=DEST/"sealed.json"
    if not dest.exists():
        assert not RECEIPT.exists()
        DEST.mkdir(exist_ok=True)
        (DEST/".gitignore").write_text("*\n")
        records=[]
        for row in rows:
            x=load_json(file_at(PARENT,row["path"]))
            for tag in TAGS:
                base=dict(parent=row,role="test2",**condition(x,tag))
                if base["status"] in ("zero","above"):
                    records.append(base)
                    continue
                if base["status"] in ("equal","raw"):
                    records.append(dict(base,reference=True,ccr=base["original_ccr"],sha=row["sha"],
                        t_ref=x["meta"]["t_ref"],deadline=x["deadline"],rmax_budget=x["recovery_window"]))
                    continue
                y,info=build(x,tag,cfg)
                k=keys(y)
                for name in ("topology","resources","snapshot"):
                    assert k[name]==row[name]
                assert y["meta"]["seed"]==row["seed"] and y["meta"]["window"]==row["hour"]
                name="instances/"+tag+"/"+y["iid"]+".json"
                sha=save_once(y,file_at(DEST,name))
                records.append(dict(parent=row,role="test2",**info,**k,path=name,sha=sha))
        assert len(records)==len(rows)*len(TAGS)
        records.sort(key=lambda r:(r["parent"]["iid"],r["tag"]))
        data=dict(spec=spec,records=records)
        data["sha256"]=content_hash(data)
        save_once(data,dest)
    data=load_json(dest)
    assert data.pop("sha256")==content_hash(data) and content_hash(data["spec"])==content_hash(spec)
    assert file_hash(PARENT/"sealed.json")==spec["parent"]
    assert {(r["parent"]["iid"],r["tag"]) for r in data["records"]}=={(r["iid"],t) for r in rows for t in TAGS}
    for r in rows:
        assert file_hash(file_at(PARENT,r["path"]))==r["sha"]
    for rec in data["records"]:
        if rec["status"]=="scaled":
            assert file_hash(file_at(DEST,rec["path"]))==rec["sha"]
    receipt=dict(verified=True,sha256=file_hash(dest))
    save_once(receipt,RECEIPT)
    print(receipt)


if __name__=="__main__":
    try:
        seal()
    except Exception as error:
        import traceback
        print("Seal verification failed",type(error).__name__,traceback.extract_tb(error.__traceback__)[-1].lineno)
        sys.exit(1)
