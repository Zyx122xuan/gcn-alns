"""Build a training-window-only medium generalization panel from the original DAX."""
from collections import Counter
import numpy as np
import pandas as pd

from gcnalns.data.real_inputs import (DAX, workflow, base_case, apply_scenario, read_pools)
from gcnalns.data.instance_builder import instance_to_dict
from scripts.v5_static import measure
from scripts.v5_supplement import (REAL,OUT,OLD,CFG,SOURCE,configuration,load_json,file_hash,
    content_hash,write_manifest,design,verify)

HOURS={"low":[0,21,90],"medium":[7,33,72],"high":[6,78,107]}
FILES=["Montage_100.xml","CyberShake_100.xml","Epigenomics_100.xml","Inspiral_100.xml","Sipht_100.xml"]
SLAS=["tight","medium","loose"]


def check_design(training,cfg):
    for load,hours in HOURS.items():
        allowed=sorted({x["hour"] for x in training if x["group"]=="medium60" and x["load"]==load})
        assert len(allowed)==6 and hours==[allowed[i] for i in (0,2,5)]
    plan=cfg.get("real_v1.protocol")
    assert plan["files"]["medium"]==FILES and plan["sampling"]=="cluster" and plan["cluster_cap"]==5
    assert cfg.get("scales.resource_nodes.medium")==150 and cfg.get("schedule.order")=="ranku"
    # Protocol reserves base+20000 and base+30000 for the two evaluation
    # machine seed blocks. Block entire ranges without reading either set.
    machine=set(range(3100000,3100045))
    solve={cfg.get("seeds.alns",2026)+4000000+r for r in range(5)}
    assert min(machine)>plan["seed"]+40000 and not machine&solve
    assert not machine & {x["seed"] for x in training}
    assert min(solve)>4000000 and cfg.get("layering.fd_source")=="trace1"
    assert cfg.get("layering.capacity_mode")=="hybrid" and cfg.get("f_std")==1000
    return sorted(solve)


def main():
    training,old=design("factor")
    verify("factor",old)
    assert not (OUT/"STOP.json").exists()
    cfg=configuration("ALNS")
    seeds=check_design(training,cfg)
    lock_path=OLD.parents[1]/"p5/frozen.json"
    lock=load_json(lock_path)
    assert cfg.get("real_v1.frozen_mapping")==dict(cap_ref=lock["references"],bounds=lock["bounds"])
    assert cfg.get("sla.r_floor")==lock["floor"]==2.
    for sla in SLAS:
        for k in ("alpha","beta"):
            assert cfg.get(f"sla.scenarios.{sla}.{k}")==lock["selection"][sla][k]
    pools,manifest=read_pools(cfg,HOURS)
    assert set(pools)=={h for hs in HOURS.values() for h in hs}
    static=pd.read_csv(OLD.parent/"static/dags.csv",float_precision="round_trip").set_index("name")
    (REAL/"instances").mkdir(parents=True,exist_ok=True)
    (REAL/"instances"/".gitignore").write_text("*\n")
    entries,ccr=[],[]
    snapshots=set()
    for file in FILES:
        p=DAX/file
        assert file_hash(p)==static.loc[file,"sha"]
        raw,dax=workflow(p)
        assert not dax["imputed"]
        row=measure(file,"DAX","medium",raw["name"],
                    [x["runtime"]*cfg["f_std"] for x in raw["jobs"].values()],
                    [raw["files"][edge] for edge in raw["edges"]],cfg)
        assert np.isclose(row["ccr"],static.loc[file,"ccr"],rtol=1e-12,atol=1e-15)
        ccr.append(dict(**row,sha=file_hash(p)))
        for load,hours in HOURS.items():
            for rep,h in enumerate(hours):
                seed=3100000+len(snapshots)
                key=dict(role="train",scale="medium",load=load,window=h,file=file,rep=rep,seed=seed)
                base=base_case(cfg,key,pools,manifest,lock["references"],lock["bounds"])
                base.iid=f"dev100_{raw['name']}_{load}_h{h}_real"
                base.meta["purpose"]="supplement_development"
                assert len(set(base.meta["machine_ids"]))==150
                assert set(base.meta["machine_ids"])<=set(pools[h].machine_id)
                assert max(Counter(x.fault_domain for x in base.continuum.nodes.values()).values())<=5
                snapshot=content_hash([h,base.meta["machine_ids"]])
                assert snapshot not in snapshots
                snapshots.add(snapshot)
                for sla in SLAS:
                    inst=apply_scenario(base,sla,lock)
                    x=instance_to_dict(inst)
                    assert len(x["tasks"])==row["n"] and len(x["edges"])==row["edges"]
                    assert x["meta"]["sha256"]==file_hash(p)
                    assert x["meta"]["seed"]==seed and x["meta"]["window"]==h
                    f=REAL/"instances"/(inst.iid+".json")
                    if not f.exists():
                        write_manifest(x,f)
                    assert content_hash(load_json(f))==content_hash(x)
                    entries.append(dict(iid=inst.iid,group="real_medium",workflow=raw["name"],
                        load=load,hour=h,sla=sla,tasks=row["n"],nodes=150,seed=seed,snapshot=snapshot,
                        path=f.as_posix(),sha=file_hash(f)))
    assert len(snapshots)==45 and len(entries)==len({x["iid"] for x in entries})==135
    assert Counter(x["sla"] for x in entries)==dict.fromkeys(SLAS,45)
    assert Counter(x["load"] for x in entries)==dict.fromkeys(HOURS,45)
    stats=pd.DataFrame(ccr)
    stats.to_csv(REAL/"CCR.csv",index=False)
    audit=dict(config=file_hash(CFG),source=SOURCE,lock=file_hash(lock_path),generator=file_hash(__file__),
        pools=manifest["cache_sha256"],hours=HOURS,resource_range=[3100000,3100044],solver_seeds=seeds,
        snapshots=len(snapshots),instances=len(entries),inputs=content_hash(entries),entries=entries)
    target=REAL/"inputs.json"
    if target.exists():
        assert load_json(target)==audit
    else:
        write_manifest(audit,target)
    lines=["# 真实 medium 开发实例与静态 CCR","",
        "按训练合格小时排序，在低、中、高档分别取第 1、3、6 个小时，依次为 0/21/90、7/33/72、6/78/107。每图每小时抽一个 150 节点快照，一级故障域整簇，单域至多 5 台。45 个独立抽样快照各配三档 SLA，135 例。快照间可能共享机器。机器种子 3100000–3100044，求解种子 "+str(seeds)+"，按协议种子区间隔离，不打开测试实例。只从训练机器池中按小时过滤取数。","",
        "冻结方案 4 和分层中位数，倍率 [0.5,1.5]。按无容错 HEFT 计算 T_ref。tight、medium、loose 的 α / β 分别为 1.75 / 0.35、2 / 0.60、3 / 1.50。恢复下限 2 秒。","",
        "静态 CCR = (边数据量合计 / 37.1667 MB/s) / (工作量合计 / 1000)。按图等权，控制边为零，未对数据量缩放。","",
        "|DAX|任务|边|零数据边|总 MB|静态 CCR|","|---|---:|---:|---:|---:|---:|"]
    for z in stats.itertuples():
        lines.append(f"|{z.name}|{z.n}|{z.edges}|{z.zeros}|{z.total_mb:.3f}|{z.ccr:.8g}|")
    lines+=["",f"五图最小值 {stats.ccr.min():.8g}，中位数 {stats.ccr.median():.8g}，均值 {stats.ccr.mean():.8g}，最大值 {stats.ccr.max():.8g}。","",
        "图与原协议的 medium DAX 相同。这里检验的是新资源快照和新求解种子下的开发表现。此后若再评估同源图，须披露图已用于开发，不作未见图盲测解释。[输入哈希清单](inputs.json) · [静态指标](CCR.csv)"]
    (REAL/"BUILD_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines[9:]))


if __name__=="__main__":
    main()
