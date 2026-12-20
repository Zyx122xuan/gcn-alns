"""Development-only protocol. No algorithmic budget or population overrides."""
from full_profile import G,CONF,load_config,read,mp,check,time,write_csv
from sample import cases
from probe import (RC,RA,EXACT,rc_rows,reactive_rows,moma,THREADS,CAL,physical_cores,
                   content_hash,write_json,Clock,fresh,file_hash)
from unittest.mock import patch
import json,random,os,socket,platform
from pathlib import Path


def jobs():
    source=cases()
    tasks=[]
    panel=[]
    for i,e in sorted(source.items()):
        obj=json.loads(e["path"].read_bytes())
        meta=obj["meta"]
        check(meta["role"]=="train" and e["sha"]==file_hash(e["path"]),i)
        cluster=i if e["group"]=="medium60" else content_hash(
            [obj[k] for k in ("tasks","edges","data","nodes")]+[meta["window"],meta["machine_ids"]])
        row=dict(iid=i,sha=e["sha"],n=e["n"],group=e["group"],workflow=e["workflow"],
                 sla=e["sla"],cluster=cluster,path=e["path"].relative_to(Path.cwd()).as_posix()
                 if e["path"].is_absolute() else e["path"].as_posix())
        panel.append(row)
        for method in (RC,EXACT,RA):
            for rep in range(3):
                tasks.append(dict(row,method=method,rep=rep,offset=300+rep))
    random.Random(2026).shuffle(tasks)
    return panel,tasks


def empty(e):
    # Force a cutoff before any individual is scored, outside the panel.
    class Zero(Clock):
        def __init__(self,n):
            super().__init__(n)
            self.limits=[0.]*3
    with patch("probe.Clock",Zero):
        rows,history=moma(fresh(dict(e,path=Path(e["path"]))),load_config(CONF),300)
    check(not history["evaluations"] and all(not x["feasible"] and x["solution"] is None and
          x["initial_evals"]==0 and x["cost"] is None for x in rows),"empty prefix")
    return rows


def job(e):
    from gcnalns.data.links import pair_factors
    check(all(os.environ[k]=="1" for k in THREADS),"thread settings")
    pair_factors.cache_clear()
    inst=fresh(dict(e,path=Path(e["path"])))
    cfg=load_config(CONF)
    method=e["method"]
    start=time.process_time()
    rows,history={RC:rc_rows,EXACT:moma,RA:reactive_rows}[method](inst,cfg,e["offset"])
    return dict(e,rows=rows,history=history,job_cpu=time.process_time()-start)


def main():
    check((G/"regression.json").is_file() and not list(G.glob("STOP*")),"regression gate")
    cal=json.loads(CAL.read_bytes())
    check(cal["workers"]==26 and cal["machine"]==content_hash([socket.gethostname(),physical_cores()]),"host")
    panel,tasks=jobs()
    write_csv(G/"panel.csv",panel)
    write_csv(G/"dispatch.csv",tasks)
    write_csv(G/"empty.csv",empty(next(x for x in panel if x["group"]=="small")))
    records=[]
    t=time.monotonic()
    with (G/"panel.jsonl").open("x",encoding="utf8",newline="\n") as f,mp.Pool(26) as pool:
        for n,r in enumerate(pool.imap_unordered(job,tasks),1):
            f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
            f.flush()
            records.extend(dict({k:r[k] for k in ("iid","method","group","rep","offset","n")},
                                **x) for x in r["rows"])
            if n%100==0 or n in (1,2160):
                print(n,round(time.monotonic()-t),flush=True)
    check(len(records)==6480,"coverage")
    write_csv(G/"runs.csv",records)
    write_json(G/"panel_execution.json",dict(jobs=len(tasks),workers=26,threads=1,seed=2026,
        config=file_hash(CONF),wall=time.monotonic()-t,python=platform.python_version()))


if __name__=="__main__":
    main()
