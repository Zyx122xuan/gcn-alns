"""Separate A3 development measurements, outside every search budget."""
from diag import *
import cProfile, pstats
from gcnalns.core.model import Solution


def solution(item):
    _,placement,mode,order=item
    return Solution(dict(placement),dict(mode),dict(order))


def raw(e):
    with gzip.open(D/"raw"/(e["iid"]+".json.gz"),"rt",encoding="utf8") as f:
        return json.load(f)


def signature(r):
    return content_hash([r.per_fault,r.per_fault_cmax,r.feasible,r.r_max,r.avg_recovery])


def small(e):
    inst=load(e)
    o=Observer()
    cfg=o.cfg
    fac=get_factory(inst,cfg)
    sol=alns.ALNS(cfg,seed=OFFSET)._initial_solution(inst,fac,None,None)
    base=compute_schedule(inst,sol,fac,cfg)
    # Match the cache state entering the observation with an independent warm start.
    ref_fac=get_factory(inst,cfg)
    ref_sol=alns.ALNS(cfg,seed=OFFSET)._initial_solution(inst,ref_fac,None,None)
    ref_base=compute_schedule(inst,ref_sol,ref_fac,cfg)
    check(dep(sol)==dep(ref_sol),"warm start")
    ref=rec.verify(inst,ref_sol,ref_fac,cfg,ref_base)
    with ExitStack() as stack:
        o.start(stack)
        r=o.verify(inst,sol,fac,cfg,base)
    check(signature(r)==signature(ref),"small verify",e["iid"])
    costs=parts(inst,sol,base,fac,cfg,r)
    check(costs==parts(inst,ref_sol,ref_base,ref_fac,cfg,ref),"small costs")
    est=rec.estimate_rmax(inst,sol,base,fac,cfg)
    row=dict(seq=0,rnd=1,step=0,hit=False,solution=dep(sol),deployment=content_hash(alns.deployment_key(sol)),
             feasible=bool(r.feasible),r_max=r.r_max,r_eff=r.r_eff,c_base=base.cmax,faults=r.n_faults,
             estimate=est,estimated_pass=bool(base.cmax<=inst.deadline+1e-9 and est<=r.r_eff+1e-9
             and alns.check_protection_policy(inst,sol,{},cfg.get("alns.m_max",2))),**o.time,**costs)
    with gzip.open(D/"raw"/(e["iid"]+".json.gz"),"xt",encoding="utf8") as f:
        json.dump(dict(deploy=o.deploy,samples=o.raw),f,separators=(",",":"),allow_nan=False)
    write_json(D/"measured"/(e["iid"]+".json"),dict(iid=e["iid"],calls=[row],reference=signature(ref)))


def profile_one(e):
    iid=e["iid"]
    inst=load(e)
    cfg=load_config(FROZEN_CONFIG_PATH)
    data=raw(e)
    d=data["deploy"][0]
    seq=d[0]
    sol=solution(d)
    call=json.loads((D/"measured"/(iid+".json")).read_bytes())["calls"][seq]
    check(dep(sol)==call["solution"],"profile input")
    fac=get_factory(inst,cfg)
    base=compute_schedule(inst,sol,fac,cfg)
    pr=cProfile.Profile()
    r=pr.runcall(rec.verify,inst,sol,fac,cfg,base)
    actual=parts(inst,sol,base,fac,cfg,r)
    check(all(call[k].hex()==v.hex() for k,v in actual.items()) and call["feasible"]==r.feasible
          and call["r_max"].hex()==r.r_max.hex(),"profile output",iid)
    results=[(x[6],x[7]) for x in data["samples"] if x[0]==seq]
    check(len(results)==r.n_faults and all(x.hex()==y.hex() and a.hex()==b.hex()
          for (x,a),(y,b) in zip(results,zip(r.per_fault_cmax.values(),r.per_fault.values()))),
          "profile scenarios",iid)
    rows=[]
    for (file,line,func),(primitive,n,self_time,cumulative,_) in pstats.Stats(pr).stats.items():
        rows.append(dict(iid=iid,seq=seq,file=Path(file).name,line=line,function=func,
                         calls=n,primitive=primitive,self_s=self_time,cum_s=cumulative))
    return rows


if __name__=="__main__":
    check(not (D/"STOP.json").exists(),"stopped")
    cases=read(D/"panel.csv")
    if sys.argv[1]=="small":
        for e in cases:
            if e["scale"]=="small":
                small(e)
                print(e["iid"],flush=True)
    elif sys.argv[1]=="profile":
        targets=[e for e in cases if e["scale"]=="large" and e["source"]=="synthetic"]
        rows=[]
        with mp.Pool(len(targets)) as workers:
            for group in workers.imap_unordered(profile_one,targets):
                rows.extend(group)
                print(group[0]["iid"],flush=True)
        write_csv(D/"profiles.csv",sorted(rows,key=lambda x:(x["iid"],-x["cum_s"])))
        totals=defaultdict(lambda:defaultdict(float))
        for x in rows:
            r=totals[x["file"],x["line"],x["function"]]
            for k in ("calls","self_s","cum_s"):
                r[k]+=x[k]
        top=sorted([dict(file=k[0],line=k[1],function=k[2],**v) for k,v in totals.items()],
                   key=lambda x:-x["cum_s"])[:10]
        write_csv(D/"top10.csv",top)
