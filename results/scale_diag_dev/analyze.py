"""Offline accounting for A1/A2/B1, using observations only."""
from extra import raw,solution
from diag import *
from links_offline import Replay
from itertools import groupby
from collections import Counter
import numpy as np


def key(sol,x):
    seq,kind,i,j,k,l=x[:6]
    if kind=="node":
        return f"n:{k}"
    if kind=="task":
        return f"t:{i}:{sol.placement[i].index(k)}"
    return f"l:{i}:{j}:{sol.placement[i].index(k)}:{sol.placement[j].index(l)}"


def stopping(scenarios,mode):
    order=sorted(scenarios,key=(lambda s:{"node":0,"task":1,"link":2}[s["kind"]])
                 if mode=="real" else lambda s:-s["r"])
    for n,s in enumerate(order,1):
        if s["violation"]:
            return n,sum(x["cpu"] for x in order[n:])
    return None,0.


def analyze(e,requests,calls,writer):
    inst=load(e)
    iid=e["iid"]
    cfg=load_config(FROZEN_CONFIG_PATH)
    fac=get_factory(inst,cfg)
    data=raw(e)
    traced=json.loads((D/"measured"/(iid+".json")).read_bytes())
    records=traced["calls"]
    deployments={d[0]:d for d in data["deploy"]}
    meta=dict(iid=iid,scale=e["scale"],source=e["source"],tasks=int(e["tasks"]))
    counts=Counter()
    seen={}
    pool=set()
    for r in records:
        h=r["deployment"]
        if h in seen:
            check(seen[h]==r["feasible"],"repeat feasibility",iid)
        seen[h]=r["feasible"]
        requests.append(dict(meta,**r,repeat_failed=int(not r["feasible"] and counts[h]>0)))
        counts[h]+=1
    assert len(deployments)==sum(not x["hit"] for x in records)
    for seq,group in groupby(data["samples"],lambda x:x[0]):
        input_rows=list(group)
        r=records[seq]
        sol=solution(deployments[seq])
        assert not r["hit"] and len(input_rows)==r["faults"]
        check(dep(sol)==r["solution"] and content_hash(alns.deployment_key(sol))==r["deployment"],"deployment",iid)
        base=compute_schedule(inst,sol,fac,cfg)
        check(base.cmax.hex()==r["c_base"].hex(),"base",iid)
        # Process CPU is coarse. Use the call's CPU per cycle for scenario shares.
        unit=1e-9*r["cpu_ns"]/r["cycles"]
        ss=[]
        only_single=all(len(ks)==1 for ks in sol.placement.values())
        # Offline CPU timing includes one reference pass and all link propagations.
        links=[x for x in input_rows if x[1]=="link"]
        begin=cpu()
        start=ticks()
        offline=Replay(inst,sol,base,fac,cfg) if links else None
        setup=ticks()-start
        propagation=[]
        for x in links:
            t=ticks()
            out=offline.propagate(*x[2:6])
            propagation.append((out,ticks()-t))
        elapsed=ticks()-start
        offline_raw=1e-9*(cpu()-begin)
        # Use the same CPU-seconds/cycle as the measured simulation for
        # sub-tick batches. Retain the direct process-clock measurement too.
        offline_cpu=elapsed*unit
        timings=iter(propagation)
        for pos,x in enumerate(input_rows):
            _,kind,i,j,k,l,end,delay,cycles,ns,arr=x
            assert max(0.,end-base.cmax).hex()==delay.hex()
            tag=key(sol,x)
            z=dict(iid=iid,seq=seq,pos=pos,kind=kind,key=tag,i=i,j=j,k=k,l=l,cmax=end,r=delay,
                   r_eff=r["r_eff"],over=int(delay>r["r_eff"]),violation=int(delay>r["r_eff"]+1e-9),
                   cycles=cycles,cpu_raw_ns=ns,cpu=cycles*unit,in_pool=int(tag in pool))
            if kind=="link":
                normal,after,delta,max_delta=offline.arrivals(i,j,k,l,arr)
                (c2,r2,affected),cyc=next(timings)
                z.update(arrival_base=normal,arrival_fault=after,delta=delta,delta_max=max_delta,
                         excess=delay-delta,bound_bad=int(delay>delta+1e-9),covered=int(delta<=r["r_eff"]),
                         all_single=int(only_single),active_consumer=int(sol.is_active(j)),
                         c2=c2,r2=r2,affected=affected,prop_cycles=cyc,
                         c_bits=int(c2.hex()==end.hex()),r_bits=int(r2.hex()==delay.hex()))
            writer.writerow(z)
            ss.append(z)
        assert max(s["r"] for s in ss).hex()==r["r_max"].hex()
        assert len({s["key"] for s in ss})==len(ss)
        v={s["key"] for s in ss if s["violation"]}
        assert not (v and r["feasible"])
        pc=sum(s["cpu"] for s in ss if s["in_pool"])
        hit=bool(pool & v)
        vc=r["cpu_ns"]*1e-9
        obs=dict(meta,**r,cpu=vc,sim_cpu=r["sim_cycles"]*unit,other_cpu=(r["cycles"]-r["sim_cycles"])*unit,
                 err=r["estimate"]-r["r_max"],violations=len(v),pool_before=len(pool),
                 pool_present=sum(s["in_pool"] for s in ss),pool_cpu=pc,intercepted=int(hit),
                 b_gross=vc-pc if hit else 0.,b_pass=pc if r["feasible"] else 0.,
                 b_miss=pc if not hit and not r["feasible"] else 0.,
                 b_net=vc*hit-pc,offline_cpu=offline_cpu,offline_raw=offline_raw,offline_cycles=elapsed,setup_cycles=setup,
                 only_single=int(only_single),sim_base_diff=0. if not links else
                 offline.effective[offline.latest[0]][0]-base.cmax)
        for m in ["real","ideal"]:
            obs[m+"_pos"],obs[m+"_saved"]=stopping(ss,m)
        if not r["feasible"]:
            pool.update(v)
        for kind in ["task","node","link"]:
            xs=[s for s in ss if s["kind"]==kind]
            obs[kind+"_n"]=len(xs)
            obs[kind+"_cpu"]=sum(x["cpu"] for x in xs)
        xs=[s for s in ss if s["kind"]=="link"]
        cover=[x for x in xs if x["covered"]]
        obs.update(bad=sum(x["bound_bad"] for x in xs),
                   max_excess=max([0.]+[x["excess"] for x in xs]),
                   bad_max_delta=sum(x["r"]>x["delta_max"]+1e-9 for x in xs),
                   active_n=sum(x["active_consumer"] for x in xs),
                   covered=len(cover),false_safe=sum(x["violation"] for x in cover),
                   safe_single_n=len(cover)*only_single,
                   safe_single_cpu=sum(x["cpu"] for x in cover)*only_single,
                   covered_cpu=sum(x["cpu"] for x in cover),
                   c_diff=sum(not x["c_bits"] for x in xs),r_diff=sum(not x["r_bits"] for x in xs),
                   c_error=max([0.]+[abs(x["c2"]-x["cmax"]) for x in xs]),
                   r_error=max([0.]+[abs(x["r2"]-x["r"]) for x in xs]))
        calls.append(obs)


def report(group,rows,req):
    def total(k):
        return sum(r[k] for r in rows)
    def high(k):
        return max(r[k] for r in rows)
    fail=[r for r in rows if not r["feasible"]]
    passed=len(rows)-len(fail)
    vc=total("cpu")
    def pct(k):
        return 100*total(k)/vc
    out=dict(group=group,runs=len({r["iid"] for r in rows}),requests=len(req),calls=len(rows),failed=len(fail),
             failed_pct=100*len(fail)/len(rows),verify_cpu=vc,sim_cpu=total("sim_cpu"),overhead=total("other_cpu"),
             scenarios=total("faults"),ms=1000*total("sim_cpu")/total("faults"),passed=passed,
             real_pct=pct("real_saved"),ideal_pct=pct("ideal_saved"),link_pct=pct("link_cpu"),
             link_share=100*total("link_n")/total("faults"),b_candidate_pct=pct("covered_cpu"),
             single_pct=pct("safe_single_cpu"),c_pct=pct("link_cpu")-pct("offline_cpu"),
             c_speed=total("link_cpu")/total("offline_cpu"),offline_raw=total("offline_raw"),
             c_raw_pct=pct("link_cpu")-pct("offline_raw"),pool_gross_pct=pct("b_gross"),
             pool_net_pct=pct("b_net"),pass_extra_pct=pct("b_pass"),
             pass_fraction=100*total("b_pass")/sum(x["cpu"] for x in rows if x["feasible"]) if passed else None,
             no_violation=sum(not r["violations"] for r in fail),
             rejected_est_pass=sum(r["estimated_pass"] for r in fail),est_pass=total("estimated_pass"),
             repeats=sum(x["repeat_failed"] for x in req),full_repeats=sum(x["repeat_failed"] for x in req if not x["hit"]),
             repeat_keys=len({(x["iid"],x["deployment"]) for x in req if x["repeat_failed"]}),
             hits=sum(x["hit"] for x in req),base_changed=sum(x["sim_base_diff"]!=0. for x in rows))
    for k in ("task_n node_n link_n task_cpu node_cpu link_cpu active_n bad bad_max_delta covered false_safe "
              "safe_single_n c_diff r_diff offline_cpu intercepted b_pass b_miss b_net b_gross").split():
        out[k]=total(k)
    for k in ("max_excess","c_error","r_error"):
        out[k]=high(k)
    errors=[r["err"] for r in rows]
    out.update(optimistic=sum(v<0 for v in errors),equal=sum(v==0 for v in errors),mean_err=float(np.mean(errors)))
    for p in (0,5,25,50,75,95,100):
        out["p"+str(p)]=float(np.percentile(errors,p))
    return out


def main():
    check((D/"execution.json").is_file() and not (D/"STOP.json").exists(),"run incomplete")
    panel=read(D/"panel.csv")
    cols=("iid seq pos kind key i j k l cmax r r_eff over violation cycles cpu_raw_ns cpu in_pool "
          "arrival_base arrival_fault delta delta_max excess bound_bad covered all_single active_consumer "
          "c2 r2 affected prop_cycles c_bits r_bits").split()
    requests,calls=[],[]
    with gzip.open(D/"scenarios.csv.gz","xt",encoding="utf8",newline="",compresslevel=3) as f:
        writer=csv.DictWriter(f,fieldnames=cols,lineterminator="\n")
        writer.writeheader()
        for e in panel:
            analyze(e,requests,calls,writer)
            print(e["iid"],len(calls),flush=True)
    write_csv(D/"requests.csv",requests)
    write_csv(D/"calls.csv",calls)
    summary=[]
    for g in ["small","medium","large","large500","large1000"]:
        def subset(xs):
            return [r for r in xs if r["scale"]==g or r["scale"]+str(r["tasks"])==g]
        summary.append(report(g,subset(calls),subset(requests)))
    write_csv(D/"summary.csv",summary)
    by_case=[]
    for e in panel:
        group=[r for r in calls if r["iid"]==e["iid"]]
        by_case.append(dict(iid=e["iid"],tasks=int(e["tasks"]),calls=len(group),scale=e["scale"],
                            scenarios=sum(x["faults"] for x in group),ms=1000*sum(x["sim_cpu"] for x in group)/
                            sum(x["faults"] for x in group),failed=sum(not x["feasible"] for x in group)))
    write_csv(D/"by_case.csv",by_case)
    def fit(x):
        a,b=np.polyfit(np.log([r["tasks"] for r in x]),np.log([r["ms"] for r in x]),1)
        y=np.log([r["ms"] for r in x])
        residual=y-(a*np.log([r["tasks"] for r in x])+b)
        return dict(k=float(a),coef_ms=float(np.exp(b)),r2=float(1-np.sum(residual**2)/np.sum((y-y.mean())**2)))
    write_json(D/"fit.json",dict(all=fit(by_case),medium_large=fit([x for x in by_case if x["scale"]!="small"])))


if __name__=="__main__":
    main()
