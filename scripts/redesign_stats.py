"""Aggregate the learning-only replays; no access to test results or test2."""
from collections import Counter
import math
import numpy as np
import pandas as pd
from scripts.diagnose_trace import TEMP,OUT,ALGS
from gcnalns.utils.io import load_json

KINDS=("task","node","link")


def table(df,name):
    df.to_csv(OUT/(name+".csv"),index=False,float_format="%.10g")


def finals():
    ends=[z for p in sorted(TEMP.glob("end_*.json")) for z in load_json(p)]
    if len(ends)!=1350:
        raise ValueError("Incomplete deployment replay")
    frows=[]
    wrows=[]
    for x in ends:
        row={k:x[k] for k in ("iid","dag","algo","sla","tier","rep","n","r_max","r_eff","budget_s",
                              "feasible","n_faults","checked","missing","err","bits","late")}
        row.update(pos=x["bits"].bit_count(),rate=x["bits"].bit_count()/x["n"])
        worst=x["worst"]
        union=0
        for w in worst:
            union|=w["mask"]
            wrows.append(dict(iid=x["iid"],algo=x["algo"],rep=x["rep"],weight=1/len(worst),**w))
        row.update(worst_union=union.bit_count(),ties=len(worst))
        for k in KINDS:
            row[k+"_total"]=x["totals"][k]
            row[k+"_viol"]=x["counts"].get(k,0)
            row[k+"_budget"]=x["budget"].get(k,0)
        frows.append(row)
    f=pd.DataFrame(frows)
    w=pd.DataFrame(wrows)
    if f.duplicated(["iid","algo","rep"]).any() or len(f[f.feasible])!=977 or f.err.max()>1e-9:
        raise ValueError("Replay fails reference checks")
    by=[]
    for (iid,name),g in f.groupby(["iid","algo"]):
        bad=g[~g.feasible]
        if len(g)!=5:
            raise ValueError("Unexpected rep count")
        masks=g.bits.tolist()
        seen=twice=0
        for m in masks:
            twice|=seen&m
            seen|=m
        by.append(dict(iid=iid,algorithm=name,n=g.n.iloc[0],infeasible=len(bad),
                       mean_all=g.rate.mean(),mean_infeasible=bad.rate.mean(),union=seen.bit_count()/g.n.iloc[0],
                       positives_at_least_twice=twice.bit_count(),positive_union=seen.bit_count()))
    table(pd.DataFrame(by),"per_instance")
    table(f,"validation_final")
    table(w,"worst")
    return f,w


def recurrence(steps,n):
    # One observation per distinct deployment, only observations with a chain.
    masks={r["state"]:r["mask"] for r in steps if r["mask"]}
    seen=twice=0
    for m in masks.values():
        twice|=seen&m
        seen|=m
    eligible=len(masks)>=2
    pairs=[(a,b) for a,b in zip(steps,steps[1:]) if a["mask"] and b["mask"] and a["state"]!=b["state"]]
    return dict(distinct_violations=len(masks),ever=seen.bit_count() if eligible else 0,
                again=twice.bit_count() if eligible else 0,transitions=len(pairs),
                prior=sum(a["k"] for a,b in pairs),
                retained=sum((a["mask"]&b["mask"]).bit_count() for a,b in pairs),
                expected=sum(a["k"]*b["k"]/n for a,b in pairs))


def trajectories():
    rows=[]
    actions=[]
    for p in sorted(TEMP.glob("profile2_*.json")):
        data=load_json(p)
        meta=data["meta"]
        seq=data["stream"]
        steps=data["steps"]
        n=meta["n"]
        if sum(s["multiplicity"] for s in seq)!=meta["calls"]:
            raise ValueError("Missing verifier calls")
        meta.update(recurrence(steps,n))
        meta.update(frac=meta["full_sec"]/meta["elapsed"],final_frac=meta["final_sec"]/meta["elapsed"],
                    final_positive=meta["final_mask"].bit_count(),sampled=len(steps))
        for prefix in ("raw","unique"):
            def freq(x):
                return x["multiplicity"] if prefix=="raw" else 1
            def total(fn):
                return sum(fn(s)*freq(s) for s in seq)
            def valid(s):
                return not s["late"] and not s["missing"]
            k=total(valid)
            y=total(lambda s:s["mask"].bit_count() if valid(s) else 0)
            meta.update({prefix+"_valid":k,prefix+"_labels":n*k,prefix+"_positive":y,
                         prefix+"_negative":n*k-y,prefix+"_late":total(lambda s:s["late"]),
                         prefix+"_missing":total(lambda s:s["missing"]>0),
                         prefix+"_failed":total(lambda s:not s["ok"]),
                         prefix+"_binding":total(lambda s:s["faults"]>0),
                         prefix+"_budget":total(lambda s:s["rmax"]>s["budget"]+1e-9)})
        rows.append(meta)
        for r in steps:
            actions.append(dict(**{k:meta[k] for k in ("iid","algo","role","n","dag","sla","tier")},**r))
    d=pd.DataFrame(rows)
    a=pd.DataFrame(actions)
    if len(d)!=360 or d.duplicated(["iid","algo"]).any() or d.max_err.max()>1e-9:
        raise ValueError("Incomplete search replay")
    table(d,"profiles")
    table(a,"sampled_actions")
    return d,a


def operators(a,narrow=False):
    if narrow:
        a=a.copy()
        a["k"]=a.worst_mask.map(int.bit_count)
        a["hits"]=[sum((int(mask)>>t)&1 for t in rm) for mask,rm in zip(a.worst_mask,a.removed)]
        a["random_tasks"]=a.q*a.k/a.n
        a["random_any"]=[1-math.comb(n-k,q)/math.comb(n,q) for n,k,q in zip(a.n,a.k,a.q)]
    out=[]
    for role in ("train","val"):
        for name in ALGS:
            actions=a[(a.algo==name)&(a.role==role)&~a.late&(a.missing==0)&(a.k>0)]
            for op,b in [*actions.groupby("op"),("all",actions)]:
                nz=b[b.q>0]
                if not len(nz):
                    continue
                # Paired rates conditioned on state, size and removal count.
                hits=nz.hits.sum()
                q=nz.q.sum()
                expected=nz.random_tasks.sum()
                # Keep all SLA variants of a given DAG/window together.
                per=nz.groupby(nz.iid.str.replace("_(tight|medium|loose)_real$","",regex=True))[
                    ["hits","random_tasks","q"]].sum()
                rng=np.random.default_rng(2107)
                boot=rng.integers(0,len(per),size=(2000,len(per)))
                changes=(per.hits-per.random_tasks).to_numpy()[boot].sum(1)/per.q.to_numpy()[boot].sum(1)
                lo,hi=np.quantile(changes,[.025,.975])
                out.append(dict(role=role,algo=name,op=op,states=len(b),empty=len(b)-len(nz),
                    snapshots=len(per),draws=int(q),hits=int(hits),precision=hits/q,random=expected/q,
                    diff=(hits-expected)/q,lo=lo,hi=hi,any_hit=(nz.hits>0).mean(),
                    random_any=nz.random_any.mean(),recall=hits/nz.k.sum(),
                    random_recall=expected/nz.k.sum()))
    op=pd.DataFrame(out)
    table(op,"operators_worst" if narrow else "operators")
    return op


def main():
    f,w=finals()
    d,a=trajectories()
    op=operators(a)
    operators(a,True)
    print("validation",len(f),"worst",len(w),"search",len(d),"observations",len(a))
    print(op[op.role=="val"][["algo","op","states","empty","draws","precision","random","diff","lo","hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
