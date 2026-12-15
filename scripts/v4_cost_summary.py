"""Reproducible training-side gaps, additive decomposition and validation trajectories."""
import argparse
import itertools
from collections import Counter

import numpy as np
import pandas as pd

from scripts.v4_cost_run import (ROOT, RUNS, CHECK, METHODS, LONG_OFFSETS, checked_inputs, jobs,
                                  file_hash, content_hash, load_json, write_manifest, Path)

PARTS = ["primary","backup","comm","reserve","recovery"]
LEVELS = ["workflow","load","sla"]
KEYS = ["iid","rep"]
ALNS, GCN, LONG = METHODS
TABLES = ROOT/"tables"


def export(rows, name):
    frame = pd.DataFrame(rows)
    TABLES.mkdir(exist_ok=True, parents=True)
    frame.to_csv(TABLES/(name+".csv"),index=False,float_format="%.12g")
    return frame


def read_runs(validation_only=False):
    info = checked_inputs()
    meta = load_json(ROOT/"verified_manifest.json")["spec"]
    assert meta["inputs"] == info["inputs"] and meta["script"] == file_hash("scripts/v4_cost_run.py")
    if not validation_only:
        done = load_json(ROOT/"complete.json")
        assert done["spec"] == meta and len(done["files"]) == 3600
    data = []
    for e,m,r in jobs(info):
        if validation_only and e["group"] != "validation":
            continue
        path = RUNS/e["group"]/f"{e['iid']}_{m}_{r}.json"
        if not validation_only:
            assert file_hash(path) == done["files"][path.name]
        d = load_json(path)
        assert all(d[k]==v for k,v in e.items()) and d["rep"]==r and d["method"]==m
        assert d["seed_alns"] == 2026 + (LONG_OFFSETS[r] if m==LONG else r)
        assert content_hash(d["deployment"])==d["solution"]
        assert d["steps"]==10000 if m==LONG else 900<=d["steps"]<=1000
        assert d["feasible"] == (d["first"] is not None)
        for prefix in ["","best_"]:
            assert np.isclose(sum(d[prefix+k] for k in PARTS),d[prefix+"cost"],rtol=1e-10,atol=1e-10)
        if d["feasible"]:
            assert d["best_cost"] <= d["cost"] + 1e-9
            assert d["improvements"][-1][1] == d["best_cost"]
            assert d["first"] == d["improvements"][0][0]
        for t in CHECK:
            assert d[f"t{t}"] == min((cost for step,cost in d["improvements"] if step<=t),default=None)
        if m!=LONG:
            assert (d["best_cost"] if d["feasible"] else None) == d["t1000"]
        for prefix in ("","best_"):
            dep = d.pop(prefix+"deployment")
            d[prefix+"placement_id"] = content_hash([dep["placement"],dep["mode"]])
            d[prefix+"extra_replicas"] = sum(len(nodes)-1 for nodes in dep["placement"].values())
        d.pop("improvements")
        d.pop("path")
        data.append(d)
    frame = pd.DataFrame(data).sort_values(["group","iid","method","rep"])
    assert not frame.duplicated(["iid","rep","method"]).any()
    return frame


def cuts(frame):
    yield "all","all",frame
    for var in LEVELS:
        for name,d in frame.groupby(var):
            yield var,name,d


def avg(s):
    return float(s.mean()) if len(s) else None


def trajectory(val):
    assert len(val)==1350
    old = pd.read_csv(ROOT.parent/"cache"/"pairs.csv",float_precision="round_trip").rename(columns={"algo":"method"})
    comp = val.merge(old, on=KEYS+["method"], validate="1:1", suffixes=("","_prior"))
    assert len(comp)==1350
    agree = (comp.solution==comp.on_sha) & (comp.feasible==comp.feasible_prior) & np.isclose(comp.cost,comp.cost_prior,rtol=0,atol=1e-9)
    # Pair within instance and rep only. Keep absent costs missing.
    a,g = [val.loc[val.method==m].set_index(KEYS).sort_index() for m in METHODS[:2]]
    assert a.index.equals(g.index) and len(a)==675
    rows=[]
    for t in CHECK:
        k = f"t{t}"
        for cohort in ("both_at_t","both_at_100"):
            common = (a[k].notna() & g[k].notna()) if cohort=="both_at_t" else (a.t100.notna() & g.t100.notna())
            x,y = a.loc[common,k],g.loc[common,k]
            rows.append(dict(t=t,cohort=cohort,alns_n=a[k].count(),gcn_n=g[k].count(),pairs=len(x),
                        alns=x.mean(),gcn=y.mean(),diff=(y-x).mean(),pct=((y/x-1)*100).mean(),
                        median_pct=((y/x-1)*100).median(),ratio_pct=(y.mean()/x.mean()-1)*100,
                        gcn_wins=((y-x)<-1e-9).sum(),alns_wins=((x-y)<-1e-9).sum()))
    common = a.feasible & g.feasible
    first = []
    for name,mask in (("own",None),("both",common)):
        for df,method in ((a,ALNS),(g,GCN)):
            series = df.loc[df.feasible if mask is None else mask,"first"]
            first.append(dict(cohort=name,method=method,n=len(series),warm=int((series==0).sum()),
                              mean=series.mean(),p50=series.median(),p90=series.quantile(.9),
                              max=series.max()))
    export(first,"first")
    export(rows,"checkpoints")
    export(val,"validation")
    diff = g.loc[common,"first"] - a.loc[common,"first"]
    details = dict(agreement=int(agree.sum()), final_pairs=int(common.sum()),
                alns_earlier=int((diff>0).sum()), gcn_earlier=int((diff<0).sum()),
                same=int((diff==0).sum()),mean_first_diff=diff.mean(), median_first_diff=diff.median(),
                only_gcn=int((g.feasible & ~a.feasible).sum()), only_alns=int((a.feasible & ~g.feasible).sum()),
                final_only=int(val.final_only.sum()), early_stops=int((val.steps<1000).sum()))
    write_manifest(details,TABLES/"validation.json")
    print(details)


def comparison(data, group):
    base = data[data.method==LONG]
    ids = base[["iid",*LEVELS]].drop_duplicates()
    feasible = base[base.feasible]
    best = feasible.loc[feasible.groupby("iid").best_cost.idxmin()].copy()
    refs = best.set_index("iid")["best_cost"]
    refs_ret = feasible.groupby("iid").cost.min()
    assert refs.index.is_unique
    long_info = ids.set_index("iid").assign(reference=refs,returned_ref=refs_ret,
                  long_feasible=feasible.groupby("iid").size().reindex(ids.iid,fill_value=0),
                  best_seed=best.set_index("iid").seed_alns,
                  first_k=base.groupby("iid").t1000.min()).reset_index()
    export(long_info,group+"_reference")
    pairrows,gaprows,instance_rows = [],[],[]
    for mode,prefix in (("returned",""),("history","best_"),("returned_vs_returned","")):
        target = refs_ret if mode=="returned_vs_returned" else refs
        normal=data[data.method!=LONG].copy()
        normal["value"]=normal[prefix+"cost"].where(normal.feasible)
        normal["ref"]=normal.iid.map(target)
        normal["gap"]=100*(normal.value/normal.ref-1)
        if mode!="returned_vs_returned":
            per=normal.groupby(["iid","method",*LEVELS],as_index=False).agg(
                feasible=("feasible","sum"),ref=("ref","first"),mean=("value","mean"),
                min_cost=("value","min"),gap=("gap","mean"),best_gap=("gap","min"))
            per["mode"]=mode
            instance_rows.extend(per.to_dict("records"))
        for dim,key,s in cuts(normal):
            a,g = [s[s.method==m].set_index(KEYS).sort_index() for m in METHODS[:2]]
            assert a.index.equals(g.index)
            common=a.feasible & g.feasible
            both=common & a.ref.notna()
            effect=100*(g.loc[common,"value"]/a.loc[common,"value"]-1)
            pairrows.append(dict(group=group,mode=mode,dimension=dim,level=key,all_pairs=len(a),
                            both=int(common.sum()),with_ref=int(both.sum()),alns_feas=int(a.feasible.sum()),
                            gcn_feas=int(g.feasible.sum()),alns_gap=avg(a.loc[both,"gap"]),
                            gcn_gap=avg(g.loc[both,"gap"]),gcn_vs_alns_pct=avg(effect),
                            median_pct=effect.median(),gcn_wins=int((effect < -1e-9).sum()),
                            alns_wins=int((effect > 1e-9).sum()),
                            alns_cost=avg(a.loc[common,"value"]),gcn_cost=avg(g.loc[common,"value"])))
            for method,x in s.groupby("method"):
                valid=x.dropna(subset=["gap"])
                sample=valid.groupby("iid").gap
                gaprows.append(dict(group=group,mode=mode,dimension=dim,level=key,method=method,
                    instances=x.iid.nunique(),ref_count=x.loc[x.ref.notna(),"iid"].nunique(),
                    n=x.iid.size,feasible=int(x.feasible.sum()),used=len(valid),used_iid=valid.iid.nunique(),
                    avg_gap=avg(sample.mean()),run_gap=avg(valid.gap),median=sample.mean().median(),
                    best_of_5=avg(sample.min()),below_ref=int((valid.gap < -1e-9).sum())))
    export(instance_rows,group+"_instances")
    return gaprows,pairrows,best


def composition(df,group):
    feasible=df[df.feasible].copy()
    out=[]
    spans=[]
    for label,sub in [("returned",""),("history","best_")]:
        for method,x in [("pooled",feasible),*list(feasible.groupby("method"))]:
            total=x[sub+"cost"]
            row=dict(group=group,mode=label,method=method,n=len(x),instances=x.iid.nunique(),
                     avg_cost=avg(total))
            for k in PARTS:
                row[k]=avg(x[sub+k]/total*100)
                row[k+"_pooled"]=x[sub+k].sum()/total.sum()*100
            out.append(row)
            for iid,block in x.groupby("iid"):
                distinct=block.drop_duplicates(subset=sub+"placement_id")
                if len(distinct)<2:
                    continue
                amounts=distinct[[sub+k for k in PARTS]].to_numpy()
                mean=distinct[sub+"cost"].mean()
                i,j=np.triu_indices(len(distinct),1)
                diff=np.abs(amounts[i]-amounts[j]).mean(axis=0)/mean*100
                ranges=np.ptp(amounts,axis=0)/mean*100
                if max(ranges)<1e-10:
                    continue
                spans.append(dict(group=group,mode=label,method=method,iid=iid,n_distinct=len(distinct),
                                  biggest=PARTS[np.argmax(diff)],range_max=PARTS[np.argmax(ranges)],
                                  **dict(zip(PARTS,diff)),**dict(zip(["range_"+k for k in PARTS],ranges))))
    return out,spans


def opportunity(data, best, group):
    ref=best.set_index("iid")
    items=[]
    for method in METHODS[:2]:
        d=data[data.feasible & (data.method==method) & data.iid.isin(ref.index)].set_index("iid")
        for mode,p in (("returned",""),("history","best_")):
            r=ref.loc[d.index]
            savings=(1-r.best_cost/d[p+"cost"])*100
            row=dict(group=group,method=method,mode=mode,n=len(d),avg_saving=avg(savings),
                     p50=savings.median(),p90=savings.quantile(.9),over5=int((savings>5).sum()))
            for k in PARTS:
                row[k]=avg((d[p+k]-r["best_"+k])/d[p+"cost"]*100)
            assert np.isclose(sum(row[k] for k in PARTS),row["avg_saving"])
            items.append(row)
    return items


def all_tables(data):
    dev=data[data.group!="validation"]
    export(dev,"development")
    gaps,pairs,parts,spans,targets=[],[],[],[],[]
    for group,d in dev.groupby("group"):
        g,p,best=comparison(d,group)
        gaps+=g
        pairs+=p
        x,y=composition(d,group)
        parts+=x
        spans+=y
        targets+=opportunity(d,best,group)
    x,y=composition(data[data.group=="validation"],"validation")
    parts+=x
    spans+=y
    export(gaps,"gaps")
    export(pairs,"pairs")
    export(parts,"composition")
    export(targets,"opportunity")
    variations=export(spans,"within")
    grouped=[]
    for key,block in variations.groupby(["group","mode","method"]):
        grouped.append(dict(zip(("group","mode","method"),key),instances=len(block),
                            **{k:block[k].mean() for k in PARTS},
                            **{k+"_wins":int((block.biggest==k).sum()) for k in PARTS}))
    export(grouped,"variation")
    summary=[]
    for (group,m),s in data.groupby(["group","method"]):
        ok=s[s.feasible]
        lost=100*(ok.cost/ok.best_cost-1)
        summary.append(dict(group=group,method=m,runs=len(s),steps=int(s.steps.sum()),min_steps=s.steps.min(),
                        feasible=len(ok),instances=ok.iid.nunique(),returned_higher=int((lost>1e-9).sum()),
                        mean_loss=avg(lost),median_loss=lost.median(),max_loss=lost.max(),final_only=int(s.final_only.sum()),
                        hits=s.hits.sum(),misses=s.misses.sum(),avg_s=s.seconds.mean(),process_h=s.seconds.sum()/3600))
    export(summary,"summary")
    attribution, teachers = [], []
    for group,s in dev.groupby("group"):
        a,g = [s[(s.method==m)&s.feasible].set_index(KEYS) for m in METHODS[:2]]
        both = a.index.intersection(g.index)
        a,g = a.loc[both],g.loc[both]
        for idx,block in [("all",a), *list(a.groupby(["workflow","sla"]))]:
            b = g.loc[block.index]
            delta = 100*(b.cost/block.cost-1)
            row = dict(group=group,workflow="all" if idx=="all" else idx[0],
                       sla="all" if idx=="all" else idx[1], pairs=len(block),
                       alns_extra=block.extra_replicas.mean(),gcn_extra=b.extra_replicas.mean(),
                       relative=delta.mean(), winning_instances=int((delta.groupby(level=0).mean()<0).sum()),
                       instances=block.index.get_level_values(0).nunique())
            for k in PARTS:
                row[k]=avg((b[k]-block[k])/block.cost*100)
            assert np.isclose(sum(row[k] for k in PARTS),row["relative"],atol=1e-8)
            attribution.append(row)
        ref = pd.read_csv(TABLES/(group+"_reference.csv"))
        for dim,key,x in cuts(ref):
            gain=(100*(1-x.reference/x.first_k)).dropna()
            teachers.append(dict(group=group,dimension=dim,level=key,instances=len(x),
                            covered_1000=x.first_k.count(),covered_10000=x.reference.count(),
                            pct_saved=avg(gain),median=gain.median(),over_5=int((gain>5).sum())))
    export(attribution,"attribution")
    export(teachers,"teacher")
    prior=pd.read_csv(ROOT.parent/"upper"/"online"/"runs.csv",float_precision="round_trip")
    comp=data[(data.group=="small") & (data.method==ALNS)].merge(prior[prior.method=="plain"],
           on=KEYS,validate="1:1",suffixes=("","_prev"))
    assert len(comp)==675
    print("Matched v4 ALNS outputs",int(((comp.feasible==comp.feasible_prev) &
          np.isclose(comp.cost,comp.cost_prev,rtol=0,atol=1e-9)).sum()))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--validation-only",action="store_true")
    args=parser.parse_args()
    runs=read_runs(args.validation_only)
    trajectory(runs[runs.group=="validation"])
    if not args.validation_only:
        all_tables(runs)
