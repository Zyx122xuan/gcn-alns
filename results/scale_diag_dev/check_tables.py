"""Validate compressed rows against recorded measurements and independent sums."""
import csv, gzip, json, math
from collections import Counter
from itertools import groupby
from pathlib import Path

D=Path('results/scale_diag_dev')


def rows(name):
    with (D/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    calls=rows("calls.csv")
    panel=rows("panel.csv")
    summary={r["group"]:r for r in rows("summary.csv")}
    keys=[(r["iid"],int(r["seq"])) for r in calls]
    assert len(keys)==len(set(keys))
    audit=Counter()
    count=0
    with gzip.open(D/"scenarios.csv.gz","rt",encoding="utf8") as f:
        pool=set()
        prev=None
        for pair,entries in groupby(csv.DictReader(f),lambda r:(r["iid"],int(r["seq"]))):
            assert pair==keys[count]
            if prev!=pair[0]:
                pool=set()
                prev=pair[0]
            x=calls[count]
            count+=1
            sc=list(entries)
            assert len(sc)==int(x["faults"])
            assert int(x["pool_before"])==len(pool)
            assert all((r["key"] in pool)==bool(int(r["in_pool"])) for r in sc)
            assert sum(int(r["cycles"]) for r in sc)==int(x["sim_cycles"])
            assert math.isclose(sum(float(r["cpu"]) for r in sc)+float(x["other_cpu"]),float(x["cpu"]))
            assert max(float(r["r"]) for r in sc)==float(x["r_max"])
            bad={r["key"] for r in sc if float(r["r"])>float(x["r_eff"])+1e-9}
            assert len(bad)==int(x["violations"]) and bool(bad&pool)==bool(int(x["intercepted"]))
            if x["feasible"]=="False":
                pool.update(bad)
            else:
                assert not bad
            for sort in ("real","ideal"):
                rank={"node":0,"task":1,"link":2}
                order=sorted(sc,key=lambda r:rank[r["kind"]] if sort=="real" else -float(r["r"]))
                idx=next((i+1 for i,r in enumerate(order) if r["key"] in bad),len(sc))
                assert (int(x[sort+"_pos"]) if x[sort+"_pos"] else len(sc))==idx
                assert math.isclose(sum(float(r["cpu"]) for r in order[idx:]),float(x[sort+"_saved"]))
            for r in sc:
                g=x["scale"]
                audit[g,"scenarios"]+=1
                audit[g,r["kind"]+"_n"]+=1
                if r["kind"]=="link":
                    assert float(r["delta"])==max(0.,float(r["arrival_fault"])-float(r["arrival_base"]))
                    audit[g,"covered"]+=int(float(r["delta"])<=float(r["r_eff"]))
                    audit[g,"bad"]+=int(float(r["r"])>float(r["delta"])+1e-9)
                    audit[g,"r_diff"]+=int(float(r["r2"]).hex()!=float(r["r"]).hex())
                    audit[g,"c_diff"]+=int(float(r["c2"]).hex()!=float(r["cmax"]).hex())
    assert count==len(calls)
    for (g,k),n in audit.items():
        assert int(summary[g][k])==n
    for g in ("small","medium","large"):
        xs=[r for r in calls if r["scale"]==g]
        vc=sum(float(x["cpu"]) for x in xs)
        for field,raw in [("real_pct","real_saved"),("ideal_pct","ideal_saved"),("pool_net_pct","b_net"),
                          ("link_pct","link_cpu"),("b_candidate_pct","covered_cpu")]:
            assert math.isclose(float(summary[g][field]),100*sum(float(x[raw]) for x in xs)/vc)
    print(len(panel),len(calls),sum(n for (g,k),n in audit.items() if k=="scenarios"),"OK")


if __name__=="__main__":
    main()
