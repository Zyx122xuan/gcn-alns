"""Descriptive paired analysis of the completed v3 control, isolated from diagnosis."""
import pandas as pd
from scripts.real_studies import main_frame
from scripts.real_protocol3 import ROOT

OUT=ROOT/"redesign"


def main():
    df=main_frame()
    if len(df)!=3750 or df.code_sha256.nunique()!=1:
        raise ValueError("Incomplete comparison")
    keys=["iid","scale","instance_sha256","rep"]
    a=df[df.algorithm=="ALNS"]
    g=df[df.algorithm=="GCN-ALNS"]
    data=a.merge(g,on=keys,validate="one_to_one",suffixes=("_a","_g"))
    if len(data)!=750:
        raise ValueError("Missing pairs")
    rows=[]
    for label,group in [*data.groupby("scale"),("all",data)]:
        fa=group.feasible_a.astype(bool)
        fg=group.feasible_g.astype(bool)
        shared=group[fa&fg]
        ca=shared.cost_total_a.mean()
        cg=shared.cost_total_g.mean()
        rows.append(dict(scale=label,pairs=len(group),alns=fa.sum(),v3=fg.sum(),
                         alns_only=(fa&~fg).sum(),v3_only=(~fa&fg).sum(),both=len(shared),
                         neither=(~fa&~fg).sum(),alns_cost=ca,v3_cost=cg,cost_change_pct=100*(cg/ca-1)))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"control_pairs.csv",index=False)
    print(d.to_string(index=False))


if __name__=="__main__":
    main()
