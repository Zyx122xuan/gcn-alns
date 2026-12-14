"""Scenario estimates in serial process-hours. Planning assumptions, never test outcomes."""
from pathlib import Path
import pandas as pd
from gcnalns.utils.io import load_json

OUT = Path("results/real_v1/p5")


def costs(scale, ratio):
    times, checks = [], []
    for name in ("ALNS","GCN-ALNS"):
        folder = "timing" if scale=="large" else "timing_frozen"
        t = load_json(OUT/folder/f"{scale}_{name}.json")
        check = t["final_verify_s"]
        if scale=="large":
            base = (t["schedule_s"]-t["gcn_s"])*800/t["iterations"]+t["gcn_s"]
            seconds = base + (1+800*ratio)*check
        else:
            seconds = t["schedule_s"]+check
        times.append(seconds/3600)
        checks.append(check/3600)
    return *times, sum(checks)/2


def estimate(ratio, repeats):
    a,g,v = costs("small",ratio)
    hours = {"teacher":216*a, "train_selection_allowance":12,
             "sensitivity":15*20*3*(a+g), "mapping_sampling_domain_controls":3*15*3*(a+g)}
    for scale,n in [("small",45),("medium",30),("large",15)]:
        a,g,v = costs(scale,ratio)
        r = repeats if scale=="large" else 10
        hours["main_pair_"+scale] = n*r*(a+g)
        # The two evolutionary baselines are provisioned at one ALNS run each.
        hours["other_baselines_"+scale] = n*(2*r*a+10*2*v)
        if scale!="large":
            hours["ablation_"+scale] = n*14*10*g
            hours["loads_"+scale] = 30*(10*(a+g)+3*2*v)
            hours["domain_faults_"+scale] = n*2*3*g
        hours["scaling_"+scale] = 3*(a+g)
        hours["saved_replay_"+scale] = {"small":14400,"medium":5700,"large":450}[scale]*v
    return dict(verification_fraction=ratio,large_repeats=repeats,**hours,
                total_hours=sum(hours.values()),days_14_workers=sum(hours.values())/(14*24))


if __name__=="__main__":
    rows = pd.DataFrame([estimate(f,r) for f in (.1,.3,.6) for r in (3,5)])
    rows.to_csv(OUT/"hours.csv",index=False)
    print(rows[["verification_fraction","large_repeats","main_pair_large","total_hours","days_14_workers"]])
