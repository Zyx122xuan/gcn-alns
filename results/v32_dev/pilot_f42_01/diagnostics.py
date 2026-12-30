"""Read-only checks of specific archived decisions. No proposed moves or solving."""
from offline_audit import (HERE, ROOT, Solution, manifest, read, load_instance, get_factory,
                           load_f42_config, compute_cost, compute_schedule, verify_f4, content_hash)
from gcnalns.core.fault_set import Fault
from gcnalns.core.schedule_eval import exec_time
from gcnalns.core.recovery_f4 import Replay
from gcnalns.algorithms.v32_profile import RecoveryProfile
import json

cfg = load_f42_config()
plan = manifest(cfg)
data = {}

def rebuild(obj):
    return Solution(**{k:{int(i):v for i,v in pairs.items()} for k,pairs in obj.items()})

for iid,desc in plan["inputs"].items():
    focus = desc["family"]=="SIPHT" and desc["size"]=="small"
    if not focus and not (desc["family"]=="LIGO" and desc["n"]==100):
        continue
    d = data[iid] = {}
    inst=load_instance(ROOT / desc["path"],cfg)
    profile=RecoveryProfile(inst,cfg)
    fac=get_factory(inst,cfg)
    d["mandatory"]=sorted(profile.mandatory)
    if focus:
        d["targets25"]=profile.recovery[25]
    for idx,j in enumerate(plan["jobs"]):
        k=j["method"]
        if j["iid"]!=iid or k not in ("v3","v31","v32","lfsearch"):
            continue
        row,=read(HERE/"raw"/f"{idx:03d}.json")
        q=d[k]={}
        s=rebuild(row["solution"])
        q["forbidden_singles"]=list(profile.forbidden(s))
        if row["final"]["feasible"]:
            assert not q["forbidden_singles"]
        if not focus:
            continue
        q["backup_tasks"]=sorted(int(i) for i,v in s.mode.items() if v)
        q["D_slack"]=inst.deadline-row["final"]["cmax"]
        q["W_slack"]=inst.recovery_window-row["final"]["delay"]
        q["key_costs"]={i:sum(inst.continuum.nodes[u].cost_coef*exec_time(inst,i,u)
                              for u in s.placement[i]) for i in (18,21,22,25)}
        q["key_hosts"]={i:s.placement[i] for i in (18,21,22,25)}
        if not s.mode[25]:
            base=compute_schedule(inst,s,fac,cfg)
            host,=s.placement[25]
            trace={}
            out=Replay(inst,s,base,cfg).at(Fault("task",i=25,k=host),
                                           base.finish[25,host],False,trace=trace)
            q["retry25"]={"host":trace["recovered"][25],"delay":out.task_delay,"end":out.end}
        e=next((e for e in row["log"] if e["backups"]==1),None)
        if e:
            obj=row["event_placements"][e["layout"]]
            assert content_hash(obj)==e["layout"]
            ss=rebuild(obj)
            check=verify_f4(inst,ss,fac,cfg,fast=False)
            assert check.feasible
            price=compute_cost(inst,ss,compute_schedule(inst,ss,fac,cfg),fac,cfg).total
            assert price==e["cost"]
            q["first_single_protected"]={**e,"tasks":[i for i,v in ss.mode.items() if v]}
        else:
            q["first_single_protected"]=None
(HERE/"diagnostics.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
print("checked",list(data))
