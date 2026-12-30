"""Offline check of saved decisions. Does not start a scheduling algorithm."""
from run_pilot import ROOT, dump, versions
from analyze import HERE, PLAN, read
from gcnalns.config import load_f42_config
from gcnalns.data.instance_builder import load_instance, instance_to_dict
from gcnalns.utils.provenance import file_hash, content_hash
from gcnalns.core.model import Solution
from gcnalns.core.cost import compute_cost
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.core.fault_set import build_fault_set
from gcnalns.data.links import get_factory
import json
from collections import Counter


def audit(iid, cfg, records):
    desc = PLAN["inputs"][iid]
    path = ROOT / desc["path"]
    assert file_hash(path) == desc["sha"]
    inst = load_instance(path, cfg)
    fac = get_factory(inst,cfg)
    assert inst.meta["role"] == "train"
    doc = instance_to_dict(inst)
    model = doc["meta"]["f4"]
    fingerprint = content_hash([doc[k] for k in ("nodes","tasks","edges","data")] +
                               [model[k] for k in ("external","resident_mem","output_mb")])
    proofs = []
    for (i,m,seed), row in records.items():
        if i != iid:
            continue
        assert row["sla"] == model["sla"]
        for phase, field in (("final","solution"),("initial","initial_solution")):
            if field not in row:
                continue
            obj = row[field]
            sol = Solution(**{k:{int(t):v for t,v in values.items()} for k,values in obj.items()})
            saved = row[phase]
            assert content_hash(obj)==saved["layout"] and sum(sol.mode.values())==saved["backups"]
            r = verify(inst, sol, fac, cfg, feasibility_only=False)
            assert (r.feasible, r.c_base, r.c_worst, r.r_max, r.events, r.n_faults)==(
                saved["feasible"],float(saved["nominal"]),float(saved["cmax"]),float(saved["delay"]),saved["events"],saved["objects"]), (i,m,phase)
            if not sol.placement:
                assert not r.feasible and row["meta"]["ba_rules"]["status"]=="seed_infeasible"
                proofs.append(dict(method=m,seed=seed,phase=phase,feasible=False,
                                   status="seed_infeasible",D_violations=None,W_violations=None,witnesses={}))
                continue
            base=compute_schedule(inst, sol, fac, cfg)
            if r.feasible:
                assert compute_cost(inst,sol,base,fac,cfg).total == saved["cost"]
            faults={f.label():f for f in build_fault_set(inst,sol,base)}
            vd=Counter(faults[k].kind for k,v in r.per_fault_cmax.items() if v>inst.deadline+1e-9)
            vw=Counter(faults[k].kind for k,v in r.per_fault.items() if v>inst.recovery_window+1.e-9)
            proof=dict(method=m,seed=seed,phase=phase,feasible=r.feasible,
                       D_violations=vd,W_violations=vw,witnesses=r.witnesses)
            if vd and "completion" in r.witnesses:
                f=faults[r.witnesses["completion"]["fault"]]
                if f.kind=="external":
                    senders=[k for (p,j,d),k in base.input_sources.items() if p==f.j]
                    proof["external"] = dict(input_index=f.i,task=f.j,worker=f.l,
                                        size_mb=model["external"][str(f.j)][f.i]["mb"],
                                        downstream_sources=Counter(senders))
            proofs.append(proof)
    return dict(data_hash_excluding_sla=fingerprint, audits=proofs)


if __name__ == "__main__":
    cfg=load_f42_config()
    assert PLAN["code"]==versions() and content_hash(cfg.data)==PLAN["config_hash"]
    records=read()
    result={i:audit(i,cfg,records) for i in PLAN["inputs"]}
    target=PLAN["target"]
    assert len({result[target.replace("tight",t)]["data_hash_excluding_sla"]
                for t in ("tight","medium","loose")})==1
    path=HERE/"audit.json"
    if not path.exists():
        dump(path,result)
    else:
        assert json.loads(path.read_bytes())==json.loads(json.dumps(result))
    print(Counter(x["phase"] for v in result.values() for x in v["audits"]))
