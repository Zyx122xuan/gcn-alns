"""Reconstruct only sampled development outputs. Never replay timed panels."""
from regress import *
from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms import ra_repair as repair
from gcnalns.algorithms.rc_alns_b import _Start, round_seed
from gcnalns.algorithms.registry import get_scheduler
from gcnalns.experiments import budget_panel as bp
from gcnalns.experiments.run_budget_v2c import BASE, DEST, OLD, RC, EXACT
from gcnalns.reproductions.ra_moma_exact import RAMOMAExact
import random


def cases():
    by_id={r["iid"]:r for r in bp.panel()}
    for r in read(DEST/"panel.csv"):
        path=Path(r["path"])
        check(path.resolve().parent==(BASE/"instances").resolve() and path.stem==r["iid"]
              and r["iid"].startswith("dev100_") and file_hash(path)==r["sha"]
              and json.loads(path.read_bytes())["meta"]["role"]=="train",path)
        by_id[r["iid"]]=dict(r,path=path,n=int(r["tasks"]))
    check(len(by_id)==240,"case count")
    return by_id


def sample():
    inputs=cases()
    groups=defaultdict(list)
    for panel,path in (("v2b",OLD/"combined.csv"),("v2c",DEST/"runs.csv")):
        for line,r in enumerate(read(path),2):
            if r["solution"]:
                check(inputs[r["iid"]]["sha"]==r["sha"],r["iid"])
                groups[r["method"]].append(dict(r,panel=panel,line=line))
    rng=random.Random(2026)
    jobs=[]
    for m,rows in sorted(groups.items()):
        selected=rng.sample(rows,200) if len(rows)>=200 else rng.choices(rows,k=200)
        for draw,r in enumerate(selected):
            jobs.append((inputs[r["iid"]],r,draw))
    check(len(groups)==32,len(groups))
    return sorted(jobs,key=lambda x:-(float(x[1]["cpu"])+float(x[1].get("ra_cpu") or 0)))


class EndPrefix(Exception):
    pass


class Unlimited:
    start=0.
    limits=[float("inf")]
    def read(self,**kw):
        return 0.,0.


def rc_solution(inst,r,conf):
    # A strict improvement price identifies exactly one event within this start.
    seed=round_seed(inst.iid,int(r["offset"]),int(r["best_round"]))
    class Prefix(_Start):
        def _full_eval(self,*args):
            value=super()._full_eval(*args)
            if self.events and self.events[-1][2].hex()==float(r["cost"]).hex():
                raise EndPrefix
            return value
    s=Prefix(conf,seed)
    s.events,s.shared,s.clock=[],None,Unlimited()
    try:
        s.schedule(inst)
    except EndPrefix:
        return s.events[-1][3]
    raise ValueError("missing improvement",r)


def evolution(inst,r,conf,method,seed):
    gen=int(r["generation"])
    candidates={}
    def decode(genes):
        sol=s._decode(inst,*genes) if method=="Standard-GA" else s._decode(*genes)
        sol.order=topo_node_order(inst,sol,conf)
        return sol

    class InitPrefix(RAMOMAExact):
        prefix=(None,float("inf"),False,0)
        def _eval(self,ind):
            ev=super()._eval(ind)
            self.prefix=self._pick_incumbent([ind],[ev],0,*self.prefix)
            if self.prefix[0] is not None:
                sol=decode(self.prefix[0])
                candidates[dep(sol)]=sol
            return ev

    def observe(g,genes,best):
        if gen<0:
            raise EndPrefix
        if g==gen:
            check(best==int(r["best_generation"]),"generation",r)
            candidates["winner"]=decode(genes)
            raise EndPrefix

    s=(InitPrefix if gen<0 else get_scheduler(method))(conf,seed=seed)
    try:
        s.schedule(inst,on_generation=observe)
    except EndPrefix:
        # v2b did not save the prefix length. Join the verified initialization
        # incumbents by the recorded deployment digest.
        return candidates[r["solution"] if gen<0 else "winner"]
    raise ValueError("missing generation",r)


def reconstruct(inst,r):
    conf=cfg(1)
    method,plus,suffix=r["method"].partition("+RA")
    seed=int(r["offset"] or 0)
    if method==RC:
        return rc_solution(inst,r,conf)
    if method in (*repair.EVOLUTIONARY,EXACT):
        sol=evolution(inst,r,conf,method,seed)
    else:
        sol=get_scheduler(method)(conf,seed=seed).schedule(inst)
    if not plus:
        return sol
    # The archived count selects a prefix, irrespective of machine CPU speed.
    # Read the exact state immediately following that many accepted promotions.
    target=int(r["ra_accepted"])
    original=repair._promote
    def boundary(*args):
        if len(sys._getframe(1).f_locals["changes"])==target:
            raise EndPrefix
        return original(*args)
    try:
        with patch.object(repair,"_promote",boundary):
            result=repair.ra_repair(inst,sol,conf)
    except EndPrefix as stop:
        state=stop.__traceback__.tb_next.tb_frame.f_locals
        check(len(state["changes"])==target,"repair prefix")
        # A state still entering the promotion loop is infeasible, so R1 is idle.
        check(not state["res"].feasible,inst.iid)
        return state["current"]
    check(result.accepted==target,"repair count",r)
    return repair.after_r1(inst,result,conf)[0] if suffix else result.solution


def one_sample(job):
    case,r,draw=job
    inst=bp.fresh(case)
    tag=(r["panel"],r["line"],r["method"],inst.iid)
    sol=reconstruct(inst,r)
    return [dict(method=r["method"],panel=r["panel"],line=r["line"],draw=draw,
                 **verify_pair(inst,sol,r,tag))]


if __name__=="__main__":
    run("sample",one_sample,sample(),6400)
