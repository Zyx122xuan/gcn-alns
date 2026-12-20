"""Side observers only. Python 3.12 on the calibrated Windows development host."""
import os
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import csv, ctypes, gzip, inspect, json, multiprocessing as mp, random, socket, sys, time, traceback
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from gcnalns.algorithms.alns import solver as alns
from gcnalns.algorithms.rc_alns_b import RCALNSBudget, _Start
from gcnalns.core import recovery as rec
from gcnalns.core.schedule_eval import compute_schedule, exec_time
from gcnalns.data.links import get_factory
from gcnalns.config import FROZEN_CONFIG_PATH, load_config
from gcnalns.experiments.budget_panel import CONFIG_SHA, fresh, check
from gcnalns.experiments.run_budget_v2c import CAL, physical_cores, write_csv, write_json
from gcnalns.utils.provenance import content_hash, file_hash, json_safe

D=Path("results/scale_diag_dev")
L=Path("results/large_probe_dev")
M=Path("results/budget_v2c_real_medium_dev")
C=Path("results/real_v1/v5/ccr/inputs.json")
OFFSET=400
cpu=time.process_time_ns
wall=time.perf_counter_ns
kernel=ctypes.WinDLL("kernel32",use_last_error=True)
kernel.GetCurrentThread.restype=ctypes.c_void_p
query=kernel.QueryThreadCycleTime
query.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint64)]
thread=kernel.GetCurrentThread()
counter=ctypes.c_uint64()
ptr=ctypes.byref(counter)


def ticks():
    if not query(thread,ptr):
        raise ctypes.WinError(ctypes.get_last_error())
    return counter.value


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def load(e):
    path=Path(e["path"])
    roots={"large":(L/"inputs",Path("data/instances/large")),
           "medium":(Path("results/real_v1/v5/supplement/real_medium/instances"),),
           "small":(Path("data/protocols/real_v1_gcn3/train/small"),Path("data/protocols/real_v1_gcn3/train"))}
    check(path.stem==e["iid"] and path.resolve().parent in [x.resolve() for x in roots[e["scale"]]],path)
    inst=fresh(dict(e,path=path))
    check(inst.workflow.num_tasks==int(e["tasks"]),path)
    if e["source"]=="real":
        check(inst.meta["role"]=="train" and inst.meta["window"]==int(e["hour"]),path)
    return inst


def panel():
    for p,h in [(L/"panel.csv","f8550ba40aa7fe84ed14a789fb556882a482e3a675384864774eba61c3467e65"),
                (M/"panel.csv","214029d80cf09cdcf9956017723b4d2b1ca49f6b5cb99e71a1e925340a880a04"),
                (C,"2406a64ef299a5150b99f7301122a73ef2d504f85b53c3ac4c45c57335b31436"),
                (FROZEN_CONFIG_PATH,CONFIG_SHA)]:
        check(file_hash(p)==h,p)
    cal=json.loads(CAL.read_bytes())
    check(cal["workers"]==26 and cal["machine"]==content_hash([socket.gethostname(),physical_cores()]),"host")
    groups=defaultdict(list)
    for x in read(M/"panel.csv"):
        groups[x["workflow"],x["sla"]].append(x)
    check(len(groups)==15 and all(len(v)==3 for v in groups.values()),"strata")
    rng=random.Random(2026)
    med=[rng.sample(sorted(groups[k],key=lambda e:e["iid"]),1)[0] for k in sorted(groups)]
    sm=[x for x in json.loads(C.read_bytes())["entries"] if x["group"]=="small" and x["tag"]=="raw"]
    sm=[min((x for x in sm if x["workflow"]==w and x["sla"]=="medium"),key=lambda e:e["iid"])
        for w in sorted({x["workflow"] for x in sm})]
    fields="iid workflow sla load hour tasks nodes path sha".split()
    cases=[dict({k:x[k] for k in fields},source=x.get("source","real"),scale=g,offset=OFFSET)
           for g,rows in [("large",read(L/"panel.csv")),("medium",med),("small",sm)] for x in rows]
    check(len(cases)==26,"selection")
    for e in cases:
        load(e)
    return cases


def archive():
    return {j["iid"]:j for j in map(json.loads,(L/"journal.jsonl").read_text().splitlines())
            if j["method"]=="RC-ALNS-B" and j["offset"]==400}


def dep(sol):
    return content_hash({k:getattr(sol,k) for k in ("placement","mode","order")})


def parts(inst,sol,base,factory,cfg,r):
    bd=alns.compute_cost(inst,sol,base,factory,cfg,recovery_cost=r.recovery_cost)
    first=other=0.
    for i,ks in sol.placement.items():
        for a,k in enumerate(ks):
            val=inst.continuum.nodes[k].cost_coef*exec_time(inst,i,k)*1.
            if a: other+=val
            else: first+=val
    return dict(primary=first,extra_compute=other,**bd.as_dict())


class Observer:
    def __init__(self):
        self.cfg=load_config(FROZEN_CONFIG_PATH)
        self.raw=[]
        self.calls=[]
        self.deploy=[]
        self.events=[]
        self.sim=rec.simulate_fault
        self.inner=next(c for c in self.sim.__code__.co_consts if getattr(c,"co_name",None)=="input_ready")
        lines,start=inspect.getsourcelines(self.sim)
        self.line=next(start+i for i,x in enumerate(lines) if "arrive = max(f_omega" in x)

    def capture(self,code,line):
        if line!=self.line:
            return sys.monitoring.DISABLE
        # At the retransmission expression, record actual locals for each
        # consumer replica. Reconstruct the sum later with an isolated factory.
        x=sys._getframe(1).f_locals
        self.arrivals.append((x["k"],x["kp"],x["f_omega"][x["p"]],x["t_omega"],x["link_rec"],x["arrive"]))

    def start(self,stack):
        m=sys.monitoring
        m.use_tool_id(4,"link-input")
        stack.callback(m.free_tool_id,4)
        m.register_callback(4,m.events.LINE,self.capture)
        stack.callback(m.register_callback,4,m.events.LINE,None)
        m.set_local_events(4,self.inner,m.events.LINE)
        stack.callback(m.set_local_events,4,self.inner,0)
        stack.enter_context(patch.object(rec,"simulate_fault",self.scenario))

    def scenario(self,inst,sol,base,fault,factory,cfg,ablation=None):
        self.arrivals=[]
        c0=cpu()
        t0=ticks()
        end=self.sim(inst,sol,base,fault,factory,cfg,ablation=ablation)
        cyc=ticks()-t0
        raw=cpu()-c0
        self.samples.append((fault,end,cyc,raw,self.arrivals))
        return end

    def verify(self,inst,sol,factory,cfg,base,ablation=None):
        self.samples=[]
        c0,w0=cpu(),wall()
        a=ticks()
        r=rec.verify(inst,sol,factory,cfg,base,ablation=ablation)
        dt=ticks()-a
        dc,dw=cpu()-c0,wall()-w0
        check(len(self.samples)==r.n_faults,"count")
        self.time=dict(cpu_ns=dc,wall_ns=dw,cycles=dt,sim_cycles=sum(x[2] for x in self.samples))
        for f,end,cyc,raw,arr in self.samples:
            check(len(arr)==(len(sol.replicas(f.j)) if f.kind=="link" else 0),"link inputs",f,arr)
            self.raw.append((len(self.calls),f.kind,f.i,f.j,f.k,f.l,end,r.per_fault[f.label()],cyc,raw,arr))
        self.deploy.append((len(self.calls),list(sol.placement.items()),list(sol.mode.items()),list(sol.order.items())))
        return r


def init(q):
    global bus
    bus=q


def run(task):
    e,detail=task
    iid=e["iid"]
    def send(kind,seq,data):
        bus.put((iid,detail,kind,seq,data))
    try:
        inst=load(e)
        o=Observer()
        cfg=o.cfg
        solver=RCALNSBudget(cfg,OFFSET)
        original=alns.ALNS._verify_deployment
        original_eval=_Start._full_eval
        side=get_factory(inst,cfg)
        def request(s,ins,sol,factory,base):
            hits=s.verification_hits
            r=original(s,ins,sol,factory,base)
            hit=s.verification_hits!=hits
            cost=parts(ins,sol,base,side,cfg,r)
            row=dict(seq=len(o.calls),rnd=len(solver.rounds)+1,step=s.event_step,hit=hit,
                     deployment=content_hash(alns.deployment_key(sol)),solution=dep(sol),
                     feasible=bool(r.feasible),r_max=r.r_max,r_eff=r.r_eff,c_base=base.cmax,
                     faults=r.n_faults,**cost)
            if not hit:
                send("faults",len(o.deploy)-1 if detail else sum(not x["hit"] for x in o.calls),
                     [len(r.by_kind[k]) for k in ("task","node","link")])
            send("request",len(o.calls),row)
            if detail:
                est=rec.estimate_rmax(ins,sol,base,side,cfg)
                row=dict(row,estimate=est,estimated_pass=bool(base.cmax<=ins.deadline+1e-9 and
                    est<=r.r_eff+1e-9 and alns.check_protection_policy(ins,sol,s.ablation,s.m_max)),
                    **({} if hit else o.time))
            o.calls.append(row)
            return r
        def observe(s,*args):
            n=len(s.events)
            value=original_eval(s,*args)
            if len(s.events)>n:
                _,_,cost,sol,step=s.events[-1]
                row=dict(rnd=len(solver.rounds)+1,step=step,cost=cost,solution=dep(sol),seq=len(o.calls)-1)
                check(row["solution"]==o.calls[-1]["solution"] and cost.hex()==o.calls[-1]["total"].hex(),"event")
                send("event",len(o.events),row)
                o.events.append(row)
            return value
        with ExitStack() as stack:
            if detail:
                o.start(stack)
                stack.enter_context(patch.object(alns,"verify",o.verify))
            stack.enter_context(patch.object(alns.ALNS,"_verify_deployment",request))
            stack.enter_context(patch.object(_Start,"_full_eval",observe))
            solution=solver.schedule(inst)
        rounds=[dict(k=r.k,seed=r.seed,completed=r.final is not None,iterations=r.iterations,
                     misses=r.misses,hits=r.hits,final=dep(r.final) if r.final else None) for r in solver.rounds]
        check(len(o.calls)==solver.verification_misses+solver.verification_hits,"request count")
        check(len(o.events)==sum(len(r.events) for r in solver.rounds),"event count")
        result=dict(iid=iid,detail=detail,cpu=solver.cpu,wall=solver.runtime,rounds=rounds,events=o.events,
                    feasible=solver.feasible,solution=dep(solution) if solution else None,calls=o.calls)
        if detail:
            check(len(o.deploy)==solver.verification_misses,"misses")
            with gzip.open(D/"raw"/(iid+".json.gz"),"xt",encoding="utf8",compresslevel=3) as f:
                json.dump(dict(deploy=o.deploy,samples=o.raw),f,separators=(",",":"),allow_nan=False)
        write_json(D/("measured" if detail else "reference")/(iid+".json"),result)
        send("done",0,rounds)
    except BaseException:
        send("error",0,traceback.format_exc())


def main():
    cases=panel()
    old=archive()
    check(len(old)==6,"old panel")
    for sub in ("raw","reference","measured"):
        (D/sub).mkdir()
    write_csv(D/"panel.csv",cases)
    tasks=[(e,b) for e in cases if e["scale"]!="small" for b in (False,True)]
    paired=defaultdict(dict)
    done={}
    q=mp.Queue()
    start=time.perf_counter()
    print("prepared",len(tasks),flush=True)
    with mp.Pool(26,initializer=init,initargs=(q,)) as pool:
        jobs=pool.map_async(run,tasks,chunksize=1)
        try:
            while len(done)<len(tasks):
                iid,detail,kind,seq,x=q.get()
                if kind=="error":
                    raise RuntimeError(x)
                if kind=="done":
                    done[iid,detail]=x
                    if iid in old:
                        for r,t in zip(x,old[iid]["rounds"]):
                            check(r["seed"]==t["seed"],"seed",iid)
                    if (iid,not detail) in done:
                        for r,t in zip(x,done[iid,not detail]):
                            if r["completed"] and t["completed"]:
                                check(r==t,"round",iid)
                    print(len(done),iid,detail,round(time.perf_counter()-start,1),flush=True)
                    continue
                if iid in old:
                    a=old[iid]
                    if kind=="faults":
                        prev=[c for c in a["calls"] if c["stage"]=="search"]
                        if seq<len(prev):
                            check(x==[prev[seq][k] for k in ("task","node","link")],"old faults",iid,seq)
                    if kind=="event":
                        prev=[(r["k"],v) for r in a["rounds"] for v in r["events"]]
                        if seq<len(prev):
                            k,v=prev[seq]
                            check((x["rnd"],x["step"],x["cost"].hex())==(k,v["step"],v["cost"].hex()),"old event",iid,seq)
                            req=paired[iid,"request",x["seq"]][detail]
                            for b in a["rows"]:
                                if b["best_round"]==k and b["cost"]==v["cost"]:
                                    check(req["feasible"]==b["feasible"] and x["solution"]==b["solution"]
                                          and all(req[z].hex()==b[z].hex() for z in ["r_max","c_base"]),"old endpoint",iid,seq)
                pair=paired[iid,kind,seq]
                if (not detail) in pair:
                    check(content_hash(x)==content_hash(pair[not detail]),"prefix",iid,kind,seq,x,pair[not detail])
                pair[detail]=x
            jobs.get()
        except BaseException:
            pool.terminate()
            write_json(D/"STOP.json",dict(error=traceback.format_exc()))
            raise
    write_json(D/"execution.json",dict(elapsed=time.perf_counter()-start,workers=26,offset=OFFSET,
        jobs=len(tasks),python=sys.version,script=file_hash(__file__),common={typ:sum(len(x)==2 for
        (_,k,_),x in paired.items() if k==typ) for typ in ["request","event","faults"]}))


if __name__=="__main__":
    main()
