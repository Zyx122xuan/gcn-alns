"""Isolated development branch coverage. These calls are not panel observations."""
from results.k_dev.audit import D,read_log,lines,instance,locked,Solution,patch,f,a
from gcnalns.algorithms.alns.insertion import Repairer

v = a.v11


def main():
    cases = {x["iid"]:x for x in locked()[0]}
    row = min((x for x in lines(D/"run/rows.jsonl") if x["group"]=="small" and x["feasible"]
               and x["extra"] and x["method"]=="Criticality-Based Hybrid"),key=lambda x:x["iid"])
    case = cases[row["iid"]]
    inst = instance(case["path"],case["sha"])
    dep = read_log(D/"run",row["index"])["deployments"][row["deployment_id"]]
    sol = Solution(**{k:{int(i):x for i,x in items.items()} for k,items in dep.items()})
    def supplied(self,inst):
        self.event_step = 0
        out = sol.clone()
        out.meta["found_feasible"] = True
        return out
    cfg,_ = v.check("A1")
    with v.variant(cfg,f.vc) as traces,patch.object(v.Start,"_search",supplied):
        start = v.EstimateStart(cfg,200)
        start.clock = f.bp.Clock(inst.workflow.num_tasks)
        start.events,start.hit_times,start.miss_times = [],[],[]
        out = start.schedule(inst)
        stats, = traces
        assert stats["end_requests"]==stats["end_calls"]==1 and stats["end_feasible"]
        assert stats["r1_requests"]>1 and start.r1_stats.attempts>0
        assert f.bp.exact(inst,out,cfg)["cost"]==start.events[-1][2]<=row["cost"]

    cfg,_ = v.check("A4")
    fac = f.get_factory(inst,cfg)
    modes = {}
    with v.variant(cfg,f.vc):
        assert list(v.solver.DESTROY_OPS)==["random","criticality","congested"]
        assert list(v.solver.REPAIR_OPS)==["insert","min_cost"]
        for name,op in v.solver.REPAIR_OPS.items():
            def rebuild(budget):
                new = Solution()
                repairer = Repairer(inst,fac,cfg,budget,None)
                return op(inst,new,list(inst.workflow.tasks),repairer,cfg["alns"]["m_max"])
            active,passive = rebuild(0.),rebuild(float("inf"))
            changed = sum(active.is_active(t) and len(active.placement[t])==2 and
                          not passive.is_active(t) and len(passive.placement[t])==1
                          for t in inst.workflow.tasks)
            assert changed>0
            modes[name] = changed
    result = dict(iid=inst.iid,fixture=row["solution"],a1=stats,attempts=start.r1_stats.attempts,
                  a4_mode_and_replica_changes=modes)
    print(result)
    f.save(D/"controls.json",result)


if __name__=="__main__":
    main()
