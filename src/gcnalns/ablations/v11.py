"""Process-local adapters for the seven comparisons. No edits to frozen sources."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gcnalns.algorithms import rc_alns_b as budget
from gcnalns.algorithms.alns import solver
from gcnalns.config import load_config
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import content_hash

MAIN = Path("config/frozen/rc_alns_v11.yaml")
CHANGES = {
    "A1": {"alns.verification_in_loop": False},
    "A2": {"alns.r1": False},
    "A3": {"alns.recovery_penalty_weight": 0},
    "A4": {"alns.recovery_operators": False},
    "A5": {"alns.independent_restarts": False},
    "A6": {"verifier_impl": "v1", "verifier_e1": False},
    "A7": {"alns.m_max": 1},
}


def path(name):
    return MAIN.parent/"ablations_v11"/(name+".yaml")


def check(name):
    expected = deepcopy(load_config(MAIN).data)
    diffs = {}
    for key,value in CHANGES[name].items():
        fields = key.split(".")
        node = expected
        for field in fields[:-1]:
            node = node[field]
        old = node.get(fields[-1])
        if old == value:
            raise ValueError(key)
        diffs[key] = [old,value]
        node[fields[-1]] = value
    cfg = load_config(path(name))
    if content_hash(cfg.data) != content_hash(expected):
        raise ValueError("unexpected ablation delta",name)
    return cfg,diffs


class Start(budget._Start):
    def __init__(self, cfg, seed=0, ablation=None):
        # RCALNS.__init__ rejects variants. Use its underlying ALNS constructor
        # only with the separately validated configuration.
        solver.ALNS.__init__(self,cfg,seed,ablation)


class EstimateStart(Start):
    def _quick_eval(self, instance, sol, factory):
        result = super()._quick_eval(instance,sol,factory)
        self.latest = sol,result[1],result[5]
        return result

    def _full_eval(self, instance, sol, factory):
        if self.phase != "search":
            return super()._full_eval(instance,sol,factory)
        self.clock.read()
        candidate,price,feasible = self.latest
        if candidate is not sol or not feasible:
            raise RuntimeError("estimate gate")
        self.audit["estimate_updates"] += 1
        # ALNS._search reads only .feasible and price here. No observed event.
        return SimpleNamespace(feasible=feasible),price

    def _verify_deployment(self, *args, pool=None):
        if self.phase == "search":
            raise RuntimeError("A1 search verification")
        if self.phase == "end":
            pool = None
        before = self.verification_misses
        result = super()._verify_deployment(*args,pool=pool)
        self.audit[self.phase+"_requests"] += 1
        self.audit[self.phase+"_calls"] += self.verification_misses-before
        if self.phase == "end":
            if getattr(result,"feasibility_only",False):
                raise RuntimeError("partial end verification")
            self.audit["end_feasible"] = bool(result.feasible)
        return result

    def _search(self, instance):
        self.phase = "search"
        self.audit = dict(seed=self.seed,estimate_updates=0,search_calls=0,
                          end_requests=0,end_calls=0,r1_requests=0,r1_calls=0)
        self.traces.append(self.audit)
        out = super()._search(instance)
        self.audit["natural"] = True
        if out.meta["found_feasible"]:
            self.phase = "end"
            result,_ = self._full_eval(instance,out,get_factory(instance,self.cfg))
            out.meta["found_feasible"] = bool(result.feasible)
        self.phase = "r1"
        return out


class Once(budget.RCALNSBudget):
    """Same first start and deadline, without the outer while-loop."""
    def schedule(self,instance):
        current = Start(self.cfg,self.seed)
        self.clock = current.clock = budget.Clock(instance.workflow.num_tasks)
        current.events,current.shared = [],None
        try:
            final = current.schedule(instance)
        except budget.Cutoff:
            final = None
        end,_ = self.clock.read(stop=False)
        self.iterations = current.iterations
        self.hits,self.misses = current.hit_times,current.miss_times
        self.verification_hits,self.verification_misses = current.verification_hits,current.verification_misses
        self.rounds = [budget.Round(1,self.seed,0.,end,self.verification_hits,self.verification_misses,
                                    final,current.events,len(self.iterations))]
        self.cpu,self.runtime = self.clock.finish()
        self.best_round,best = budget.best_at(self.rounds,self.clock.limits[-1])
        self.feasible = best is not None
        return best[3].clone() if best is not None else final


@contextmanager
def variant(cfg,vc):
    traces = []
    with ExitStack() as stack:
        start = Start
        if not cfg.get("alns.verification_in_loop",True):
            start = EstimateStart
            stack.enter_context(patch.object(start,"traces",traces,create=True))
        stack.enter_context(patch.object(budget,"_Start",start))
        if not cfg.get("alns.independent_restarts",True):
            stack.enter_context(patch.object(vc,"RCALNSBudget",Once))
        if not cfg.get("alns.recovery_operators",True):
            for attr,keys in [("DESTROY_OPS",("random","criticality","congested")),
                              ("REPAIR_OPS",("insert","min_cost"))]:
                ops = getattr(solver,attr)
                stack.enter_context(patch.object(solver,attr,{k:ops[k] for k in keys}))
        yield traces
