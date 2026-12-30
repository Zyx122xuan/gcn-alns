"""RA-MOMA-exact with the seeds and operators of the paper (Qin et al., TPDS 2023).

Differences from ra_moma.py, each following the cited part of the paper:
* seeds s2/s4: the backup is placed by earliest finish / lowest cost (Algorithm 1);
* random individuals: alpha and beta drawn uniformly, beta may be "none" (Section IV-B);
* crossover: alpha and beta are exchanged independently (Algorithm 3);
* mutation: alpha and beta are redrawn uniformly (Algorithm 4);
* VM_backup copies several tasks to low-utilisation nodes (Fig. 6d; one to five here);
* no cap on candidate nodes.
Unchanged adaptations: no VM leasing and no execution-order gene, recovery latency instead of
reliability, full-scenario verification. The search is anytime on the common CPU clock and the
cheapest verified deployment under the common cost metric is kept, which favours the baseline.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from ..algorithms.ba_heft import ba_heft
from ..config import Config
from ..core.cost import compute_cost
from ..core.schedule_eval import compute_schedule
from ..experiments.budget_panel import Clock, Cutoff
from .ra_moma import NONE
from .ra_moma_exact import RAMOMAExact

UNLIMITED = 1_000_000


class RAMOMAFaithful(RAMOMAExact):
    name = "RA-MOMA-faithful"

    def __init__(self, cfg, seed=0, *, pop_size=150, intensify_size=30):
        data = deepcopy(cfg.data)
        data["reproductions"]["ra_moma"].update(
            pop_size=pop_size, intensify_size=intensify_size, generations=UNLIMITED,
            crossover_rate=0.1, mutation_rate=0.02, max_candidates=UNLIMITED)
        super().__init__(Config(data), seed)

    def _genes(self, sol):
        ix, p = self.node_index, sol.placement
        return (np.array([ix[p[t][0]] for t in self.tasks], dtype=np.int64),
                np.array([ix[p[t][1]] if len(p[t]) > 1 else NONE for t in self.tasks], dtype=np.int64))

    def _init_population(self, n):
        pop = [self._genes(ba_heft(self.instance, self.cfg, backup=b, cheap=c))
               for c in (False, True) for b in (False, True)]
        m = len(self.node_ids)
        while len(pop) < self.pop_size:
            pop.append((self.rng.integers(0, m, n), self.rng.integers(-1, m, n)))
        return pop

    def _crossover(self, pa, pb):
        a, b = [x.copy() for x in pa], [x.copy() for x in pb]
        for j in (0, 1):
            mask = self.rng.random(len(a[j])) < self.cr
            a[j][mask], b[j][mask] = b[j][mask], a[j][mask].copy()
        return tuple(a), tuple(b)

    def _mutate(self, ind):
        for genes in ind:
            mask = self.rng.random(len(genes)) < self.mr
            genes[mask] = self.rng.integers(0, len(self.node_ids), int(mask.sum()))

    def _vm_backup(self, child):
        low = [self.node_index[k] for k in self._low_util_nodes(child)]
        free = [i for i in range(len(self.tasks)) if child[1][i] == NONE]
        if not low or not free:
            return
        count = int(self.rng.integers(1, min(5, len(free))+1))
        for i in self.rng.choice(free, size=count, replace=False):
            domain = self.nodes[self.node_ids[int(child[0][i])]].fault_domain
            choice = [k for k in low if self.nodes[self.node_ids[k]].fault_domain != domain]
            if choice:
                child[1][i] = int(self.rng.choice(choice))

    def _objectives(self, sol):
        self.clock.read()
        sched = compute_schedule(self.instance, sol, self.factory, self.cfg)
        result = self.verifier._verify_deployment(self.instance, sol, self.factory, sched)
        price = lambda **k: compute_cost(self.instance, sol, sched, self.factory, self.cfg, **k).total
        self.evaluations += 1
        if result.feasible:
            cost = price(recovery_cost=result.recovery_cost)
            cpu, wall = self.clock.read(stop=False)
            if cpu <= self.clock.limits[-1] and (not self.events or cost < self.events[-1][2]):
                self.events.append((cpu, wall, cost, sol.clone(), self.evaluations))
        end = result.c_worst if self.cfg.get("recovery.model") == "f4" else sched.cmax
        violation = max(0., end-self.instance.deadline)+max(0., result.r_max-result.r_eff)
        return (sched.cmax, price(), result.r_max), bool(result.feasible), violation, price()

    def schedule(self, instance, *, on_generation=None):
        self.clock, self.events = Clock(instance.workflow.num_tasks), []
        self.evaluations = self.generation = 0

        def count(gen, *_):
            self.generation = gen
        try:
            super().schedule(instance, on_generation=count)
        except Cutoff:
            pass
        self.cpu, self.runtime = self.clock.finish()
        self.feasible = bool(self.events)
        return self.events[-1][3].clone() if self.events else None
