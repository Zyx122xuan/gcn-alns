"""RC-ALNS V3.2. F4.2 search guidance with the original acceptance and journal."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import count

from ..config import Config
from ..core.fault_set import Fault
from ..core.model import Instance, Solution
from ..core.recovery_f4 import EPS, FastReplay
from ..core.verify_v11 import Rejected
from .rc_alns_b_v12 import round_seed
from .rc_alns_v22 import SEED
from .rc_alns_v3 import V3Round
from .rc_alns_v31 import RCALNSV31, V31Options, V31Round, _RoundInfo, _Seed31
from .replica_groups import POLICIES, reduce_group
from .v32_chain import chain_move
from .v32_profile import RecoveryProfile
from .v32_scarcity import scarcity_move


@dataclass(frozen=True)
class V32Options(V31Options):
    scarcity_probability: float = .15
    chain_probability: float = .15

    def __post_init__(self):
        super().__post_init__()
        probs = (self.scarcity_probability, self.chain_probability, self.group_probability)
        if not all(0 <= p <= 1 for p in probs) or sum(probs) > 1:
            raise ValueError("V3.2 move probabilities must be nonnegative and sum to at most 1")


@dataclass
class _Info32(_RoundInfo):
    bound_rejections: int = 0
    protected_repairs: int = 0
    scarcity_attempts: int = 0
    scarcity_moves: int = 0
    chain_attempts: int = 0
    chain_moves: int = 0
    targeted_attempts: int = 0
    delay_hints: int = 0
    deadline_hints: int = 0


class _BoundChecks:
    def _full_eval(self, instance, sol, factory):
        # Covers seed projections and R1 too. A negative certificate must
        # never create a fictitious exact cost, witness or journal event.
        if next(self.profile.forbidden(sol), None) is not None:
            self.clock.read()
            self.info.bound_rejections += 1
            return Rejected(), None
        return super()._full_eval(instance, sol, factory)


class _Seed32(_BoundChecks, _Seed31):
    profile = None

    def _search(self, instance):
        # Inside the first round: preprocessing is timed and Cutoff is caught.
        self.profile = RecoveryProfile(instance, self.cfg)
        self.clock.read()
        return super()._search(instance)


class V32Round(_BoundChecks, V31Round):
    def __init__(self, cfg, seed, *, profile, **kwargs):
        super().__init__(cfg, seed, **kwargs)
        self.profile = profile
        self.info = _Info32(self.info.start, self.info.warm_from)
        self.last_fault = None

    def _protect(self, sol):
        repaired = self.profile.protect(sol)
        if repaired is not None and repaired is not sol:
            self.info.protected_repairs += 1
        return repaired

    def _initial_solution(self, *args):
        sol = super()._initial_solution(*args)
        # A greedy failure can be repaired by subsequent moves. Never
        # confuse this with proof that the instance has no solution.
        return self._protect(sol) or sol

    def _restart_solution(self, *args):
        sol = super()._restart_solution(*args)
        return self._protect(sol) or sol

    def pooled(self, inst, sol, sched, reff, fac):
        violation, key = super().pooled(inst, sol, sched, reff, fac)
        if key is not None and key[0] in ("task", "node"):
            # This reference may be to a rejected proposal. Only its fault
            # and task identity guide a new move on the current deployment.
            self.last_fault = sol, sched, key
        return violation, key

    def _hint(self, failure):
        """Disambiguate D and W once, only for a selected pooled violation."""
        sol, sched, key = failure
        if key[0] == "task":
            fault = Fault("task", i=key[1], k=sol.placement[key[1]][key[2]])
        else:
            fault = Fault("node", k=key[1])
        replay = FastReplay(self.view, sol, sched, self.cfg)
        inst = self.profile.inst
        latest, delay, task = 0., 0., None
        for t, right in replay.screen_grid(fault):
            event = replay.at(fault, t, right)
            latest = max(latest, event.end)
            if event.task_delay > delay:
                delay, task = event.task_delay, event.delay_task
        over_w = delay - inst.recovery_window
        over_d = latest - inst.deadline
        if (over_w > EPS and over_w >= over_d and task is not None
                and self.policy.scarcity_probability and task not in self.profile.mandatory):
            self.info.delay_hints += 1
            return True, task
        if over_d > EPS and self.policy.chain_probability:
            self.info.deadline_hints += 1
            target = fault.i if fault.kind == "task" else max(sched.eff_finish, key=sched.eff_finish.get)
            return False, target
        return None

    def _guided(self, cur, cur_e, scarcity):
        self._begin_iteration()
        p, rng = self.profile, self.rng
        failure, self.last_fault = self.last_fault, None
        hint = self._hint(failure) if failure is not None and rng.random() < .5 else None
        focus = None
        if hint is not None:
            scarcity, focus = hint
            self.info.targeted_attempts += 1
            self.clock.read()
        if scarcity:
            self.stage = "scarcity"
            self.info.scarcity_attempts += 1
            trial = scarcity_move(p, cur, cur_e[2], rng, focus=focus)
            self.info.scarcity_moves += int(trial is not None)
        else:
            self.stage = "chain"
            self.info.chain_attempts += 1
            trial = chain_move(p, cur, cur_e[2], rng, focus=focus)
            self.info.chain_moves += int(trial is not None)
        return trial, ()

    def _group(self, inst, cur, active):
        self._begin_iteration()
        rng = self.rng
        size = int(rng.integers(1, len(active) + 1))
        tasks = [int(i) for i in rng.choice(active, size=size, replace=False)]
        policy = POLICIES[int(rng.integers(len(POLICIES)))]
        self.stage = "group_" + policy
        self.info.group_moves += 1
        trial = reduce_group(inst, cur, self.cfg, tasks, policy=policy, rng=rng)
        # If the chosen copy is the sole recovery host, retain the OTHER
        # one. Its node failure can then still be handled on the fast host.
        swaps = {i: [next(k for k in cur.placement[i] if k != trial.placement[i][0])]
                 for i in tasks if not self.profile.allowed_single(i, trial.placement[i][0])}
        return (self.profile.trial(trial, swaps) if swaps else trial), ()

    def _proposal(self, inst, fac, cur, cur_e, names, weights):
        u = self.rng.random()
        scarcity = self.policy.scarcity_probability
        directed = scarcity + self.policy.chain_probability
        if u < directed:
            return self._guided(cur, cur_e, u < scarcity)
        if u < directed + self.policy.group_probability:
            active = [i for i, ks in cur.placement.items()
                      if len(ks) == 2 and i not in self.profile.mandatory]
            if active:
                return self._group(inst, cur, active)
        # Call the ordinary move once. Dynamic dispatch retains V3.1's
        # widened joint repair without sampling a second group operation.
        trial, picks = V3Round._proposal(self, inst, fac, cur, cur_e, names, weights)
        if trial is None:
            return None, picks
        repaired = self._protect(trial)
        if repaired is None:
            if next(self.profile.forbidden(cur), None) is not None:
                return trial, picks
            self.info.bound_rejections += 1
        return repaired, picks


class RCALNSV32(RCALNSV31):
    """Opt-in successor to V3.1, with its own per-call profile and metadata."""

    name = "RC-ALNS-v3.2"

    def __init__(self, cfg: Config, seed: int = 0, *, options: V32Options | None = None):
        if (cfg.get("recovery.model") != "f4" or cfg.get("f4.revision") != "4.2"
                or cfg.get("alns.m_max") != 2):
            raise ValueError("RC-ALNS-v3.2 requires F4.2 with m_max=2")
        super().__init__(cfg, seed, options=options or V32Options())

    def _plan(self, instance):
        cfg = self.improver._round_config("hybrid")
        seed = self._seed32 = _Seed32(cfg, self.seed, empty_fix=True)
        seed.info = _Info32(SEED)
        self._info = [seed.info]
        yield SEED, seed
        self.switch_cpu, _ = self.clock.read(stop=False)
        incumbent, source = (seed.events[-1], 0) if seed.events else (None, None)
        for j in count(1):
            warm = j % 2 == 1 and incumbent is not None
            cur = V32Round(
                cfg, round_seed(instance.iid, self.seed, j), profile=seed.profile,
                v3=self.v3, options=self.finder.options, policy=self.policy,
                warm=incumbent[3] if warm else None, warm_from=source if warm else None,
            )
            self._info.append(cur.info)
            yield "search", cur
            if cur.info.construction_failed and incumbent is None:
                return
            if cur.events and (incumbent is None or cur.events[-1][2] < incumbent[2]):
                incumbent, source = cur.events[-1], j

    def schedule(self, instance: Instance) -> Solution:
        result = super().schedule(instance)
        # Reuse V3.1's cutoff-aware bookkeeping only. Label this run and its
        # own journal snapshots without changing the preceding scheduler.
        report = result.meta.pop("v31")
        profile = self._seed32.profile
        if profile is not None:
            report["mandatory_tasks"] = sorted(profile.mandatory)
            report["recovery_candidates"] = {i: len(ks) for i, ks in profile.recovery.items()}
        def relabel(sol):
            if sol is not None and "v31_source" in sol.meta:
                sol.meta["v32_source"] = sol.meta.pop("v31_source")

        for record in self.rounds:
            relabel(record.final)
            for _, _, _, snapshot, _ in record.events:
                relabel(snapshot)
        relabel(result)
        result.meta["v32"] = report
        return result
