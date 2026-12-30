"""RC-ALNS v3.1 for F4.2. Retain V3 verification, feedback and CPU accounting."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import count
from math import ceil

from ..config import Config
from ..core.model import Instance, Solution
from ..core.schedule_eval import require_utilization
from ..data.links import get_factory
from .alns.operators import _strip
from .rc_alns_b_v12 import round_seed
from .rc_alns_v22 import SEED, _BaHeftRound
from .rc_alns_v3 import RCALNSV3, V3Round
from .replica_groups import POLICIES, reduce_group


@dataclass(frozen=True)
class V31Options:
    """Development defaults, independent of the service tier and the model."""
    group_probability: float = .20
    wide_joint_probability: float = .20
    wide_joint_fraction: float = .50

    def __post_init__(self):
        for probability in (self.group_probability, self.wide_joint_probability):
            if not 0 <= probability <= 1:
                raise ValueError("Move probabilities must be in [0, 1]")
        if not 0 < self.wide_joint_fraction <= 1:
            raise ValueError("The joint fraction must be in (0, 1]")


@dataclass
class _RoundInfo:
    start: str
    warm_from: int | None = None
    group_moves: int = 0
    wide_joint_moves: int = 0
    largest_joint: int = 0
    construction_failed: bool = False


class _GroupChecks:
    """Apply the same post-R1 rule to initialization and search rounds."""

    def _full_eval(self, instance, sol, factory):
        before = len(self.events)
        try:
            return super()._full_eval(instance, sol, factory)
        finally:
            # The inherited journal may append an eligible event and then
            # raise Cutoff at exactly the deadline. Only tag its own clone.
            if len(self.events) > before:
                archived = self.events[-1][3]
                archived.meta.update(found_feasible=True, v31_source=self.stage)

    def _check_cheap(self, instance, sol, stage):
        if any(sol.mode.values()):
            self.clock.read()
            self.stage = stage
            trial = reduce_group(instance, sol, self.cfg)
            self._full_eval(instance, trial, get_factory(instance, self.cfg))

    def _postprocess(self, instance, out):
        self.stage = "r1"
        pruned = super()._postprocess(instance, out)
        self._check_cheap(instance, pruned, "cheap_after_r1")
        # A previous projection may beat even the complete R1 pass.
        return self.events[-1][3].clone()


class _Seed31(_GroupChecks, _BaHeftRound):
    def _search(self, instance):
        self.stage = "ba_heft"
        try:
            original = super()._search(instance)
        except RuntimeError as exc:
            if not str(exc).startswith("no capacity for task "):
                raise
            self.info.construction_failed = True
            self.runtime = 0.
            return Solution(meta={"found_feasible": False})
        self._check_cheap(instance, original, "cheap_before_r1")
        # Always prune the original feasible BA-HEFT placement, even if
        # the projection already won. A failed original cannot enter R1.
        if not original.meta["found_feasible"] and self.events:
            return self.events[-1][3].clone()
        return original


class V31Round(_GroupChecks, V3Round):
    """A group move replaces a destroy/repair pair, never their acceptance test."""

    def __init__(self, cfg, seed, *, v3, options, policy, warm=None, warm_from=None):
        super().__init__(cfg, seed, v3=v3, options=options)
        self.policy = policy
        self.warm = warm
        self.info = _RoundInfo("warm" if warm is not None else "independent", warm_from)
        self.stage = self.info.start

    def _initial_solution(self, *args):
        if self.warm is not None:
            return self.warm.clone()
        return super()._initial_solution(*args)

    def _search(self, instance):
        try:
            return super()._search(instance)
        except RuntimeError as exc:
            if not str(exc).startswith("no capacity for F4 HEFT task "):
                raise
            self.info.construction_failed = True
            self.runtime = 0.
            return Solution(meta={"found_feasible": False})

    def _restart_solution(self, *args):
        self.stage = "restart"
        return super()._restart_solution(*args)

    def _proposal(self, inst, fac, cur, cur_e, names, weights):
        rng = self.rng
        if any(cur.mode.values()) and rng.random() < self.policy.group_probability:
            self._begin_iteration()
            active = [i for i, hosts in cur.placement.items() if len(hosts) == 2]
            size = int(rng.integers(1, len(active) + 1))
            tasks = [int(i) for i in rng.choice(active, size=size, replace=False)]
            policy = POLICIES[int(rng.integers(len(POLICIES)))]
            self.info.group_moves += 1
            self.stage = "group_" + policy
            trial = reduce_group(inst, cur, self.cfg, tasks, policy=policy, rng=rng)
            # No ordinary operators were drawn, so none get a reward.
            return trial, ()
        self.stage = "move"
        return super()._proposal(inst, fac, cur, cur_e, names, weights)

    def _joint(self, inst, cur, cand, removed, repairer):
        # Preserve the chosen destroy operator's targets. Only a joint repair
        # may enlarge its set, with extra tasks drawn without replacement.
        n = inst.workflow.num_tasks
        normal = ceil(n * self.cfg.get("alns.max_removal_frac", .2))
        maximum = ceil(n * self.policy.wide_joint_fraction)
        lower = max(normal, len(removed)) + 1
        self.stage = "joint"
        if lower <= maximum and self.rng.random() < self.policy.wide_joint_probability:
            size = int(self.rng.integers(lower, maximum + 1))
            extra = self.rng.choice(list(cand.placement), size=size-len(removed), replace=False)
            extra = [int(i) for i in extra]
            _strip(cand, extra)
            removed = [*removed, *extra]
            self.stage = "wide_joint"
            self.info.wide_joint_moves += 1
        self.info.largest_joint = max(self.info.largest_joint, len(removed))
        return super()._joint(inst, cur, cand, removed, repairer)


class RCALNSV31(RCALNSV3):
    """An independent F4.2 scheduler. All rounds share the inherited V3 clock."""

    name = "RC-ALNS-v3.1"

    def __init__(self, cfg: Config, seed: int = 0, *, options: V31Options | None = None):
        if (cfg.get("recovery.model") != "f4" or cfg.get("f4.revision") != "4.2"
                or cfg.get("alns.m_max") != 2):
            raise ValueError("RC-ALNS-v3.1 requires F4.2 with m_max=2")
        super().__init__(cfg, cfg, seed)
        self.policy = options or V31Options()

    def _plan(self, instance):
        cfg = self.improver._round_config("hybrid")
        seed = _Seed31(cfg, self.seed, empty_fix=True)
        seed.info = _RoundInfo(SEED)
        self._info = [seed.info]
        yield SEED, seed
        self.switch_cpu, _ = self.clock.read(stop=False)
        incumbent, source = (seed.events[-1], 0) if seed.events else (None, None)
        for j in count(1):
            use_warm = j % 2 == 1 and incumbent is not None
            cur = V31Round(
                cfg, round_seed(instance.iid, self.seed, j),
                v3=self.v3, options=self.finder.options, policy=self.policy,
                warm=incumbent[3] if use_warm else None,
                warm_from=source if use_warm else None,
            )
            self._info.append(cur.info)
            yield "search", cur
            if cur.info.construction_failed and incumbent is None:
                # Both deterministic constructors failed. Repeating the
                # same independent start cannot yield a different layout.
                return
            if cur.events and (incumbent is None or cur.events[-1][2] < incumbent[2]):
                incumbent, source = cur.events[-1], j

    def schedule(self, instance: Instance) -> Solution:
        require_utilization(instance, self.cfg)
        result = super().schedule(instance)
        if result is None:
            result = Solution()
        # Report actual improvements over the best prior round. Replaying a
        # warm start is a local event, never an improvement by itself.
        rows = []
        best = first = None
        offset = 0
        limit = self.clock.limits[-1]
        for j, (record, info) in enumerate(zip(self.rounds, self._info)):
            event = record.at(limit)
            cost = event[2] if event else None
            improved = cost is not None and best is not None and cost < best
            end = offset + record.iterations
            completed = sum(t <= limit for t in self.iterations[offset:end])
            offset = end
            rows.append(dict(number=j, **asdict(info), cost=cost,
                             source=event[3].meta["v31_source"] if event else None,
                             improved=improved, iterations=completed,
                             completed=record.final is not None and record.end <= limit))
            if cost is not None and first is None:
                first, best = j, cost
            elif improved:
                best = cost
        result.meta["found_feasible"] = self.feasible
        result.meta["v31"] = dict(
            policy=asdict(self.policy), budget_cpu_s=limit, cpu_s=self.cpu,
            seed_cost=rows[0]["cost"], cost=best, first_feasible_round=first, rounds=rows,
            winning_round=self.best_round-1 if self.best_round is not None else None,
            search_iterations=sum(row["iterations"] for row in rows[1:]),
            search_improvements=sum(row["improved"] for row in rows[1:]),
        )
        return result
