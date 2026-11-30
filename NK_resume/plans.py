"""Canonical execution plans for NK_resume.

There are two separate layers:

- `ResumePlan.kind` describes the surrogate/NK interaction form
  (`finalonly` or `alternating`).
- `NKWorkPlan` describes how one solver correction stage runs internally
  (`fixed` or `adaptive`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
import math
from typing import Any, Iterable

from .exceptions import ContractError


RUNTIME_WORK_OVERRIDE_SCHEMA = "runtime_work_override_v1"


class PlanKind(str, Enum):
    """Surrogate-to-NK interaction form."""

    FINALONLY = "finalonly"
    ALTERNATING = "alternating"


class PredictorKind(str, Enum):
    DIRECT = "direct"
    FSB = "fsb"


class SolverPreset(str, Enum):
    """Low-level ADflow option bundles kept for manifest compatibility."""

    NONE = "none"
    NK = "nk"
    ANK = "ank"
    PROD = "prod"
    PSEUDO = "pseudo"


class ResumeMode(str, Enum):
    """User-facing terminal-resume algorithms."""

    ANK_NK = "ank_nk"
    REPEATED_NK = "repeated_nk"


class CyclePolicy(str, Enum):
    """Solver work policy inside one correction stage."""

    FIXED = "fixed"
    ADAPTIVE = "adaptive"


def _positive_int_tuple(values: Iterable[int], *, name: str) -> tuple[int, ...]:
    out = tuple(int(v) for v in values)
    if not out:
        raise ContractError(f"{name} must not be empty")
    if any(v <= 0 for v in out):
        raise ContractError(f"{name} values must be positive")
    return out


@dataclass(frozen=True)
class AdaptiveSchedule:
    """Monotone cumulative-cycle schedule for one solver stage."""

    cumulative_cycles: tuple[int, ...]
    thresholds: tuple[float, ...] = ()
    name: str = "adaptive"

    def __post_init__(self) -> None:
        cycles = _positive_int_tuple(self.cumulative_cycles, name="cumulative_cycles")
        if tuple(sorted(cycles)) != cycles or len(set(cycles)) != len(cycles):
            raise ContractError("AdaptiveSchedule.cumulative_cycles must be strictly increasing")
        thresholds = tuple(float(v) for v in self.thresholds)
        if not thresholds:
            thresholds = tuple(0.0 for _ in cycles)
        if len(thresholds) == 1 and len(cycles) > 1:
            thresholds = thresholds * len(cycles)
        if len(thresholds) != len(cycles):
            raise ContractError("AdaptiveSchedule.thresholds length must match cumulative_cycles")
        object.__setattr__(self, "cumulative_cycles", cycles)
        object.__setattr__(self, "thresholds", thresholds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cumulative_cycles": list(self.cumulative_cycles),
            "thresholds": list(self.thresholds),
        }


@dataclass(frozen=True)
class NKWorkPlan:
    """How one NK/ADflow correction stage should execute."""

    cycle_policy: CyclePolicy
    solver_preset: SolverPreset = SolverPreset.NK
    fixed_cycles: int = 0
    adaptive_schedule: AdaptiveSchedule | None = None
    time_limit_s: float | None = None
    nk_switch_tolerance: float = 1.0e-4
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        policy = CyclePolicy(self.cycle_policy)
        solver = SolverPreset(self.solver_preset)
        object.__setattr__(self, "cycle_policy", policy)
        object.__setattr__(self, "solver_preset", solver)
        object.__setattr__(self, "fixed_cycles", int(self.fixed_cycles))
        object.__setattr__(
            self,
            "time_limit_s",
            None if self.time_limit_s is None else float(self.time_limit_s),
        )
        object.__setattr__(
            self,
            "nk_switch_tolerance",
            float(self.nk_switch_tolerance),
        )
        object.__setattr__(self, "metadata", {str(k): v for k, v in dict(self.metadata).items()})

        if policy == CyclePolicy.FIXED:
            if self.fixed_cycles <= 0:
                raise ContractError("fixed NK work requires fixed_cycles > 0")
            if self.adaptive_schedule is not None:
                raise ContractError("fixed NK work cannot also define an adaptive schedule")
        elif policy == CyclePolicy.ADAPTIVE:
            if self.adaptive_schedule is None:
                raise ContractError("adaptive NK work requires an AdaptiveSchedule")
            if self.fixed_cycles:
                raise ContractError("adaptive NK work cannot also define fixed cycles")
        if self.time_limit_s is not None and self.time_limit_s <= 0.0:
            raise ContractError("NKWorkPlan.time_limit_s must be positive when set")
        if self.nk_switch_tolerance <= 0.0:
            raise ContractError("NKWorkPlan.nk_switch_tolerance must be positive")

    @classmethod
    def fixed(
        cls,
        cycles: int,
        *,
        solver_preset: SolverPreset | str = SolverPreset.NK,
    ) -> "NKWorkPlan":
        return cls(
            cycle_policy=CyclePolicy.FIXED,
            solver_preset=SolverPreset(solver_preset),
            fixed_cycles=int(cycles),
        )

    @classmethod
    def ank_nk(
        cls,
        max_work: int = 2000,
        *,
        time_limit_s: float = 10.0,
        nk_switch_tolerance: float = 1.0e-4,
    ) -> "NKWorkPlan":
        """Run one uninterrupted production ANK-to-NK solver call."""

        return cls(
            cycle_policy=CyclePolicy.FIXED,
            solver_preset=SolverPreset.PROD,
            fixed_cycles=int(max_work),
            time_limit_s=float(time_limit_s),
            nk_switch_tolerance=float(nk_switch_tolerance),
            metadata={"resume_mode": ResumeMode.ANK_NK.value},
        )

    @classmethod
    def repeated_nk(
        cls,
        cumulative_calls: Iterable[int] = (6, 8, 10),
        *,
        threshold: float = 1.0e-8,
        name: str = "repeated_nk",
    ) -> "NKWorkPlan":
        """Run the legacy repeated Direct-NK controller explicitly."""

        cycle_tuple = _positive_int_tuple(cumulative_calls, name="cumulative_calls")
        return cls(
            cycle_policy=CyclePolicy.ADAPTIVE,
            solver_preset=SolverPreset.NK,
            adaptive_schedule=AdaptiveSchedule(
                cumulative_cycles=cycle_tuple,
                thresholds=tuple(float(threshold) for _ in cycle_tuple),
                name=name,
            ),
            metadata={"resume_mode": ResumeMode.REPEATED_NK.value},
        )

    @property
    def resume_mode(self) -> ResumeMode | None:
        """Return the public algorithm name for terminal resume presets."""

        if self.solver_preset == SolverPreset.PROD:
            return ResumeMode.ANK_NK
        if self.solver_preset == SolverPreset.NK:
            return ResumeMode.REPEATED_NK
        return None

    @property
    def max_work(self) -> int | None:
        """Return the one-call work ceiling for the ANK-to-NK mode."""

        if self.resume_mode == ResumeMode.ANK_NK:
            return int(self.fixed_cycles)
        return None

    @classmethod
    def adaptive(
        cls,
        cycles: Iterable[int],
        *,
        threshold: float = 1.0e-8,
        name: str = "adaptive",
        solver_preset: SolverPreset | str = SolverPreset.NK,
    ) -> "NKWorkPlan":
        cycle_tuple = _positive_int_tuple(cycles, name="cycles")
        return cls(
            cycle_policy=CyclePolicy.ADAPTIVE,
            solver_preset=SolverPreset(solver_preset),
            adaptive_schedule=AdaptiveSchedule(
                cumulative_cycles=cycle_tuple,
                thresholds=tuple(float(threshold) for _ in cycle_tuple),
                name=name,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "solver_preset": self.solver_preset.value,
            "resume_mode": None if self.resume_mode is None else self.resume_mode.value,
            "cycle_policy": self.cycle_policy.value,
            "fixed_cycles": self.fixed_cycles,
            "time_limit_s": self.time_limit_s,
            "nk_switch_tolerance": self.nk_switch_tolerance,
            "metadata": dict(self.metadata),
        }
        if self.adaptive_schedule is not None:
            payload["adaptive"] = self.adaptive_schedule.to_dict()
        return payload


@dataclass(frozen=True)
class StagePlan:
    """One interaction stage, such as `denoise` or `final`."""

    name: str
    work: NKWorkPlan
    source_state: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        name = str(self.name).strip().lower()
        if not name:
            raise ContractError("StagePlan.name is required")
        object.__setattr__(self, "name", name)
        source_state = str(self.source_state or name).strip().lower()
        object.__setattr__(self, "source_state", source_state)
        object.__setattr__(self, "metadata", {str(k): v for k, v in dict(self.metadata).items()})

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_state": self.source_state,
            "work": self.work.to_dict(),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ResumePlan:
    """High-level plan consumed by export/replay backends."""

    kind: PlanKind
    predictor_kind: PredictorKind
    stages: tuple[StagePlan, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        kind = PlanKind(self.kind)
        predictor_kind = PredictorKind(self.predictor_kind)
        stages = tuple(self.stages)
        if not stages:
            raise ContractError("ResumePlan requires at least one stage")
        names = [stage.name for stage in stages]
        if len(set(names)) != len(names):
            raise ContractError(f"ResumePlan stage names must be unique: {names}")
        if kind == PlanKind.FINALONLY and names != ["final"]:
            raise ContractError("finalonly plan must contain exactly one `final` stage")
        if kind == PlanKind.ALTERNATING:
            if predictor_kind != PredictorKind.FSB:
                raise ContractError("alternating plan is only valid for FSB predictors")
            if "final" not in names or len(stages) < 2:
                raise ContractError(
                    "alternating plan must contain a transition stage and final"
                )
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "predictor_kind", predictor_kind)
        object.__setattr__(self, "stages", stages)
        object.__setattr__(self, "metadata", {str(k): v for k, v in dict(self.metadata).items()})

    @property
    def final_stage(self) -> StagePlan:
        for stage in self.stages:
            if stage.name == "final":
                return stage
        raise ContractError("ResumePlan has no final stage")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "predictor_kind": self.predictor_kind.value,
            "stages": [stage.to_dict() for stage in self.stages],
            "metadata": dict(self.metadata),
        }


def plan_with_runtime_work_override(
    plan: ResumePlan,
    *,
    state_name: str,
    job_metadata: Mapping[str, Any],
) -> ResumePlan:
    """Apply one explicit per-job solver time limit from manifest metadata."""

    payload = job_metadata.get("runtime_work_override")
    if payload is None:
        return plan
    if not isinstance(payload, Mapping):
        raise ContractError("runtime_work_override must be an object")
    if str(payload.get("schema_version") or "") != RUNTIME_WORK_OVERRIDE_SCHEMA:
        raise ContractError(
            "runtime_work_override.schema_version must be "
            f"{RUNTIME_WORK_OVERRIDE_SCHEMA!r}"
        )
    requested_state = str(state_name).strip().lower()
    override_state = str(payload.get("stage_name") or "").strip().lower()
    if override_state != requested_state:
        raise ContractError(
            "runtime_work_override.stage_name does not match the manifest job: "
            f"{override_state!r} != {requested_state!r}"
        )
    time_limit_s = float(payload.get("time_limit_s"))
    if not math.isfinite(time_limit_s) or time_limit_s <= 0.0:
        raise ContractError(
            "runtime_work_override.time_limit_s must be finite and positive"
        )

    found = False
    stages: list[StagePlan] = []
    for stage in plan.stages:
        if stage.name == requested_state:
            stages.append(
                replace(stage, work=replace(stage.work, time_limit_s=time_limit_s))
            )
            found = True
        else:
            stages.append(stage)
    if not found:
        raise ContractError(
            f"runtime_work_override targets unknown plan stage {requested_state!r}"
        )
    return replace(plan, stages=tuple(stages))


def finalonly_plan(
    predictor_kind: PredictorKind | str,
    *,
    work: NKWorkPlan | None = None,
    fixed_cycles: int | None = None,
    adaptive_cycles: Iterable[int] = (6, 8, 10),
    adaptive_threshold: float = 1.0e-8,
    solver_preset: SolverPreset | str | None = None,
    max_work: int = 2000,
    time_limit_s: float = 10.0,
    nk_switch_tolerance: float = 1.0e-4,
) -> ResumePlan:
    if work is None:
        if fixed_cycles is not None:
            work = NKWorkPlan.fixed(
                fixed_cycles,
                solver_preset=SolverPreset.NK if solver_preset is None else solver_preset,
            )
        elif solver_preset is None or SolverPreset(solver_preset) == SolverPreset.PROD:
            work = NKWorkPlan.ank_nk(
                max_work=max_work,
                time_limit_s=time_limit_s,
                nk_switch_tolerance=nk_switch_tolerance,
            )
        else:
            work = NKWorkPlan.adaptive(
                adaptive_cycles,
                threshold=adaptive_threshold,
                name="finalonly",
                solver_preset=solver_preset,
            )
    return ResumePlan(
        kind=PlanKind.FINALONLY,
        predictor_kind=PredictorKind(predictor_kind),
        stages=(StagePlan(name="final", source_state="final", work=work),),
    )


def alternating_plan(
    *,
    transition_work: NKWorkPlan | None = None,
    final_work: NKWorkPlan | None = None,
    transition_cycles: Iterable[int] = (2, 4, 6),
    final_cycles: Iterable[int] = (4, 6, 8, 10, 12),
    transition_threshold: float = 1.0e-4,
    final_threshold: float = 1.0e-8,
) -> ResumePlan:
    if transition_work is None:
        transition_work = NKWorkPlan.adaptive(
            transition_cycles,
            threshold=transition_threshold,
            name="alternating_transition",
        )
    if final_work is None:
        final_work = NKWorkPlan.adaptive(
            final_cycles,
            threshold=final_threshold,
            name="alternating_final",
        )
    return ResumePlan(
        kind=PlanKind.ALTERNATING,
        predictor_kind=PredictorKind.FSB,
        stages=(
            StagePlan(name="denoise", source_state="denoise", work=transition_work),
            StagePlan(name="final", source_state="final", work=final_work),
        ),
    )


def _mapping(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{name} must be an object")
    return {str(k): v for k, v in value.items()}


def adaptive_schedule_from_dict(payload: dict[str, Any]) -> AdaptiveSchedule:
    """Reconstruct an AdaptiveSchedule from a clean plan payload."""

    data = _mapping(payload, name="adaptive")
    return AdaptiveSchedule(
        cumulative_cycles=tuple(data.get("cumulative_cycles") or ()),
        thresholds=tuple(data.get("thresholds") or ()),
        name=str(data.get("name") or "adaptive"),
    )


def nk_work_plan_from_dict(payload: dict[str, Any]) -> NKWorkPlan:
    """Reconstruct an NKWorkPlan from a clean plan payload."""

    data = _mapping(payload, name="work")
    policy = CyclePolicy(str(data.get("cycle_policy") or ""))
    adaptive = data.get("adaptive")
    work = NKWorkPlan(
        cycle_policy=policy,
        solver_preset=SolverPreset(str(data.get("solver_preset") or SolverPreset.NK.value)),
        fixed_cycles=int(data.get("fixed_cycles") or 0),
        adaptive_schedule=adaptive_schedule_from_dict(adaptive)
        if isinstance(adaptive, dict)
        else None,
        time_limit_s=data.get("time_limit_s"),
        nk_switch_tolerance=float(data.get("nk_switch_tolerance", 1.0e-4)),
        metadata=dict(data.get("metadata") or {}),
    )
    serialized_mode = data.get("resume_mode")
    if serialized_mode is not None and work.resume_mode != ResumeMode(str(serialized_mode)):
        raise ContractError(
            "work.resume_mode does not match its low-level solver_preset/cycle_policy"
        )
    return work


def stage_plan_from_dict(payload: dict[str, Any]) -> StagePlan:
    """Reconstruct a StagePlan from a clean plan payload."""

    data = _mapping(payload, name="stage")
    return StagePlan(
        name=str(data.get("name") or ""),
        source_state=str(data.get("source_state") or ""),
        work=nk_work_plan_from_dict(_mapping(data.get("work"), name="stage.work")),
        metadata=dict(data.get("metadata") or {}),
    )


def resume_plan_from_dict(payload: dict[str, Any]) -> ResumePlan:
    """Reconstruct a ResumePlan from its clean dictionary form."""

    data = _mapping(payload, name="plan")
    stages = data.get("stages")
    if not isinstance(stages, list):
        raise ContractError("plan.stages must be a list")
    return ResumePlan(
        kind=PlanKind(str(data.get("kind") or "")),
        predictor_kind=PredictorKind(str(data.get("predictor_kind") or "")),
        stages=tuple(stage_plan_from_dict(stage) for stage in stages),
        metadata=dict(data.get("metadata") or {}),
    )
