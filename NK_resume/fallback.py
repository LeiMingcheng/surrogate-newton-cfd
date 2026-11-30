"""Deterministic recovery acceptance and surrogate fallback.

The selector uses only information available at deployment time. Reference CFD
errors are deliberately absent from this contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .exceptions import ContractError


RECOVERY_FALLBACK_SCHEMA = "recovery_fallback_v2"


@dataclass(frozen=True)
class RecoveryFallbackPolicy:
    """Frozen endpoint and native-trajectory acceptance limits."""

    maximum_post_over_pre: float = 1.0
    trajectory_override_post_over_pre: float = 0.01
    severe_rebound_ratio: float = 10.0
    maximum_step_rebound_ratio: float = 10.0
    maximum_final_step_rebound_ratio: float = 10.0
    maximum_final_over_best_ratio: float = 10.0
    require_positive_drag: bool = True
    require_nonnegative_viscous_drag: bool = True
    fatal_terminations: tuple[str, ...] = (
        "fatal_solver_failure",
        "solver_failure",
    )

    def __post_init__(self) -> None:
        for name in (
            "maximum_post_over_pre",
            "trajectory_override_post_over_pre",
            "severe_rebound_ratio",
            "maximum_step_rebound_ratio",
            "maximum_final_step_rebound_ratio",
            "maximum_final_over_best_ratio",
        ):
            value = float(getattr(self, name))
            if value <= 0.0:
                raise ContractError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "fatal_terminations",
            tuple(str(value) for value in self.fatal_terminations),
        )


@dataclass(frozen=True)
class RecoveryDecision:
    """One case-level deployed-state decision."""

    accepted: bool
    reason: str
    diagnostics: Mapping[str, Any]

    @property
    def selected_state(self) -> str:
        return "recovery" if self.accepted else "surrogate"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": RECOVERY_FALLBACK_SCHEMA,
            "accepted": self.accepted,
            "reason": self.reason,
            "selected_state": self.selected_state,
            "diagnostics": dict(self.diagnostics),
        }


def _finite_number(value: Any, *, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ContractError(f"{name} must be finite")
    return number


def _force_value(forces: Mapping[str, Any], name: str) -> float:
    for key, value in forces.items():
        if str(key).lower() == name.lower():
            return float(value)
    raise ContractError(f"recovered_forces must contain {name}")


def recovery_decision(
    *,
    surrogate_state: Any,
    recovered_state: Any,
    surrogate_torch_residual: Any,
    recovered_torch_residual: Any,
    native_residual_history: Sequence[Any],
    recovered_forces: Mapping[str, Any],
    termination: str,
    policy: RecoveryFallbackPolicy = RecoveryFallbackPolicy(),
) -> RecoveryDecision:
    """Decide whether to deploy the recovered state or the original surrogate."""

    surrogate = np.asarray(surrogate_state)
    recovered = np.asarray(recovered_state)
    if surrogate.shape != recovered.shape:
        raise ContractError("surrogate_state and recovered_state must have the same shape")

    diagnostics: dict[str, Any] = {"termination": str(termination)}
    if str(termination) in policy.fatal_terminations:
        return RecoveryDecision(False, "fatal_solver_termination", diagnostics)
    if not np.isfinite(recovered).all():
        return RecoveryDecision(False, "nonfinite_recovered_field", diagnostics)
    if recovered.ndim < 3 or recovered.shape[-3] < 4:
        raise ContractError("recovered_state must contain at least rho, u, v and p")
    if np.any(recovered[..., 0, :, :] <= 0.0):
        return RecoveryDecision(False, "nonpositive_density", diagnostics)
    if np.any(recovered[..., 3, :, :] <= 0.0):
        return RecoveryDecision(False, "nonpositive_pressure", diagnostics)

    pre_residual = _finite_number(
        surrogate_torch_residual,
        name="surrogate_torch_residual",
    )
    try:
        post_residual = _finite_number(
            recovered_torch_residual,
            name="recovered_torch_residual",
        )
    except ContractError:
        return RecoveryDecision(False, "nonfinite_recovered_residual", diagnostics)
    if pre_residual <= 0.0 or post_residual < 0.0:
        raise ContractError("Torch residuals must be non-negative and pre must be positive")
    post_over_pre = post_residual / pre_residual
    diagnostics.update(
        {
            "surrogate_torch_residual": pre_residual,
            "recovered_torch_residual": post_residual,
            "post_over_pre": post_over_pre,
            "trajectory_override_post_over_pre": (
                policy.trajectory_override_post_over_pre
            ),
        }
    )
    if post_over_pre >= policy.maximum_post_over_pre:
        return RecoveryDecision(False, "torch_residual_not_improved", diagnostics)
    strong_residual_improvement = (
        post_over_pre <= policy.trajectory_override_post_over_pre
    )
    diagnostics["strong_residual_improvement"] = strong_residual_improvement

    try:
        history = tuple(
            _finite_number(value, name="native_residual_history")
            for value in native_residual_history
        )
    except ContractError:
        return RecoveryDecision(False, "invalid_native_history", diagnostics)
    if len(history) < 2:
        return RecoveryDecision(False, "insufficient_native_history", diagnostics)
    if any(value <= 0.0 for value in history):
        return RecoveryDecision(False, "invalid_native_history", diagnostics)
    rebound_ratios = tuple(
        current / previous for previous, current in zip(history[:-1], history[1:])
    )
    maximum_rebound = max(rebound_ratios)
    final_step_rebound = rebound_ratios[-1]
    final_over_best = history[-1] / min(history)
    diagnostics.update(
        {
            "native_history_count": len(history),
            "native_maximum_rebound_ratio": maximum_rebound,
            "native_final_step_rebound_ratio": final_step_rebound,
            "native_final_over_best_ratio": final_over_best,
        }
    )
    trajectory_rejection_reason: str | None = None
    if maximum_rebound > policy.severe_rebound_ratio:
        trajectory_rejection_reason = "divergent_trajectory_rebound"
    elif maximum_rebound > policy.maximum_step_rebound_ratio:
        trajectory_rejection_reason = "unstable_trajectory_rebound"
    elif final_step_rebound > policy.maximum_final_step_rebound_ratio:
        trajectory_rejection_reason = "unstable_final_step"
    elif final_over_best > policy.maximum_final_over_best_ratio:
        trajectory_rejection_reason = "unstable_final_over_best"
    if trajectory_rejection_reason is not None:
        diagnostics["trajectory_rejection_reason"] = trajectory_rejection_reason
        diagnostics["trajectory_rebound_ignored"] = strong_residual_improvement
        if not strong_residual_improvement:
            return RecoveryDecision(False, trajectory_rejection_reason, diagnostics)

    required_forces = ("CL", "CD", "Cm", "CDp", "CDv")
    try:
        force_values = {
            name: _force_value(recovered_forces, name) for name in required_forces
        }
    except ContractError:
        return RecoveryDecision(False, "missing_recovered_force", diagnostics)
    if not all(math.isfinite(value) for value in force_values.values()):
        return RecoveryDecision(False, "nonfinite_recovered_force", diagnostics)
    diagnostics.update(
        {
            f"recovered_{name.lower()}": value
            for name, value in force_values.items()
        }
    )
    cd = force_values["CD"]
    cdv = force_values["CDv"]
    if policy.require_positive_drag and cd <= 0.0:
        return RecoveryDecision(False, "nonpositive_drag", diagnostics)
    if policy.require_nonnegative_viscous_drag and cdv < 0.0:
        return RecoveryDecision(False, "negative_viscous_drag", diagnostics)

    reason = (
        "recovery_accepted_strong_residual_override"
        if trajectory_rejection_reason is not None
        else "recovery_accepted"
    )
    return RecoveryDecision(True, reason, diagnostics)


def select_recovery_state(**kwargs: Any) -> tuple[Any, RecoveryDecision]:
    """Return the selected state object and its deterministic decision record."""

    decision = recovery_decision(**kwargs)
    selected = kwargs["recovered_state"] if decision.accepted else kwargs["surrogate_state"]
    return selected, decision


__all__ = [
    "RECOVERY_FALLBACK_SCHEMA",
    "RecoveryDecision",
    "RecoveryFallbackPolicy",
    "recovery_decision",
    "select_recovery_state",
]
