"""Single-case ADflow/NK backend for the clean NK_resume contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import importlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable

import h5py
import numpy as np

from ..exceptions import ContractError, NotMigratedError
from ..geometry import cgns_geometry_key, resolve_cgns_ref
from ..metrics import (
    ADFLOW_CMZ_SIGN_CONVENTION,
    STANDARD_MOMENT_REFERENCE,
    STANDARD_MOMENT_SIGN_CONVENTION,
    adflow_cmz_to_standard_cm,
    compute_field_force_coefficients,
    field_metrics,
    force_metrics,
    normalize_force_coefficients,
    residual_metrics,
    trajectory_summary,
)
from ..plans import CyclePolicy, SolverPreset, StagePlan
from .adflow_options import build_adflow_options_for_stage
from .backend import (
    ProjectionRequest,
    ProjectionResult,
    ProjectionStageResult,
    write_projection_result,
)
from .adflow_runtime import ensure_adflow_runtime_on_path
from .state import ADflowStateAdapter


SolverFactory = Callable[..., Any]
AeroProblemFactory = Callable[..., Any]
StateInjector = Callable[..., Mapping[str, Any] | None]
StateExtractor = Callable[..., Any]
ForceCoefficientCalculator = Callable[[Any, Any, Any], Mapping[str, Any]]
ADFLOW_CONVERGENCE_HISTORY_SCHEMA = "adflow_convergence_history_v1"
ADFLOW_EFFECTIVE_OPTIONS_SCHEMA = "adflow_effective_options_v1"


def _default_mpi_comm() -> Any:
    try:
        module = importlib.import_module("mpi4py.MPI")
    except Exception:
        return None
    return getattr(module, "COMM_WORLD", None)


def _comm_rank(comm: Any) -> int:
    getter = getattr(comm, "Get_rank", None)
    if not callable(getter):
        return 0
    return int(getter())


def _comm_size(comm: Any) -> int:
    getter = getattr(comm, "Get_size", None)
    if not callable(getter):
        return 1
    return int(getter())


def _comm_barrier(comm: Any) -> None:
    barrier = getattr(comm, "Barrier", None)
    if callable(barrier):
        barrier()


def _comm_bcast(comm: Any, value: Any, *, root: int = 0) -> Any:
    broadcast = getattr(comm, "bcast", None)
    if callable(broadcast):
        return broadcast(value, root=root)
    return value


def _comm_allgather(comm: Any, value: Any) -> list[Any]:
    gather = getattr(comm, "allgather", None)
    if callable(gather):
        return list(gather(value))
    return [value]


def _metadata(value: Mapping[str, Any] | None) -> dict[str, Any]:
    return {str(k): _jsonable(v) for k, v in dict(value or {}).items()}


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "tolist"):
        try:
            return _jsonable(value.tolist())
        except (TypeError, ValueError):
            pass
    return str(value)


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _required_effective_option_names() -> tuple[str, ...]:
    return (
        "gridFile",
        "outputDirectory",
        "nCycles",
        "L2Convergence",
        "timeLimit",
        "NKSwitchTol",
        "useANKSolver",
        "useNKSolver",
        "useProgressGate",
        "progressGateMinANKUpdates",
        "progressGateMaxStartRatio",
        "progressGateConfirmationANKUpdates",
        "progressGateConfirmationMaxStartRatio",
        "progressGateMaxStepRatio",
        "progressGateMaxBestRatio",
        "progressGateReboundOverrideStartRatio",
        "storeConvHist",
        "monitorVariables",
        "printIterations",
    )


def _options_equal(actual: Any, requested: Any) -> bool:
    actual = _jsonable(actual)
    requested = _jsonable(requested)
    if isinstance(actual, bool) or isinstance(requested, bool):
        return type(actual) is type(requested) and actual == requested
    if isinstance(actual, (int, float)) and isinstance(requested, (int, float)):
        return math.isclose(
            float(actual),
            float(requested),
            rel_tol=1.0e-13,
            abs_tol=1.0e-15,
        )
    if isinstance(actual, list) and isinstance(requested, list):
        return [str(value).lower() for value in actual] == [
            str(value).lower() for value in requested
        ]
    return actual == requested


def _effective_adflow_options(
    solver: Any,
    requested: Mapping[str, Any],
    comm: Any,
) -> dict[str, Any]:
    """Read back the public and low-level settings before a formal solve."""

    public: dict[str, Any] = {}
    mismatches: dict[str, Any] = {}
    for name in _required_effective_option_names():
        try:
            actual = solver.getOption(name)
        except Exception as exc:
            raise ContractError(
                f"Required ADflow option cannot be read back: {name}: {exc}"
            ) from exc
        public[name] = _jsonable(actual)
        if name in requested and not _options_equal(actual, requested[name]):
            mismatches[name] = {
                "requested": _jsonable(requested[name]),
                "effective": _jsonable(actual),
            }
    if mismatches:
        raise ContractError(
            "ADflow public option read-back differs from the requested contract: "
            f"{mismatches}"
        )

    iteration = solver.adflow.inputiteration
    nk_solver = solver.adflow.nksolver
    low_level = {
        "inputiteration.ncycles": int(iteration.ncycles),
        "inputiteration.l2conv": float(iteration.l2conv),
        "inputiteration.timelimit": float(iteration.timelimit),
        "inputiteration.useprogressgate": bool(iteration.useprogressgate),
        "inputiteration.progressgateminankupdates": int(
            iteration.progressgateminankupdates
        ),
        "inputiteration.progressgatemaxstartratio": float(
            iteration.progressgatemaxstartratio
        ),
        "inputiteration.progressgateconfirmationankupdates": int(
            iteration.progressgateconfirmationankupdates
        ),
        "inputiteration.progressgateconfirmationmaxstartratio": float(
            iteration.progressgateconfirmationmaxstartratio
        ),
        "inputiteration.progressgatemaxstepratio": float(
            iteration.progressgatemaxstepratio
        ),
        "inputiteration.progressgatemaxbestratio": float(
            iteration.progressgatemaxbestratio
        ),
        "inputiteration.progressgatereboundoverridestartratio": float(
            iteration.progressgatereboundoverridestartratio
        ),
        "nksolver.nk_switchtol": float(nk_solver.nk_switchtol),
    }
    local = {
        "rank": _comm_rank(comm),
        "public_get_option": public,
        "low_level": low_level,
    }
    per_rank = _comm_allgather(comm, local)
    signatures = {
        json.dumps(
            {
                "public_get_option": row["public_get_option"],
                "low_level": row["low_level"],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        for row in per_rank
    }
    if len(signatures) != 1:
        raise ContractError(
            "MPI ranks disagree on effective ADflow options: "
            f"{_jsonable(per_rank)}"
        )
    return {
        "schema_version": ADFLOW_EFFECTIVE_OPTIONS_SCHEMA,
        "requested": {
            name: _jsonable(requested[name])
            for name in _required_effective_option_names()
            if name in requested
        },
        "mpi_size": _comm_size(comm),
        "per_rank": per_rank,
    }


def _numeric_series(value: Any, *, name: str) -> tuple[float, ...]:
    if value is None:
        return ()
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{name} must be numeric") from exc
    if array.size == 0:
        return ()
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} must contain only finite values")
    return tuple(float(entry) for entry in array)


def _stage_for_request(request: ProjectionRequest) -> StagePlan:
    state_name = request.case.prediction.state_name
    for stage in request.plan.stages:
        if stage.name == state_name:
            return stage
    raise ContractError(f"ProjectionRequest has no stage for state {state_name!r}")


def _cycle_budgets(stage: StagePlan) -> tuple[int, ...]:
    work = stage.work
    if work.cycle_policy == CyclePolicy.FIXED:
        return (int(work.fixed_cycles),)
    if work.cycle_policy == CyclePolicy.ADAPTIVE:
        if work.adaptive_schedule is None:
            raise ContractError("adaptive stage has no schedule")
        return tuple(int(value) for value in work.adaptive_schedule.cumulative_cycles)
    raise ContractError(f"Unsupported cycle policy: {work.cycle_policy}")


def _thresholds(stage: StagePlan) -> tuple[float | None, ...]:
    work = stage.work
    if work.cycle_policy != CyclePolicy.ADAPTIVE or work.adaptive_schedule is None:
        return tuple(None for _ in _cycle_budgets(stage))
    return tuple(float(value) for value in work.adaptive_schedule.thresholds)


def _flow_values(request: ProjectionRequest) -> dict[str, float]:
    values = tuple(request.case.solver_context.flow_conditions)
    mapping = request.case.solver_context.flow_conditions_dict
    if len(values) >= 3:
        mach, alpha, reynolds = values[:3]
    else:
        mach = mapping.get("mach", mapping.get("ma"))
        alpha = mapping.get("alpha", mapping.get("aoa"))
        reynolds = mapping.get("reynolds", mapping.get("re"))
    mach = _finite_float(mach)
    alpha = _finite_float(alpha)
    reynolds = _finite_float(reynolds)
    if mach is None or alpha is None or reynolds is None:
        raise ContractError(
            "ADflow projection requires mach, alpha, and reynolds in SolverContext"
        )
    return {"mach": mach, "alpha": alpha, "reynolds": reynolds}


def _residual_reference_totalr(request: ProjectionRequest) -> float | None:
    reference = request.case.ground_truth.residual_reference
    for key in (
        "reference_totalr0",
        "totalr0",
        "reference_totalr",
        "l2_reference",
        "residual_vector_l2_reference",
    ):
        value = _finite_float(reference.get(key))
        if value is not None and value > 0.0:
            return value
    return None


def _aero_problem_kwargs(request: ProjectionRequest) -> dict[str, Any]:
    flow = _flow_values(request)
    mapping = request.case.solver_context.flow_conditions_dict
    kwargs = {
        "name": request.case.case_id,
        "mach": flow["mach"],
        "alpha": flow["alpha"],
        "T": float(mapping.get("temperature", mapping.get("T", 300.0))),
        "areaRef": float(mapping.get("area_ref", mapping.get("areaRef", 1.0))),
        "chordRef": float(mapping.get("chord_ref", mapping.get("chordRef", 1.0))),
        "xRef": float(
            mapping.get("x_ref", mapping.get("xRef", STANDARD_MOMENT_REFERENCE[0]))
        ),
        "yRef": float(
            mapping.get("y_ref", mapping.get("yRef", STANDARD_MOMENT_REFERENCE[1]))
        ),
        "zRef": float(mapping.get("z_ref", mapping.get("zRef", 0.0))),
        "evalFuncs": ["cl", "cd", "cmz", "cdp", "cdv"],
    }
    if mapping.get("reference_state_mode") == "dataset_unified":
        kwargs["P"] = float(mapping.get("pressure", mapping.get("P", 101325.0)))
    else:
        kwargs["reynolds"] = flow["reynolds"]
        kwargs["reynoldsLength"] = float(mapping.get("reynolds_length", 1.0))
    return kwargs


def _load_default_solver_factory() -> SolverFactory:
    ensure_adflow_runtime_on_path()
    try:
        module = importlib.import_module("adflow")
    except Exception as exc:  # pragma: no cover - depends on external install.
        raise NotMigratedError(
            "ADflow runtime dependency",
            detail="Install/import adflow or pass solver_factory to ADflowBackend.",
        ) from exc
    try:
        return module.ADFLOW
    except AttributeError as exc:  # pragma: no cover - depends on external install.
        raise NotMigratedError(
            "ADflow runtime dependency",
            detail="adflow.ADFLOW is not available.",
        ) from exc


def _load_default_aero_problem_factory() -> AeroProblemFactory:
    ensure_adflow_runtime_on_path()
    try:
        module = importlib.import_module("baseclasses")
    except Exception as exc:  # pragma: no cover - depends on external install.
        raise NotMigratedError(
            "AeroProblem runtime dependency",
            detail="Install/import baseclasses or pass aero_problem_factory.",
        ) from exc
    try:
        return module.AeroProblem
    except AttributeError as exc:  # pragma: no cover - depends on external install.
        raise NotMigratedError(
            "AeroProblem runtime dependency",
            detail="baseclasses.AeroProblem is not available.",
        ) from exc


def _make_solver(factory: SolverFactory, options: Mapping[str, Any], comm: Any) -> Any:
    try:
        return factory(options=dict(options), comm=comm, debug=False)
    except TypeError:
        try:
            return factory(options=dict(options), comm=comm)
        except TypeError:
            return factory(options=dict(options))


def _set_aero_problem(solver: Any, aero_problem: Any) -> None:
    setter = getattr(solver, "setAeroProblem", None)
    if callable(setter):
        try:
            setter(aero_problem, releaseAdjointMemory=True)
        except TypeError:
            setter(aero_problem)


def _call_state_injector(
    injector: StateInjector,
    *,
    solver: Any,
    request: ProjectionRequest,
    aero_problem: Any,
    comm: Any,
) -> dict[str, Any]:
    payload = injector(
        solver=solver,
        case=request.case,
        aero_problem=aero_problem,
        field=request.case.prediction.field,
        comm=comm,
    )
    return _metadata(payload)


def _extract_field(
    extractor: StateExtractor | None,
    *,
    solver: Any,
    request: ProjectionRequest,
    aero_problem: Any,
    comm: Any,
) -> Any | None:
    if extractor is None:
        return None
    return extractor(
        solver=solver,
        case=request.case,
        aero_problem=aero_problem,
        comm=comm,
    )


def _call_solver_once(solver: Any, aero_problem: Any) -> None:
    try:
        solver(aero_problem, writeSolution=False, releaseAdjointMemory=False)
    except TypeError:
        try:
            solver(aero_problem, writeSolution=False, relaseAdjointMemory=False)
        except TypeError:
            solver(aero_problem)


def _clear_root_changed_options(solver: Any) -> None:
    try:
        solver.rootChangedOptions = {}
    except (AttributeError, TypeError):
        solver.__dict__["rootChangedOptions"] = {}
    else:
        solver.__dict__["rootChangedOptions"] = {}
    normalized = getattr(solver, "rootChangedOptions", None)
    if not hasattr(normalized, "items"):
        solver.__dict__["rootChangedOptions"] = {}
        normalized = getattr(solver, "rootChangedOptions", None)
    if not hasattr(normalized, "items"):
        raise ContractError(
            "ADflow solver.rootChangedOptions could not be normalized to a mapping"
        )


def _solver_counters(solver: Any) -> dict[str, Any]:
    iteration = solver.adflow.iteration
    return {
        "itertot": int(iteration.itertot),
        "approx_total_its": float(iteration.approxtotalits),
        "nk_iter": int(getattr(solver.adflow.nksolver, "nk_iter", -1)),
    }


def _history_float(value: Any) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _manifest_job_metadata(request: ProjectionRequest) -> dict[str, Any]:
    manifest_job = request.metadata.get("manifest_job")
    if not isinstance(manifest_job, Mapping):
        return {}
    metadata = manifest_job.get("metadata")
    return dict(metadata) if isinstance(metadata, Mapping) else {}


def _capture_solver_history(request: ProjectionRequest) -> bool:
    return bool(_manifest_job_metadata(request).get("capture_solver_history", False))


def _use_default_uniform_initialization(request: ProjectionRequest) -> bool:
    initialization = str(
        _manifest_job_metadata(request).get("initialization", "surrogate")
    ).strip().lower()
    return initialization == "uniform"


def _convergence_history_payload(solver: Any) -> dict[str, Any]:
    """Return reliable JSON-safe convergence rows without decoding solver type.

    The ADFLOW release used by PIR-DM returns corrupt bytes from
    ``getsolvertypearray``.  Its public ``getConvergenceHistory`` therefore raises
    ``UnicodeDecodeError`` even though the numeric monitor arrays are valid.  Read
    those arrays through the same public-class helpers while explicitly declaring
    unavailable solver-type and solver-data columns.
    """

    comm = getattr(solver, "comm", None)
    if _comm_rank(comm) == 0:
        monitor = solver.adflow.monitor
        convergence = np.asarray(solver._trimHistoryData(monitor.convarray))
        solver_data = np.asarray(solver._trimHistoryData(monitor.solverdataarray))
        raw_names = solver.adflow.utils.getmonitorvariablenames(int(monitor.nmon))
        monitor_names = tuple(solver._convertFortranStringArrayToList(raw_names))
        root_payload = (convergence, solver_data, monitor_names)
    else:
        root_payload = None
    convergence, solver_data, monitor_names = _comm_bcast(
        comm,
        root_payload,
        root=0,
    )

    convergence = np.asarray(convergence)
    solver_data = np.asarray(solver_data)
    if convergence.ndim != 2:
        raise ContractError(
            "Figure recovery convergence-history capture requires a steady ADFLOW "
            f"monitor array; received shape {convergence.shape}"
        )
    if convergence.shape[1] != len(monitor_names):
        raise ContractError(
            "ADflow convergence monitor-name count does not match its numeric "
            f"array: names={len(monitor_names)}, shape={convergence.shape}"
        )
    if solver_data.ndim != 2 or solver_data.shape[0] != convergence.shape[0]:
        raise ContractError(
            "ADflow solver-data and monitor histories have inconsistent shapes: "
            f"solver_data={solver_data.shape}, monitors={convergence.shape}"
        )

    normalized_names = {
        str(name).strip().lower(): index for index, name in enumerate(monitor_names)
    }
    aliases = {
        "total_r": ("totalr",),
        "resrho": ("resrho", "rsdmassrms"),
        "cl": ("cl", "coeflift"),
        "cd": ("cd", "coefdrag"),
        "cmz": ("cmz", "coefmomentz"),
    }
    monitor_columns: dict[str, np.ndarray] = {}
    monitor_sources: dict[str, str] = {}
    for output_name, candidates in aliases.items():
        for candidate in candidates:
            if candidate in normalized_names:
                index = normalized_names[candidate]
                monitor_columns[output_name] = convergence[:, index]
                monitor_sources[output_name] = str(monitor_names[index])
                break
    if "total_r" not in monitor_columns:
        raise ContractError(
            "ADflow convergence monitor array does not contain the required totalR"
        )

    row_count = int(convergence.shape[0])
    solver_data_available = bool(
        solver_data.shape[1] >= 4
        and np.any(np.isfinite(solver_data[:, :4]) & (solver_data[:, :4] != 0.0))
    )

    rows: list[dict[str, Any]] = []
    for index in range(row_count):
        row = {
            "row": index,
            "iter_type": None,
        }
        row.update(
            {
                name: _history_float(values[index])
                for name, values in monitor_columns.items()
            }
        )
        if solver_data_available:
            solver_row = {
                "total_minor_iterations": int(solver_data[index, 0]),
                "cfl": _history_float(solver_data[index, 1]),
                "step": _history_float(solver_data[index, 2]),
                "linear_residual": _history_float(solver_data[index, 3]),
            }
            if solver_data.shape[1] >= 5:
                solver_row["wall_time_sec"] = _history_float(
                    solver_data[index, 4]
                )
            row.update(solver_row)
        rows.append(row)
    return {
        "schema_version": ADFLOW_CONVERGENCE_HISTORY_SCHEMA,
        "source": "adflow_numeric_monitor_arrays",
        "iter_type_source": "unavailable_corrupt_adflow_type_array",
        "solver_data_available": solver_data_available,
        "monitor_sources": monitor_sources,
        "row_count": row_count,
        "rows": rows,
    }


def _progress_gate_payload(solver: Any) -> dict[str, Any]:
    """Return the solver-internal ANK progress-gate decision."""

    module = solver.adflow.inputiteration
    if not bool(module.useprogressgate):
        return {}
    reason_code = int(module.progressgatereason)
    reason_names = {
        0: "not_triggered",
        1: "insufficient_early_contraction",
        2: "single_step_rebound",
        3: "rebound_over_best",
    }
    if reason_code not in reason_names:
        raise ContractError(f"Unknown ADFLOW progress-gate reason: {reason_code}")

    ank_updates = int(module.progressgateankupdates)
    return {
        "schema_version": "adflow_progress_gate_v1",
        "triggered": bool(module.progressgatetriggered),
        "reason_code": reason_code,
        "reason": reason_names[reason_code],
        "ank_updates": ank_updates,
        "start_residual": float(module.progressgatestartresidual),
        "current_residual": float(module.progressgatecurrentresidual),
        "best_residual": float(module.progressgatebestresidual),
        "current_over_start": float(module.progressgatestartratio),
        "current_over_previous": float(module.progressgatestepratio),
        "current_over_best": float(module.progressgatebestratio),
        "rebound_override_start_ratio": float(
            module.progressgatereboundoverridestartratio
        ),
        "confirmation_ank_updates": int(
            module.progressgateconfirmationankupdates
        ),
        "confirmation_max_start_ratio": float(
            module.progressgateconfirmationmaxstartratio
        ),
    }


def _surrogate_adapted_fixed_lift_options(fixed_lift: Any) -> dict[str, Any]:
    """Translate the validated Surrogate-adapted controller to ADFLOW options."""

    return {
        "useInexactNKFixedLift": True,
        "fixedLiftTargetCL": float(fixed_lift.target_cl),
        "fixedLiftCLTol": float(fixed_lift.cl_tolerance),
        "fixedLiftIntermediateNKTol": float(
            fixed_lift.intermediate_nk_tolerance
        ),
        "fixedLiftInitialSlope": float(fixed_lift.cl_alpha_guess),
        "fixedLiftRelaxation": float(fixed_lift.relaxation),
        "fixedLiftMaxDeltaAlpha": float(fixed_lift.delta_alpha),
        "fixedLiftMinAlpha": float(fixed_lift.min_alpha),
        "fixedLiftMaxAlpha": float(fixed_lift.max_alpha),
        "fixedLiftSurrogateMode": True,
        "fixedLiftCaptureTrajectory": True,
        "fixedLiftEarlyUpdateThreshold": float(
            fixed_lift.early_update_threshold
        ),
        "fixedLiftMaxUpdates": int(fixed_lift.max_updates),
        "fixedLiftLargeCorrectionThreshold": float(
            fixed_lift.large_correction_threshold
        ),
        "fixedLiftSmallCorrectionRelaxation": float(
            fixed_lift.small_correction_relaxation
        ),
        "fixedLiftPostUpdateNKSwitchTol": float(
            fixed_lift.post_update_nk_switch_tolerance
        ),
        "fixedLiftMaxSlope": float(fixed_lift.max_slope),
        "infChangeCorrectionType": "rotate",
    }


def _surrogate_adapted_controller_trace(solver: Any) -> dict[str, Any]:
    physics = solver.adflow.inputphysics
    return {
        "current_cl": float(physics.embeddedclcurrent),
        "last_cl_error_target_minus_current": float(
            physics.embeddedcllasterror
        ),
        "current_slope_cl_per_deg": float(physics.embeddedclcurrentslope),
        "last_delta_alpha_deg": float(physics.embeddedcllastdeltaalpha),
        "alpha_update_count": int(physics.embeddedclupdatecount),
        "budget_blocked_update": bool(physics.embeddedclbudgetblocked),
        "last_sample_alpha_deg": float(physics.embeddedcllastsamplealpha),
        "last_sample_cl": float(physics.embeddedcllastsamplecl),
        "frozen": bool(physics.embeddedclfrozen),
    }


def _history_getter_without_solver_type(
    solver: Any,
    *,
    total_time_limit_s: float | None = None,
) -> Callable[..., dict[str, Any]]:
    """Return solveCL history without decoding the unstable solver-type string."""

    solve_start = time.perf_counter()
    previous_capture = solve_start

    def getter(workUnitTime: Any = None) -> dict[str, Any]:
        nonlocal previous_capture
        del workUnitTime
        captured = time.perf_counter()
        flow_call_wall_sec = float(captured - previous_capture)
        elapsed_solve_wall_sec = float(captured - solve_start)
        previous_capture = captured
        next_time_limit_s = None
        if total_time_limit_s is not None:
            next_time_limit_s = max(
                float(total_time_limit_s) - elapsed_solve_wall_sec,
                1.0e-6,
            )
            solver.setOption("timeLimit", next_time_limit_s)
        if _comm_rank(solver.comm) == 0:
            solver_data = solver._trimHistoryData(solver.adflow.monitor.solverdataarray)
            history = {
                "itertot": int(solver.adflow.iteration.itertot),
                "approx_total_its": float(solver.adflow.iteration.approxtotalits),
                "res_norms": np.asarray(solver.getResNorms(), dtype=np.float64),
                "history_rows": int(np.asarray(solver_data).shape[0]),
                "flow_call_wall_sec": flow_call_wall_sec,
                "elapsed_solve_wall_sec": elapsed_solve_wall_sec,
                "next_time_limit_s": next_time_limit_s,
            }
        else:
            history = {}
        return _comm_bcast(solver.comm, history, root=0)

    return getter


def _bounded_native_solve_cl(
    solver: Any,
    aero_problem: Any,
    fixed_lift: Any,
) -> dict[str, Any]:
    """Run full-flow secant updates while keeping every AoA inside the contract."""

    lower = float(fixed_lift.min_alpha)
    upper = float(fixed_lift.max_alpha)
    target_cl = float(fixed_lift.target_cl)
    tolerance = float(fixed_lift.cl_tolerance)
    slope = float(fixed_lift.cl_alpha_guess)
    alpha = float(np.clip(float(aero_problem.alpha), lower, upper))
    previous_alpha: float | None = None
    previous_error: float | None = None
    history: list[dict[str, Any]] = []
    converged = False
    stop_reason = "max_aoa_solves"
    cl = float("nan")
    error = float("nan")
    started = time.perf_counter()

    for _ in range(int(fixed_lift.max_aoa_solves)):
        aero_problem.alpha = alpha
        _call_solver_once(solver, aero_problem)
        history.append(solver.getConvergenceHistory())
        cl = float(solver.getSolution()["cl"])
        error = cl - target_cl
        iteration = solver.adflow.iteration
        residual_ratio = float(iteration.totalrfinal / iteration.totalr0)
        converged = bool(
            abs(error) < tolerance
            and residual_ratio <= float(solver.getOption("L2Convergence"))
        )
        if converged:
            stop_reason = "converged"
            break
        if bool(getattr(aero_problem, "fatalFail", False)):
            stop_reason = "fatal_solver_failure"
            break
        if bool(getattr(aero_problem, "solveFailed", False)):
            stop_reason = "solver_failure"
            break
        if time.perf_counter() - started >= float(fixed_lift.total_time_limit_s):
            stop_reason = "total_time_budget_exhausted"
            break

        if previous_alpha is not None and previous_error is not None:
            alpha_delta = alpha - previous_alpha
            if abs(alpha_delta) > 1.0e-12:
                secant_slope = (error - previous_error) / alpha_delta
                if math.isfinite(secant_slope) and abs(secant_slope) > 1.0e-8:
                    slope = secant_slope
        proposal = alpha - error / slope
        bounded = float(np.clip(proposal, lower, upper))
        if abs(bounded - alpha) <= 1.0e-12:
            stop_reason = "aoa_bound_reached"
            break
        previous_alpha = alpha
        previous_error = error
        alpha = bounded

    return {
        "converged": converged,
        "iterations": len(history),
        "alpha": float(aero_problem.alpha),
        "cl": cl,
        "clstar": target_cl,
        "error": error,
        "clalpha": slope,
        "time": float(time.perf_counter() - started),
        "history": history,
        "stop_reason": stop_reason,
        "alpha_bounds": [lower, upper],
    }


def _verified_residual_l2(solver: Any, aero_problem: Any, comm: Any) -> float:
    residual = np.asarray(solver.getResidual(aero_problem), dtype=np.float64).reshape(-1)
    squared = float(np.dot(residual, residual))
    reducer = getattr(comm, "allreduce", None)
    global_squared = float(reducer(squared)) if callable(reducer) else squared
    return math.sqrt(global_squared)


def _set_runtime_solver_options(solver: Any, options: Mapping[str, Any]) -> None:
    for name in (
        "outputDirectory",
        "nCycles",
        "L2Convergence",
        "timeLimit",
        "useProgressGate",
        "progressGateMinANKUpdates",
        "progressGateMaxStartRatio",
        "progressGateConfirmationANKUpdates",
        "progressGateConfirmationMaxStartRatio",
        "progressGateMaxStepRatio",
        "progressGateMaxBestRatio",
        "progressGateReboundOverrideStartRatio",
    ):
        solver.setOption(name, options[name])


def _field_force_coefficients(
    request: ProjectionRequest,
    post_field: Any | None,
    *,
    calculator: ForceCoefficientCalculator | None,
) -> dict[str, float]:
    if post_field is None:
        raise ContractError("force metrics require an extracted post_field")
    if request.case.geometry.coords_vertex is None:
        raise ContractError("force metrics require GeometryContext.coords_vertex")

    flow_conditions: Any = request.case.solver_context.flow_conditions_dict
    if not flow_conditions:
        flow_conditions = request.case.solver_context.flow_conditions
    field = np.asarray(post_field, dtype=np.float64)
    coords_vertex = np.asarray(
        request.case.geometry.coords_vertex,
        dtype=np.float64,
    )
    if calculator is None:
        mapping = request.case.solver_context.flow_conditions_dict
        raw = compute_field_force_coefficients(
            field,
            coords_vertex,
            flow_conditions,
            chord_ref=float(mapping.get("chord_ref", mapping.get("chordRef", 1.0))),
            area_ref=float(mapping.get("area_ref", mapping.get("areaRef", 1.0))),
            moment_center=(
                float(
                    mapping.get(
                        "x_ref",
                        mapping.get("xRef", STANDARD_MOMENT_REFERENCE[0]),
                    )
                ),
                float(
                    mapping.get(
                        "y_ref",
                        mapping.get("yRef", STANDARD_MOMENT_REFERENCE[1]),
                    )
                ),
            ),
        )
    else:
        raw = calculator(field, coords_vertex, flow_conditions)
    out: dict[str, float] = {}
    for key, value in dict(raw or {}).items():
        scalar = _finite_float(value)
        if scalar is not None:
            out[str(key)] = scalar
    if not out:
        raise ContractError("force coefficient computation returned no numeric values")
    return out


def _solver_force_coefficients(
    solver: Any,
    aero_problem: Any,
    comm: Any,
) -> dict[str, float]:
    """Read the corrected-state coefficients from ADflow itself."""

    evaluate = getattr(solver, "evalFunctions", None)
    if not callable(evaluate):
        return {}
    raw: dict[str, Any] = {}
    evaluate(aero_problem, raw)
    candidate: dict[str, float] = {}
    if _comm_rank(comm) == 0:
        name = str(getattr(aero_problem, "name", ""))
        aliases = {
            "cl": (f"{name}_cl", "cl"),
            "cd": (f"{name}_cd", "cd"),
            "cdp": (f"{name}_cdp", "cdp"),
            "cdv": (f"{name}_cdv", "cdv"),
        }
        for target, keys in aliases.items():
            for key in keys:
                value = _finite_float(raw.get(key))
                if value is not None:
                    candidate[target] = value
                    break
        for key in (f"{name}_cmz", f"{name}_cm", "cmz", "cm"):
            value = _finite_float(raw.get(key))
            if value is not None:
                candidate["cm"] = float(adflow_cmz_to_standard_cm(value))
                break
    return normalize_force_coefficients(_comm_bcast(comm, candidate, root=0))


def _refresh_solver_force_state(solver: Any, aero_problem: Any) -> None:
    """Refresh ADFLOW derived wall quantities without advancing the state."""
    if not callable(getattr(solver, "evalFunctions", None)):
        return
    get_residual = getattr(solver, "getResidual", None)
    if not callable(get_residual):
        raise ContractError(
            "ADflow native force evaluation requires getResidual to refresh wall traction"
        )
    get_residual(aero_problem)


def _residual_snapshot(solver: Any) -> tuple[dict[str, Any], tuple[float, ...]]:
    getter = getattr(solver, "getResNorms", None)
    if not callable(getter):
        raise ContractError("ADflow solver does not expose getResNorms")
    values = _numeric_series(getter(), name="ADflow getResNorms")
    if len(values) < 3:
        raise ContractError(
            "ADflow getResNorms must expose totalR0, totalRStart, and totalRFinal"
        )
    series = values[-2:]
    payload = {
        "source": "adflow_getResNorms",
        "reference_totalr0": float(values[0]),
        "values": list(series),
    }
    return payload, series


def _residual_snapshot_mpi(solver: Any, comm: Any) -> tuple[dict[str, Any], tuple[float, ...]]:
    rank = _comm_rank(comm)
    size = _comm_size(comm)
    if size <= 1:
        return _residual_snapshot(solver)
    if rank == 0:
        payload, series = _residual_snapshot(solver)
    else:
        payload = None
        series = None
    broadcaster = getattr(comm, "bcast", None)
    if not callable(broadcaster):
        raise ContractError("distributed residual snapshots require MPI bcast")
    payload = broadcaster(payload, root=0)
    series = broadcaster(series, root=0)
    if not isinstance(payload, Mapping):
        raise ContractError("broadcast ADflow residual payload must be a mapping")
    residual_series = _numeric_series(series, name="broadcast ADflow residual series")
    if not residual_series:
        raise ContractError("broadcast ADflow residual series is empty")
    return _metadata(payload), residual_series


def _nk_residual_contract(
    cycle_residuals: Sequence[Mapping[str, Any]],
    *,
    requested_cycles: int,
    reference_totalr0: float | None,
) -> dict[str, Any]:
    if not cycle_residuals:
        return {}
    residual_pre = float(cycle_residuals[0]["start_totalr"])
    residual_post = float(cycle_residuals[-1]["final_totalr"])
    if not math.isfinite(residual_pre) or residual_pre <= 0.0:
        raise ContractError("NK entry residual must be finite and positive")
    if not math.isfinite(residual_post) or residual_post < 0.0:
        raise ContractError("NK terminal residual must be finite and non-negative")
    payload: dict[str, Any] = {
        "schema_version": "adflow_nk_residual_v1",
        "source": "adflow_getResNorms_per_solver_call",
        "requested_cycles": int(requested_cycles),
        "executed_cycles": len(cycle_residuals),
        "pre_nk_totalr": residual_pre,
        "post_nk_totalr": residual_post,
        "post_over_pre": float(residual_post / residual_pre),
        "cycles": [_metadata(value) for value in cycle_residuals],
    }
    if reference_totalr0 is not None:
        payload["reference_totalr0"] = float(reference_totalr0)
        payload["post_over_reference_totalr0"] = float(
            residual_post / reference_totalr0
        )
    return payload


def _write_field(path: Path, field_value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(field_value))
    return str(path)


def _budget_metric_record(
    metrics: Mapping[str, Any],
    *,
    budget: int,
    delta_cycles: int,
    residual_totalr: float,
    residual_ratio: float | None,
    solver_wall_sec: float,
    solver_wall_cumulative_sec: float,
    diagnostic_wall_sec: float,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "budget": int(budget),
        "delta_cycles": int(delta_cycles),
        "residual_totalr": float(residual_totalr),
        "solver_wall_sec": float(solver_wall_sec),
        "solver_wall_cumulative_sec": float(solver_wall_cumulative_sec),
        "diagnostic_wall_sec": float(diagnostic_wall_sec),
    }
    if residual_ratio is not None:
        record["residual_ratio"] = float(residual_ratio)
    force_coefficients = metrics.get("force_coefficients")
    if isinstance(force_coefficients, Mapping):
        record["force_coefficients"] = _metadata(force_coefficients)
    force = metrics.get("force")
    if isinstance(force, Mapping):
        abs_delta = force.get("abs_delta")
        if isinstance(abs_delta, Mapping):
            record["force_abs_delta"] = _metadata(abs_delta)
    field_value = metrics.get("field")
    if isinstance(field_value, Mapping):
        candidate_vs_reference = field_value.get("candidate_vs_reference")
        if isinstance(candidate_vs_reference, Mapping):
            summary = candidate_vs_reference.get("summary")
            if isinstance(summary, Mapping):
                record["field_vs_reference"] = _metadata(summary)
        candidate_vs_initial = field_value.get("candidate_vs_initial")
        if isinstance(candidate_vs_initial, Mapping):
            summary = candidate_vs_initial.get("summary")
            if isinstance(summary, Mapping):
                record["field_vs_initial"] = _metadata(summary)
    return record


def _read_solver_grid(path: str) -> dict[tuple[str, ...], np.ndarray]:
    """Read CGNS structure and values, independent of its job-local filename."""
    nodes = {}
    with h5py.File(path, "r") as handle:
        def read_node(name, node):
            kind = "dataset" if isinstance(node, h5py.Dataset) else "group"
            nodes[(kind, name)] = np.asarray(node[()] if kind == "dataset" else 0)
            for attribute in node.attrs:
                nodes[(kind, name, attribute)] = np.asarray(node.attrs[attribute])
        read_node("", handle)
        handle.visititems(read_node)
    return nodes


@dataclass
class ADflowBackend:
    """Execute one clean projection request through ADflow when dependencies exist."""

    solver_factory: SolverFactory | None = None
    aero_problem_factory: AeroProblemFactory | None = None
    state_adapter: ADflowStateAdapter | None = field(default_factory=ADflowStateAdapter)
    state_injector: StateInjector | None = None
    state_extractor: StateExtractor | None = None
    force_coefficient_calculator: ForceCoefficientCalculator | None = None
    comm: Any = None
    print_iterations: bool = False
    write_result: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    _active_solver: Any = field(default=None, init=False, repr=False)
    _active_solver_key: str = field(default="", init=False, repr=False)
    _active_solver_grid_path: str = field(default="", init=False, repr=False)
    _active_solver_grid: dict[tuple[str, ...], np.ndarray] | None = field(
        default=None, init=False, repr=False,
    )

    name = "adflow"

    def _solver_factory(self) -> SolverFactory:
        return self.solver_factory or _load_default_solver_factory()

    def _aero_problem_factory(self) -> AeroProblemFactory:
        return self.aero_problem_factory or _load_default_aero_problem_factory()

    def _comm(self) -> Any:
        return self.comm if self.comm is not None else _default_mpi_comm()

    def _state_injector(self) -> StateInjector | None:
        if self.state_injector is not None:
            return self.state_injector
        if self.state_adapter is not None:
            return self.state_adapter.inject
        return None

    def _state_extractor(self) -> StateExtractor | None:
        if self.state_extractor is not None:
            return self.state_extractor
        if self.state_adapter is not None:
            return self.state_adapter.extract
        return None

    def _build_aero_problem(self, request: ProjectionRequest) -> Any:
        return self._aero_problem_factory()(**_aero_problem_kwargs(request))

    def _solver_key(
        self, options: Mapping[str, Any], fixed_lift_driver: str | None = None
    ) -> str:
        stable_options = {
            str(key): value
            for key, value in options.items()
            if str(key)
            not in {
                "gridFile",
                "outputDirectory",
                "nCycles",
                "L2Convergence",
                "timeLimit",
                "useProgressGate",
                "progressGateMinANKUpdates",
                "progressGateMaxStartRatio",
                "progressGateConfirmationANKUpdates",
                "progressGateConfirmationMaxStartRatio",
                "progressGateMaxStepRatio",
                "progressGateMaxBestRatio",
                "progressGateReboundOverrideStartRatio",
            }
        }
        return json.dumps(
            {"options": _jsonable(stable_options), "fixed_lift_driver": fixed_lift_driver},
            sort_keys=True,
            separators=(",", ":"),
        )

    def _get_or_create_solver(
        self,
        *,
        cgns_basename: str,
        cgns_path: str,
        options: Mapping[str, Any],
        comm: Any,
        fixed_lift_driver: str | None = None,
    ) -> tuple[Any, bool, float]:
        # Fixed-lift controllers mutate options after construction. Do not carry
        # those settings into a direct-AoA solve or another controller type.
        key = self._solver_key(options, fixed_lift_driver)
        grid = None
        matches = False
        if _comm_rank(comm) == 0:
            grid = _read_solver_grid(cgns_path)
            previous = self._active_solver_grid
            matches = (
                self._active_solver is not None and self._active_solver_key == key
                and previous is not None and grid.keys() == previous.keys()
                and all(grid[name].dtype == previous[name].dtype
                        and np.array_equal(grid[name], previous[name]) for name in grid)
            )
        matches = _comm_bcast(comm, matches)
        if matches:
            _set_runtime_solver_options(self._active_solver, options)
            return self._active_solver, True, 0.0
        if self._active_solver is not None:
            previous_solver = self._active_solver
            self._active_solver = None
            self._active_solver_key = ""
            self._active_solver_grid_path = ""
            del previous_solver
        t0 = time.perf_counter()
        solver = _make_solver(self._solver_factory(), options, comm)
        ctor_wall_sec = float(time.perf_counter() - t0)
        self._active_solver = solver
        self._active_solver_key = key
        self._active_solver_grid_path = str(cgns_path)
        self._active_solver_grid = grid
        return solver, False, ctor_wall_sec

    def discard_active_solver(self) -> None:
        """Drop the cached solver after a failed sparse-pretrain sample."""

        previous_solver = self._active_solver
        self._active_solver = None
        self._active_solver_key = ""
        self._active_solver_grid_path = ""
        self._active_solver_grid = None
        if previous_solver is not None:
            del previous_solver

    def _execute_fixed_lift(
        self,
        *,
        solver: Any,
        aero_problem: Any,
        fixed_lift: Any,
    ) -> tuple[
        float,
        list[dict[str, Any]],
        dict[str, Any],
        list[dict[str, Any]],
    ]:
        if getattr(fixed_lift, "driver", "native_solvecl") == "surrogate_adapted":
            return self._execute_surrogate_adapted_fixed_lift(
                solver=solver,
                aero_problem=aero_problem,
                fixed_lift=fixed_lift,
            )
        original_getter = solver.getConvergenceHistory
        total_time_limit_s = float(fixed_lift.total_time_limit_s)
        solver.setOption("timeLimit", total_time_limit_s)
        solver.setOption(
            "infChangeCorrectionType",
            getattr(fixed_lift, "inf_change_correction_type", "offset"),
        )
        solver.getConvergenceHistory = _history_getter_without_solver_type(
            solver,
            total_time_limit_s=total_time_limit_s,
        )
        t0 = time.perf_counter()
        try:
            if getattr(fixed_lift, "enforce_alpha_bounds", False):
                native_result = _bounded_native_solve_cl(
                    solver,
                    aero_problem,
                    fixed_lift,
                )
            else:
                native_result = solver.solveCL(
                    aero_problem,
                    float(fixed_lift.target_cl),
                    alpha0=float(aero_problem.alpha),
                    CLalphaGuess=float(fixed_lift.cl_alpha_guess),
                    delta=float(fixed_lift.delta_alpha),
                    tol=float(fixed_lift.cl_tolerance),
                    autoReset=False,
                    maxIter=int(fixed_lift.max_aoa_solves),
                    relaxCLa=1.0,
                    relaxAlpha=1.0,
                    stopOnStall=True,
                    writeSolution=False,
                )
        finally:
            solver.getConvergenceHistory = original_getter
            solver.setOption("timeLimit", -1.0)
        wall_sec = float(time.perf_counter() - t0)
        calls: list[dict[str, Any]] = []
        for index, item in enumerate(native_result.get("history") or (), start=1):
            norms = np.asarray(item["res_norms"], dtype=np.float64).reshape(-1)
            calls.append(
                {
                    "cycle": index,
                    "solvecl_iteration": index,
                    "itertot": int(item["itertot"]),
                    "approx_total_its": float(item["approx_total_its"]),
                    "history_rows": int(item["history_rows"]),
                    "flow_call_wall_sec": float(item["flow_call_wall_sec"]),
                    "elapsed_solve_wall_sec": float(item["elapsed_solve_wall_sec"]),
                    "next_time_limit_s": item["next_time_limit_s"],
                    "start_totalr": float(norms[-2]),
                    "final_totalr": float(norms[-1]),
                }
            )
        summary = {
            "api": (
                "ADFLOW.solveCL.bounded"
                if getattr(fixed_lift, "enforce_alpha_bounds", False)
                else "ADFLOW.solveCL"
            ),
            "target_cl": float(fixed_lift.target_cl),
            "cl_tolerance": float(fixed_lift.cl_tolerance),
            "max_aoa_solves": int(fixed_lift.max_aoa_solves),
            "enforce_alpha_bounds": bool(
                getattr(fixed_lift, "enforce_alpha_bounds", False)
            ),
            "alpha_bounds": [
                float(getattr(fixed_lift, "min_alpha", float("-inf"))),
                float(getattr(fixed_lift, "max_alpha", float("inf"))),
            ],
            "inf_change_correction_type": getattr(
                fixed_lift,
                "inf_change_correction_type",
                "offset",
            ),
            "total_time_limit_s": total_time_limit_s,
            "total_time_budget_exhausted": wall_sec >= total_time_limit_s,
            "flow_solve_calls": len(calls),
            "itertot_sum": sum(int(item["itertot"]) for item in calls),
            "approx_total_its_sum": sum(
                float(item["approx_total_its"]) for item in calls
            ),
            "calls": calls,
            "native": {
                str(key): value
                for key, value in native_result.items()
                if key != "history"
            },
        }
        return wall_sec, calls, summary, []

    def _execute_surrogate_adapted_fixed_lift(
        self,
        *,
        solver: Any,
        aero_problem: Any,
        fixed_lift: Any,
    ) -> tuple[
        float,
        list[dict[str, Any]],
        dict[str, Any],
        list[dict[str, Any]],
    ]:
        total_time_limit_s = float(fixed_lift.total_time_limit_s)
        solver.setOption("timeLimit", total_time_limit_s)
        t0 = time.perf_counter()
        _call_solver_once(solver, aero_problem)
        wall_sec = float(time.perf_counter() - t0)
        _, residuals = _residual_snapshot_mpi(solver, self._comm())
        counters = _solver_counters(solver)
        controller = _surrogate_adapted_controller_trace(solver)
        trajectory_getter = getattr(solver, "getFixedLiftTrajectory", None)
        if not callable(trajectory_getter):
            raise ContractError(
                "surrogate-adapted trajectory capture requires rebuilt ADFLOW "
                "with getFixedLiftTrajectory()"
            )
        trajectory_states = [dict(value) for value in trajectory_getter()]
        if len(trajectory_states) != int(controller["alpha_update_count"]):
            raise ContractError(
                "fixed-lift trajectory count does not match alpha_update_count"
            )
        trajectory_samples = []
        for value in trajectory_states:
            reference_totalr0 = float(value["reference_totalr0"])
            residual_totalr = float(value["residual_totalr"])
            trajectory_samples.append(
                {
                    "sample_index": int(value["sample_index"]),
                    "reason": "alpha_update",
                    "alpha": float(value["alpha"]),
                    "cl": float(value["cl"]),
                    "cd": float(value["cd"]),
                    "cm": float(adflow_cmz_to_standard_cm(value["cmz"])),
                    "converged": bool(value["converged"]),
                    "residual_metadata": {
                        "residual_totalr": residual_totalr,
                        "reference_totalr0": reference_totalr0,
                        "residual_ratio": residual_totalr / reference_totalr0,
                    },
                }
            )
        call = {
            "cycle": 1,
            "flow_call_wall_sec": wall_sec,
            "start_totalr": float(residuals[0]),
            "final_totalr": float(residuals[-1]),
            **counters,
        }
        summary = {
            "api": "ADFLOW.__call__",
            "driver": "surrogate_adapted",
            "target_cl": float(fixed_lift.target_cl),
            "cl_tolerance": float(fixed_lift.cl_tolerance),
            "total_time_limit_s": total_time_limit_s,
            "total_time_budget_exhausted": wall_sec >= total_time_limit_s,
            "flow_solve_calls": 1,
            "alpha_update_count": int(controller["alpha_update_count"]),
            "itertot_sum": int(counters["itertot"]),
            "approx_total_its_sum": float(counters["approx_total_its"]),
            "controller": controller,
            "samples": trajectory_samples,
            "calls": [call],
        }
        return wall_sec, [call], summary, trajectory_states

    def _request_solver_options(
        self, request: ProjectionRequest
    ) -> tuple[StagePlan, Any, dict[str, Any]]:
        stage = _stage_for_request(request)
        cgns_ref = resolve_cgns_ref(
            request.case.solver_context.cgns_root,
            request.case.solver_context.cgns_basename,
            require_exists=True,
        )
        if stage.work.solver_preset == SolverPreset.NONE:
            option_cycles = 0
        elif stage.work.solver_preset == SolverPreset.PROD:
            option_cycles = max(_cycle_budgets(stage))
        else:
            option_cycles = 1
        options = build_adflow_options_for_stage(
            stage,
            cgns_path=cgns_ref.path,
            output_dir=str(Path(request.output_dir) / stage.name),
            options_version=request.case.solver_context.options_version,
            l2conv=request.case.solver_context.l2conv,
            cycles=option_cycles,
            print_iterations=(
                self.print_iterations or _capture_solver_history(request)
            ),
        )
        options["timeLimit"] = (
            -1.0
            if stage.work.time_limit_s is None
            else float(stage.work.time_limit_s)
        )
        return stage, cgns_ref, options

    def prepare(self, request: ProjectionRequest) -> dict[str, Any]:
        """Construct the geometry-matched solver before a warm worker is ready."""

        stage, cgns_ref, options = self._request_solver_options(request)
        solver, reused, ctor_wall_sec = self._get_or_create_solver(
            cgns_basename=cgns_ref.basename,
            cgns_path=cgns_ref.path,
            options=options,
            comm=self._comm(),
            fixed_lift_driver=(
                request.case.solver_context.fixed_lift.driver
                if request.case.solver_context.fixed_lift is not None else None
            ),
        )
        del solver
        return {
            "stage": stage.name,
            "geometry_key": cgns_geometry_key(cgns_ref.basename),
            "solver_grid_path": self._active_solver_grid_path,
            "solver_reused": bool(reused),
            "solver_ctor_wall_sec": float(ctor_wall_sec),
        }

    def _execute_budget(
        self,
        *,
        solver: Any,
        aero_problem: Any,
        delta_cycles: int,
        comm: Any,
        single_call: bool = False,
    ) -> tuple[float, list[dict[str, Any]]]:
        if delta_cycles <= 0:
            return 0.0, []
        solver_wall_sec = 0.0
        cycle_residuals: list[dict[str, Any]] = []
        call_cycles = (int(delta_cycles),) if single_call else range(1, int(delta_cycles) + 1)
        for cycle_index in call_cycles:
            _clear_root_changed_options(solver)
            t0 = time.perf_counter()
            _call_solver_once(solver, aero_problem)
            call_wall_sec = float(time.perf_counter() - t0)
            solver_wall_sec += call_wall_sec
            _, series = _residual_snapshot_mpi(solver, comm)
            if len(series) < 2:
                raise ContractError(
                    "ADflow getResNorms must expose start and final residuals"
                )
            cycle_residuals.append(
                {
                    "cycle": int(cycle_index),
                    "start_totalr": float(series[0]),
                    "final_totalr": float(series[-1]),
                    **_solver_counters(solver),
                    "flow_call_wall_sec": call_wall_sec,
                    "convergence_history": _convergence_history_payload(solver),
                }
            )
        return solver_wall_sec, cycle_residuals

    def _stage_metrics(
        self,
        *,
        request: ProjectionRequest,
        post_field: Any | None,
        residual_values: tuple[float, ...],
        residual_ratio_values: tuple[float, ...] = (),
        residual_budgets: tuple[int, ...] = (),
        solver_force: Mapping[str, Any] | None = None,
        compute_force_from_field: bool = True,
    ) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        candidate_force = normalize_force_coefficients(solver_force)
        force_source = "adflow_evalFunctions"
        if (
            not candidate_force
            and compute_force_from_field
            and post_field is not None
            and request.case.geometry.coords_vertex is not None
        ):
            candidate_force = normalize_force_coefficients(
                _field_force_coefficients(
                    request,
                    post_field,
                    calculator=self.force_coefficient_calculator,
                )
            )
            force_source = "post_field"
        if candidate_force:
            metrics["force_coefficients"] = candidate_force
            mapping = request.case.solver_context.flow_conditions_dict
            metrics["force_contract"] = {
                "moment_reference": [
                    float(
                        mapping.get(
                            "x_ref",
                            mapping.get("xRef", STANDARD_MOMENT_REFERENCE[0]),
                        )
                    ),
                    float(
                        mapping.get(
                            "y_ref",
                            mapping.get("yRef", STANDARD_MOMENT_REFERENCE[1]),
                        )
                    ),
                ],
                "moment_sign_convention": STANDARD_MOMENT_SIGN_CONVENTION,
                "adflow_native_cmz_sign_convention": ADFLOW_CMZ_SIGN_CONVENTION,
            }
        if request.case.ground_truth.force_coefficients:
            reference_force = normalize_force_coefficients(
                request.case.ground_truth.force_coefficients
            )
            missing_force = sorted(set(reference_force) - set(candidate_force))
            if missing_force:
                raise ContractError(
                    "force coefficient computation is missing reference keys: "
                    + ", ".join(missing_force)
                )
            metrics["force"] = force_metrics(
                candidate_force,
                reference_force,
                metadata={"source": force_source},
            )
        metric_residual_values = residual_ratio_values or residual_values
        if metric_residual_values:
            budgets = residual_budgets or tuple(range(len(metric_residual_values)))
            metrics["residual"] = residual_metrics(
                metric_residual_values,
                budgets=budgets,
                threshold=request.case.solver_context.l2conv,
                metadata={
                    "source": "adflow_getResNorms",
                    "value_kind": "ratio_to_reference_totalr0"
                    if residual_ratio_values
                    else "raw_totalr",
                },
            )
            metrics["trajectory"] = trajectory_summary(
                metric_residual_values,
                budgets=budgets,
                thresholds=(request.case.solver_context.l2conv,),
            )
        if post_field is not None:
            reference = request.case.ground_truth.field
            if reference is not None:
                metrics["field"] = field_metrics(
                    post_field,
                    reference,
                    initial=request.case.prediction.field,
                    metadata={"source": "adflow_state_extractor"},
                )
        return metrics

    def project(self, request: ProjectionRequest) -> ProjectionResult:
        stage, cgns_ref, adflow_options = self._request_solver_options(request)
        budgets = _cycle_budgets(stage)
        thresholds = _thresholds(stage)
        sparse_metadata = request.case.solver_context.metadata
        sparse_pretrain = bool(sparse_metadata.get("sparse_pretrain", False))
        sparse_discard_above = sparse_metadata.get(
            "sparse_pretrain_discard_above"
        )
        if sparse_discard_above is not None:
            sparse_discard_above = float(sparse_discard_above)
        fixed_lift = request.case.solver_context.fixed_lift
        output_root = Path(request.output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        stage_dir = output_root / stage.name
        stage_dir.mkdir(parents=True, exist_ok=True)

        solver_preset = stage.work.solver_preset
        if solver_preset == SolverPreset.PROD:
            budgets = (max(budgets),)
            thresholds = (thresholds[-1],)
        if fixed_lift is not None and solver_preset != SolverPreset.PROD:
            raise ContractError("fixed-lift resume requires resume_mode=ank_nk")
        state_injector = self._state_injector()
        state_extractor = self._state_extractor()
        if solver_preset != SolverPreset.NONE and state_injector is None:
            raise NotMigratedError(
                "ADflow state injection",
                detail="Pass a clean state_injector before executing ADflow/NK resume.",
            )

        comm = self._comm()
        rank = _comm_rank(comm)
        size = _comm_size(comm)
        t_total = time.perf_counter()
        phase_timing: dict[str, float] = {}
        solver, solver_reused, solver_ctor_wall_sec = self._get_or_create_solver(
            cgns_basename=cgns_ref.basename,
            cgns_path=cgns_ref.path,
            options=adflow_options,
            comm=comm,
            fixed_lift_driver=fixed_lift.driver if fixed_lift is not None else None,
        )
        phase_timing["solver_ctor_wall_sec"] = float(solver_ctor_wall_sec)
        if (
            fixed_lift is not None
            and fixed_lift.driver == "surrogate_adapted"
        ):
            solver.setOption("useInexactNKFixedLift", False)
        t_phase = time.perf_counter()
        aero_problem = self._build_aero_problem(request)
        phase_timing["aero_problem_ctor_wall_sec"] = float(time.perf_counter() - t_phase)
        t_phase = time.perf_counter()
        _set_aero_problem(solver, aero_problem)
        phase_timing["set_aero_problem_wall_sec"] = float(time.perf_counter() - t_phase)

        inject_metadata: dict[str, Any] = {}
        use_uniform_initialization = _use_default_uniform_initialization(request)
        if state_injector is not None and not use_uniform_initialization:
            t_phase = time.perf_counter()
            inject_metadata = _call_state_injector(
                state_injector,
                solver=solver,
                request=request,
                aero_problem=aero_problem,
                comm=comm,
            )
            phase_timing["state_injection_wall_sec"] = float(time.perf_counter() - t_phase)
        elif use_uniform_initialization:
            inject_metadata = {
                "strategy": "adflow_default_uniform",
                "state_injection_skipped": True,
            }
            phase_timing["state_injection_wall_sec"] = 0.0
        else:
            phase_timing["state_injection_wall_sec"] = 0.0
        if (
            fixed_lift is not None
            and fixed_lift.driver == "surrogate_adapted"
        ):
            controller_options = _surrogate_adapted_fixed_lift_options(
                fixed_lift
            )
            for name, value in controller_options.items():
                solver.setOption(name, value)
            adflow_options.update(controller_options)
        # gridFile is immutable in ADflow. The new job's complete CGNS structure
        # was compared above; validate the retained solver against its original file.
        effective_options = _effective_adflow_options(
            solver,
            {**adflow_options, "gridFile": self._active_solver_grid_path},
            comm,
        )

        residual_values: list[float] = []
        residual_ratio_values: list[float] = []
        cycle_residuals: list[dict[str, Any]] = []
        budget_values: list[int] = []
        budget_metrics: list[dict[str, Any]] = []
        cumulative = 0
        solver_wall_sec = 0.0
        budget_diagnostic_wall_sec = 0.0
        state_extraction_wall_sec = 0.0
        force_evaluation_wall_sec = 0.0
        stopped_at_budget: int | None = None
        residual_snapshot: dict[str, Any] = {}
        reference_totalr0 = _residual_reference_totalr(request)
        post_field = None
        solver_force: dict[str, float] = {}
        fixed_lift_result: dict[str, Any] = {}
        fixed_lift_state_samples: list[dict[str, Any]] = []
        fixed_lift_sample_fields: list[np.ndarray] = []
        sparse_pretrain_discarded = False
        for index, budget in enumerate(budgets):
            delta = int(budget) - cumulative
            if delta < 0:
                raise ContractError("ADflow budgets must be monotone")
            delta_solver_wall_sec = 0.0
            if solver_preset != SolverPreset.NONE:
                if fixed_lift is None:
                    delta_solver_wall_sec, delta_cycle_residuals = self._execute_budget(
                        solver=solver,
                        aero_problem=aero_problem,
                        delta_cycles=delta,
                        comm=comm,
                        single_call=solver_preset == SolverPreset.PROD,
                    )
                else:
                    (
                        delta_solver_wall_sec,
                        delta_cycle_residuals,
                        fixed_lift_result,
                        fixed_lift_state_samples,
                    ) = self._execute_fixed_lift(
                        solver=solver,
                        aero_problem=aero_problem,
                        fixed_lift=fixed_lift,
                    )
                cycle_offset = len(cycle_residuals)
                for value in delta_cycle_residuals:
                    value["cycle"] = int(value["cycle"]) + cycle_offset
                cycle_residuals.extend(delta_cycle_residuals)
                solver_wall_sec += delta_solver_wall_sec
            cumulative = int(budget)
            if solver_preset == SolverPreset.NONE:
                continue
            if bool(getattr(aero_problem, "fatalFail", False)):
                # A fatal grid/solver failure has no usable residual or field.
                # Return the explicit failed outcome below instead of normalizing
                # a zero reference residual or extracting an invalid solution.
                stopped_at_budget = cumulative
                break
            residual_snapshot, series = _residual_snapshot_mpi(solver, comm)
            if reference_totalr0 is None:
                reference_totalr0 = float(
                    residual_snapshot["reference_totalr0"]
                )
            current_totalr = float(series[-1])
            residual_values.append(current_totalr)
            if reference_totalr0 is not None:
                residual_ratio_values.append(current_totalr / reference_totalr0)
            budget_values.append(cumulative)
            threshold = thresholds[index] if index < len(thresholds) else None
            threshold_series = (
                residual_ratio_values
                if reference_totalr0 is not None
                else residual_values
            )
            threshold_reached = bool(
                threshold is not None
                and threshold_series
                and threshold_series[-1] <= threshold
            )
            sparse_pretrain_discarded = bool(
                sparse_pretrain
                and sparse_discard_above is not None
                and index < len(budgets) - 1
                and residual_ratio_values
                and residual_ratio_values[-1] > sparse_discard_above
            )
            t_diagnostic = time.perf_counter()
            if not sparse_pretrain or threshold_reached:
                t_snapshot = time.perf_counter()
                post_field = _extract_field(
                    state_extractor,
                    solver=solver,
                    request=request,
                    aero_problem=aero_problem,
                    comm=comm,
                )
                state_extraction_wall_sec += float(
                    time.perf_counter() - t_snapshot
                )
            if not sparse_pretrain:
                t_snapshot = time.perf_counter()
                solver_force = _solver_force_coefficients(
                    solver, aero_problem, comm
                )
                force_evaluation_wall_sec += float(
                    time.perf_counter() - t_snapshot
                )
            snapshot_metrics = self._stage_metrics(
                request=request,
                post_field=post_field,
                residual_values=(current_totalr,),
                residual_ratio_values=(residual_ratio_values[-1],)
                if residual_ratio_values
                else (),
                residual_budgets=(cumulative,),
                solver_force=solver_force,
                compute_force_from_field=not sparse_pretrain,
            )
            diagnostic_wall_sec = float(time.perf_counter() - t_diagnostic)
            budget_diagnostic_wall_sec += diagnostic_wall_sec
            budget_metrics.append(
                _budget_metric_record(
                    snapshot_metrics,
                    budget=cumulative,
                    delta_cycles=delta,
                    residual_totalr=current_totalr,
                    residual_ratio=residual_ratio_values[-1]
                    if residual_ratio_values
                    else None,
                    solver_wall_sec=delta_solver_wall_sec,
                    solver_wall_cumulative_sec=solver_wall_sec,
                    diagnostic_wall_sec=diagnostic_wall_sec,
                )
            )
            if threshold_reached or sparse_pretrain_discarded:
                stopped_at_budget = cumulative
                break

        if solver_preset == SolverPreset.NONE:
            t_phase = time.perf_counter()
            _refresh_solver_force_state(solver, aero_problem)
            post_field = _extract_field(
                state_extractor,
                solver=solver,
                request=request,
                aero_problem=aero_problem,
                comm=comm,
            )
            state_extraction_wall_sec += float(time.perf_counter() - t_phase)
            t_phase = time.perf_counter()
            solver_force = _solver_force_coefficients(solver, aero_problem, comm)
            force_evaluation_wall_sec += float(time.perf_counter() - t_phase)
        if fixed_lift_state_samples:
            if self.state_adapter is None:
                raise ContractError(
                    "fixed-lift trajectory fields require ADflowStateAdapter"
                )
            for sample in fixed_lift_state_samples:
                t_snapshot = time.perf_counter()
                fixed_lift_sample_fields.append(
                    self.state_adapter.extract_states(
                        states=sample["states"],
                        solver=solver,
                        case=request.case,
                        comm=comm,
                    )
                )
                state_extraction_wall_sec += float(
                    time.perf_counter() - t_snapshot
                )
        phase_timing["state_extraction_wall_sec"] = float(state_extraction_wall_sec)
        phase_timing["force_evaluation_wall_sec"] = float(force_evaluation_wall_sec)
        phase_timing["budget_diagnostic_wall_sec"] = float(budget_diagnostic_wall_sec)
        output_paths: dict[str, str] = {}
        if post_field is not None and rank == 0:
            t_phase = time.perf_counter()
            output_paths["post_field"] = _write_field(stage_dir / "post_field.npy", post_field)
            phase_timing["post_field_write_wall_sec"] = float(time.perf_counter() - t_phase)
        elif post_field is not None:
            output_paths["post_field"] = str(stage_dir / "post_field.npy")
            phase_timing["post_field_write_wall_sec"] = 0.0
        else:
            phase_timing["post_field_write_wall_sec"] = 0.0
        t_phase = time.perf_counter()
        trajectory_samples = list(fixed_lift_result.get("samples") or ())
        for sample, field_value in zip(
            trajectory_samples,
            fixed_lift_sample_fields,
            strict=True,
        ):
            sample_index = int(sample["sample_index"])
            sample_path = (
                stage_dir
                / "fixed_lift_samples"
                / f"sample_{sample_index:03d}.npy"
            )
            if rank == 0:
                _write_field(sample_path, field_value)
            path_text = str(sample_path)
            sample["field_path"] = path_text
            output_paths[f"fixed_lift_sample_{sample_index:03d}"] = path_text
        if fixed_lift_result:
            fixed_lift_result["samples"] = trajectory_samples
        phase_timing["fixed_lift_sample_write_wall_sec"] = float(
            time.perf_counter() - t_phase
        )
        t_phase = time.perf_counter()
        _comm_barrier(comm)
        phase_timing["post_field_barrier_wall_sec"] = float(time.perf_counter() - t_phase)

        t_phase = time.perf_counter()
        metrics = self._stage_metrics(
            request=request,
            post_field=post_field,
            residual_values=tuple(residual_values),
            residual_ratio_values=tuple(residual_ratio_values),
            residual_budgets=tuple(budget_values),
            solver_force=solver_force,
            compute_force_from_field=not sparse_pretrain,
        )
        final_force = normalize_force_coefficients(
            metrics.get("force_coefficients")
        )
        verified_residual_l2 = None
        verified_l2_ratio = None
        if (solver_preset != SolverPreset.NONE and not sparse_pretrain
                and not bool(getattr(aero_problem, "fatalFail", False))):
            verified_residual_l2 = _verified_residual_l2(solver, aero_problem, comm)
            if reference_totalr0 is not None:
                verified_l2_ratio = float(verified_residual_l2 / reference_totalr0)
        actual_work = (
            float(fixed_lift_result["approx_total_its_sum"])
            if fixed_lift_result
            else sum(
                float(item.get("approx_total_its", 0.0))
                for item in cycle_residuals
            )
        )
        solver_l2_ratio = (
            float(residual_ratio_values[-1]) if residual_ratio_values else None
        )
        initial_solver_l2 = (
            float(cycle_residuals[0]["start_totalr"])
            if cycle_residuals
            else None
        )
        final_solver_l2 = (
            float(cycle_residuals[-1]["final_totalr"])
            if cycle_residuals
            else None
        )
        initial_l2_ratio = (
            float(initial_solver_l2 / reference_totalr0)
            if initial_solver_l2 is not None and reference_totalr0 is not None
            else None
        )
        final_over_initial = (
            float(final_solver_l2 / initial_solver_l2)
            if initial_solver_l2 is not None
            and final_solver_l2 is not None
            and initial_solver_l2 != 0.0
            else None
        )
        residual_converged = bool(
            solver_l2_ratio is not None
            and math.isfinite(solver_l2_ratio)
            and solver_l2_ratio <= request.case.solver_context.l2conv
        )
        progress_gate = _progress_gate_payload(solver)
        cl_error = None
        cl_converged = True
        if fixed_lift is not None:
            final_cl = final_force.get("cl")
            cl_converged = final_cl is not None
            if final_cl is not None:
                cl_error = float(final_cl - fixed_lift.target_cl)
                cl_converged = abs(cl_error) <= fixed_lift.cl_tolerance
        if solver_preset == SolverPreset.NONE:
            termination = "not_run"
        elif bool(getattr(aero_problem, "fatalFail", False)):
            termination = "fatal_solver_failure"
        elif fixed_lift is not None and "cl" not in final_force:
            termination = "fixed_lift_force_unavailable"
        elif sparse_pretrain_discarded:
            termination = "sparse_pretrain_discarded"
        elif residual_converged and cl_converged:
            termination = "converged"
        elif progress_gate.get("triggered", False):
            termination = "progress_gate_triggered"
        elif fixed_lift_result.get("total_time_budget_exhausted", False):
            termination = "total_time_budget_exhausted"
        elif (
            stage.work.time_limit_s is not None
            and bool(getattr(aero_problem, "solveFailed", False))
            and any(
                float(item.get("flow_call_wall_sec", 0.0))
                >= float(stage.work.time_limit_s)
                for item in cycle_residuals
            )
        ):
            termination = "time_budget_exhausted"
        elif bool(getattr(aero_problem, "solveFailed", False)) and any(
            float(item.get("approx_total_its", 0.0)) >= max(budgets)
            for item in cycle_residuals
        ):
            termination = "work_budget_exhausted"
        elif fixed_lift is not None and not cl_converged:
            termination = "target_cl_not_converged"
        elif bool(getattr(aero_problem, "solveFailed", False)):
            termination = "solver_failure"
        else:
            termination = "solver_returned_above_target"
        metrics["solver_work"] = {
            "resume_mode": (
                None if stage.work.resume_mode is None else stage.work.resume_mode.value
            ),
            "solver_call_count": (
                int(fixed_lift_result.get("flow_solve_calls", 0))
                if fixed_lift_result
                else len(cycle_residuals)
            ),
            "requested_max_work_per_call": max(budgets, default=0),
            "requested_time_limit_s": stage.work.time_limit_s,
            "approx_total_its": actual_work,
            "reference_residual_l2": reference_totalr0,
            "initial_solver_l2": initial_solver_l2,
            "final_solver_l2": final_solver_l2,
            "initial_l2_ratio": initial_l2_ratio,
            "final_over_initial": final_over_initial,
            "verified_residual_l2": verified_residual_l2,
            "verified_l2_ratio": verified_l2_ratio,
            "solver_l2_ratio": solver_l2_ratio,
            "progress_gate": progress_gate,
            "termination": termination,
        }
        if cycle_residuals:
            metrics["adflow_convergence_history"] = {
                "schema_version": ADFLOW_CONVERGENCE_HISTORY_SCHEMA,
                "calls": [
                    {
                        "call": index,
                        "requested_work": int(item["cycle"]),
                        "approx_total_its": float(item["approx_total_its"]),
                        "flow_call_wall_sec": float(item["flow_call_wall_sec"]),
                        "history": item.get("convergence_history", {}),
                    }
                    for index, item in enumerate(cycle_residuals, start=1)
                ],
            }
        if fixed_lift_result:
            if post_field is not None:
                final_residual = (
                    verified_residual_l2
                    if verified_residual_l2 is not None
                    else final_solver_l2
                )
                final_ratio = (
                    verified_l2_ratio
                    if verified_l2_ratio is not None
                    else solver_l2_ratio
                )
                final_sample_index = len(fixed_lift_result.get("samples") or ())
                fixed_lift_result.setdefault("samples", []).append(
                    {
                        "sample_index": final_sample_index,
                        "reason": "final_state",
                        "alpha": float(aero_problem.alpha),
                        "cl": final_force.get("cl"),
                        "cd": final_force.get("cd"),
                        "cm": final_force.get("cm"),
                        "converged": residual_converged,
                        "residual_metadata": {
                            "residual_totalr": final_residual,
                            "reference_totalr0": reference_totalr0,
                            "residual_ratio": final_ratio,
                        },
                        "field_path": output_paths["post_field"],
                    }
                )
                fixed_lift_result["final_sample_index"] = final_sample_index
            fixed_lift_result["sample_count"] = len(
                fixed_lift_result.get("samples") or ()
            )
            metrics["fixed_lift"] = {
                **fixed_lift_result,
                "final_alpha": float(aero_problem.alpha),
                "final_cl": final_force.get("cl"),
                "cl_error": cl_error,
                "target_cl_converged": cl_converged,
            }
        nk_residual = (
            _nk_residual_contract(
                cycle_residuals,
                requested_cycles=max(budgets, default=0),
                reference_totalr0=reference_totalr0,
            )
            if solver_preset == SolverPreset.NK
            else {}
        )
        if nk_residual:
            metrics["nk_residual_contract"] = nk_residual
        phase_timing["metrics_wall_sec"] = float(time.perf_counter() - t_phase)
        if residual_values:
            residual_payload: dict[str, Any] = {
                "values": list(residual_values),
                "budgets": list(budget_values),
                "stopped_at_budget": stopped_at_budget,
            }
            if reference_totalr0 is not None:
                residual_payload["reference_totalr0"] = reference_totalr0
                residual_payload["ratio_values"] = list(residual_ratio_values)
            metrics["adflow_residual_by_budget"] = residual_payload
            metrics["terminal_metrics_by_budget"] = budget_metrics

        stage_result = ProjectionStageResult(
            name=stage.name,
            source_state=stage.source_state,
            status="ok",
            metrics=metrics,
            solver_options={
                "adflow": adflow_options,
                "stage": stage.to_dict(),
                "effective_adflow": effective_options,
            },
            timing={
                "solver_wall_sec": solver_wall_sec,
                "total_wall_sec": float(time.perf_counter() - t_total),
                **phase_timing,
            },
            output_paths=output_paths,
            metadata={
                "backend": self.name,
                "cgns_ref": cgns_ref.to_dict(),
                "injector": inject_metadata,
                "residual_snapshot": residual_snapshot,
                "budgets": list(budgets),
                "thresholds": list(thresholds),
                "stopped_at_budget": stopped_at_budget,
                "reference_totalr0": reference_totalr0,
                "resume_mode": (
                    None if stage.work.resume_mode is None else stage.work.resume_mode.value
                ),
                "termination": termination,
                "verified_residual_l2": verified_residual_l2,
                "verified_l2_ratio": verified_l2_ratio,
                "solver_l2_ratio": solver_l2_ratio,
                "progress_gate": progress_gate,
                "nk_residual_contract": nk_residual,
                "solver_geometry_key": cgns_geometry_key(cgns_ref.basename),
                "solver_grid_path": self._active_solver_grid_path,
                "solver_reused": bool(solver_reused),
                "effective_adflow_options": effective_options,
                "mpi": {
                    "rank": rank,
                    "size": size,
                    "result_writer": rank == 0,
                },
                **_metadata(self.metadata),
            },
        )
        requested_result_path = str(request.metadata.get("result_path") or "").strip()
        result_path = requested_result_path or str(
            output_root / f"{request.case.case_id}.{stage.name}.result.json"
        )
        result = ProjectionResult(
            case_id=request.case.case_id,
            stages=(stage_result,),
            status="ok",
            result_path=result_path,
            metadata={
                "backend": self.name,
                "mode": "single_case",
            },
        )
        if self.write_result and rank == 0:
            t_phase = time.perf_counter()
            write_projection_result(result, result_path)
            phase_timing["result_json_write_wall_sec"] = float(time.perf_counter() - t_phase)
            stage_result.timing["result_json_write_wall_sec"] = phase_timing[
                "result_json_write_wall_sec"
            ]
        elif self.write_result:
            stage_result.timing["result_json_write_wall_sec"] = 0.0
        t_phase = time.perf_counter()
        _comm_barrier(comm)
        stage_result.timing["result_barrier_wall_sec"] = float(time.perf_counter() - t_phase)
        stage_result.timing["total_wall_sec"] = float(time.perf_counter() - t_total)
        return result
