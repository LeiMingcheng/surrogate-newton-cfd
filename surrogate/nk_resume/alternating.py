"""Full-schedule alternating FSB/NK orchestration for clean NK_resume.

The surrogate side owns the FSB scheduler state. Each selected FSB transition
exports a canonical `NK_resume` manifest, runs the solver correction, and feeds
the corrected physical field back into the next bridge scheduler step.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import importlib
import json
from pathlib import Path
import time
from typing import Any, Iterable, Mapping

import numpy as np
import torch

from NK_resume import (
    ContractError,
    ExportResult,
    ManifestRunResult,
    NKWorkPlan,
    ResidentWarmPoolController,
    ResumeCase,
    SolverPreset,
    build_fsb_case,
    create_pipeline,
    load_projection_result_dict,
    normalize_force_coefficients,
    recovery_decision,
    run_manifest,
    alternating_plan,
    write_manifest_run_summary,
)
from NK_resume.metrics import adflow_cmz_to_standard_cm
from surrogate.data import UniformFlowInitializer
from surrogate.evaluation import compute_recovery_endpoint_metrics
from surrogate.inference.backends import FSBPredictorBackend
from surrogate.inference.contracts import FSBPredictorConfig
from surrogate.inference.loading import create_normalizer_from_config, load_experiment_config
from surrogate.nk_resume.collectors import FSBOrdinalModelBatch, load_fsb_ordinal_model_batch
from surrogate.nk_resume.alternating_state import (
    FSBAlternatingSchedulerState,
    write_alternating_scheduler_state,
)
from surrogate.physics.pde.wall_distance import compute_wall_distance
from surrogate.physics.residual import PDEResidualCalculator


ALTERNATING_FSB_NK_EXPERIMENT_SUMMARY_SCHEMA = "alternating_fsb_nk_experiment_summary_v1"


def _metadata(value: Mapping[str, Any] | None) -> dict[str, Any]:
    return {str(key): item for key, item in dict(value or {}).items()}


def _int_tuple(values: Iterable[int] | None) -> tuple[int, ...]:
    if values is None:
        return ()
    return tuple(int(value) for value in values)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().tolist())
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    tmp.replace(path)


def _write_array_lossless(path: Path, value: Any) -> str:
    array = np.asarray(value)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ContractError(f"Cannot persist empty/non-finite array: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.npy")
    np.save(tmp, array, allow_pickle=False)
    tmp.replace(path)
    return str(path)


def _mpi_comm() -> Any:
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


def _comm_bcast(comm: Any, value: Any, *, root: int = 0) -> Any:
    broadcaster = getattr(comm, "bcast", None)
    if not callable(broadcaster):
        return value
    return broadcaster(value, root=int(root))


def _comm_barrier(comm: Any) -> None:
    barrier = getattr(comm, "Barrier", None)
    if callable(barrier):
        barrier()


def _parse_ordinals(text: str) -> tuple[int, ...]:
    values: list[int] = []
    for part in str(text).split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ContractError(f"ordinal range must be increasing: {item}")
            values.extend(range(start, end + 1))
        else:
            values.append(int(item))
    if not values:
        raise ContractError("ordinals must not be empty")
    if any(value < 0 for value in values):
        raise ContractError("ordinals must be non-negative")
    return tuple(values)


def _parse_int_csv(text: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in str(text).split(",") if item.strip())


def _parse_step_cycles(text: str) -> tuple[tuple[int, tuple[int, ...]], ...]:
    entries: list[tuple[int, tuple[int, ...]]] = []
    for raw_entry in str(text).split(";"):
        entry = raw_entry.strip()
        if not entry:
            continue
        step_text, cycles_text = entry.split("=", 1)
        entries.append((int(step_text.strip()), _parse_int_csv(cycles_text)))
    return tuple(entries)


def _path_or_none(value: str | Path | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _tensor(value: Any, *, name: str, device: torch.device) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device)
    if tensor.numel() == 0:
        raise ContractError(f"{name} must not be empty")
    if not torch.isfinite(tensor).all():
        raise ContractError(f"{name} must contain only finite values")
    return tensor


def _batched_tensor(value: Any, *, name: str, device: torch.device) -> torch.Tensor:
    tensor = _tensor(value, name=name, device=device)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4:
        raise ContractError(f"{name} must have shape (B,C,H,W) or (C,H,W)")
    return tensor


def _field_array(value: Any, *, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.ndim == 4:
        if int(array.shape[0]) != 1:
            raise ContractError(f"{name} batch dimension must be 1")
        array = array[0]
    if array.ndim != 3:
        raise ContractError(f"{name} must have shape (C,H,W) or (1,C,H,W)")
    if int(array.shape[0]) not in {4, 5}:
        raise ContractError(f"{name} must have 4 or 5 channels")
    array = np.asarray(array, dtype=np.float64)
    if array.size == 0:
        raise ContractError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} must contain only finite values")
    return array


def _coords_array(value: Any, *, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.ndim == 4:
        if int(array.shape[0]) != 1:
            raise ContractError(f"{name} batch dimension must be 1")
        array = array[0]
    if array.ndim != 3:
        raise ContractError(f"{name} must have shape (C,H,W) or (1,C,H,W)")
    return np.asarray(array, dtype=np.float64)


def _flow_tuple(value: Any) -> tuple[float, ...]:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.ndim >= 2 and int(array.shape[0]) == 1:
        array = array[0]
    array = np.asarray(array, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ContractError("flow_conditions must not be empty")
    return tuple(float(item) for item in array.tolist())


def _benchmark_case_references(
    *,
    cgns_root: str | Path,
    cgns_basename: str,
) -> tuple[str, dict[str, float], dict[str, float], dict[str, Any]]:
    """Resolve a nested Strict Benchmark case and load its formal references."""

    root = Path(cgns_root)
    basename = Path(str(cgns_basename).strip())
    direct = root / basename
    if direct.is_file():
        cgns_path = direct
        relative = basename
    else:
        suffix = "_000_vol.cgns"
        if basename.name.endswith(suffix):
            case_dir = basename.name[: -len(suffix)]
            nested_relative = Path(case_dir) / basename.name
            nested_path = root / nested_relative
        else:
            nested_relative = basename
            nested_path = direct
        if nested_path.is_file():
            relative = nested_relative
            cgns_path = nested_path
        else:
            # Non-benchmark callers may resolve geometry later through another
            # runtime adapter. Keep the generic alternating contract intact.
            return str(basename), {}, {}, {}

    forces_path = cgns_path.parent / "forces.json"
    if not forces_path.is_file():
        return str(relative), {}, {}, {}
    payload = json.loads(forces_path.read_text(encoding="utf-8"))
    flow = dict(payload.get("flow_conditions") or {})
    flow_conditions = {
        "mach": float(flow["Mach"]),
        "alpha": float(flow["AoA"]),
        "reynolds": float(flow["Reynolds"]),
        "temperature": 300.0,
        "area_ref": 1.0,
        "chord_ref": 1.0,
        "reynolds_length": 1.0,
    }
    force_coefficients = normalize_force_coefficients(
        dict(payload.get("force_coefficients") or {})
    )
    if "cmz" in force_coefficients:
        force_coefficients["cm"] = float(
            adflow_cmz_to_standard_cm(force_coefficients.pop("cmz"))
        )
    final_total_residual = float(payload["final_total_residual"])
    final_l2_ratio = float(payload["l2_ratio"])
    if final_l2_ratio <= 0.0:
        raise ContractError(
            f"Benchmark forces.json l2_ratio must be positive: {forces_path}"
        )
    residual_reference = {
        "reference_totalr0": final_total_residual / final_l2_ratio,
        "final_total_residual": final_total_residual,
        "final_l2_ratio": final_l2_ratio,
        "source": "benchmark_current_bundle_forces_json",
        "forces_json_path": str(forces_path.resolve()),
    }
    return str(relative), flow_conditions, force_coefficients, residual_reference


def _target_field(batch: FSBOrdinalModelBatch, *, normalizer: Any) -> np.ndarray | None:
    value = batch.target_field_physical(normalizer=normalizer)
    if value is None:
        return None
    return _field_array(value, name="target_field")


def _field_tensor(
    engine: Any,
    field_value: Any,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    tensor = torch.as_tensor(field_value, dtype=dtype, device=engine.device)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4:
        raise ContractError(f"field must have shape (B,C,H,W) or (C,H,W), got {tuple(tensor.shape)}")
    return tensor


@dataclass(frozen=True)
class AlternatingFSBNKExperimentRequest:
    """Request for a clean full-schedule alternating FSB/NK run."""

    config_path: str | Path
    ordinals: tuple[int, ...]
    output_dir: str | Path
    index_path: str | Path | None = None
    stats_path: str | Path | None = None
    checkpoint_path: str | Path | None = None
    device: str = "cuda"
    use_ema: bool = True
    n_inference_steps: int | None = None
    custom_timesteps: tuple[int, ...] = ()
    eta: float = 0.0
    noise_mode: str = "zeros"
    correction_steps: tuple[int, ...] | str = "all"
    terminal_prediction_step: int | None = None
    precomputed_terminal_state_dir: str | Path | None = None
    final_correction: bool = True
    cgns_root: str | Path = ""
    ranks_per_case: int = 8
    mpi_launcher: str = "auto"
    mpi_omp_threads: int = 1
    transition_solver_preset: str = "nk"
    transition_fixed_cycles: int = 6
    transition_adaptive_cycles: tuple[int, ...] = ()
    transition_adaptive_cycles_by_step: tuple[
        tuple[int, tuple[int, ...]], ...
    ] = ()
    transition_adaptive_threshold: float = 1.0e-4
    transition_l2conv: float | None = None
    transition_time_limit_s: float = 120.0
    transition_nk_switch_tolerance: float = 1.0e-4
    transition_fallback: bool = False
    shadow_fallback: bool = False
    final_solver_preset: str = "nk"
    final_fixed_cycles: int = 6
    final_adaptive_cycles: tuple[int, ...] = ()
    final_adaptive_threshold: float = 1.0e-8
    final_l2conv: float | None = None
    final_time_limit_s: float = 120.0
    total_solver_time_budget_s: float | None = None
    final_nk_switch_tolerance: float = 1.0e-4
    final_progress_gate: bool = False
    progress_gate_min_ank_updates: int = 5
    progress_gate_max_start_ratio: float = 0.50
    progress_gate_confirmation_ank_updates: int = 6
    progress_gate_confirmation_max_start_ratio: float = 0.30
    progress_gate_max_step_ratio: float = 10.0
    progress_gate_max_best_ratio: float = 10.0
    progress_gate_rebound_override_start_ratio: float = 0.01
    progress_gate_surrogate_recovery: bool = False
    l2conv: float = 1.0e-8
    executor: str = "sequential"
    pool_count: int = 0
    ready_timeout_sec: float = 300.0
    submit_timeout_sec: float = 1800.0
    wait_for_manifest_sec: float = 120.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ordinals = _int_tuple(self.ordinals)
        if not ordinals:
            raise ContractError("AlternatingFSBNKExperimentRequest.ordinals must not be empty")
        if any(value < 0 for value in ordinals):
            raise ContractError("AlternatingFSBNKExperimentRequest.ordinals must be non-negative")
        executor = str(self.executor).strip().lower()
        if executor not in {"sequential", "pools", "warm_pools"}:
            raise ContractError(
                "alternating executor must be one of: sequential, pools, warm_pools"
            )
        if int(self.transition_fixed_cycles) <= 0:
            raise ContractError("transition_fixed_cycles must be positive")
        if int(self.final_fixed_cycles) <= 0:
            raise ContractError("final_fixed_cycles must be positive")
        transition_adaptive_cycles = _int_tuple(self.transition_adaptive_cycles)
        transition_adaptive_cycles_by_step = tuple(
            (int(step), _int_tuple(cycles))
            for step, cycles in self.transition_adaptive_cycles_by_step
        )
        final_adaptive_cycles = _int_tuple(self.final_adaptive_cycles)
        for name, cycles in (
            ("transition_adaptive_cycles", transition_adaptive_cycles),
            ("final_adaptive_cycles", final_adaptive_cycles),
        ):
            if any(value <= 0 for value in cycles):
                raise ContractError(f"{name} values must be positive")
            if tuple(sorted(cycles)) != cycles or len(set(cycles)) != len(cycles):
                raise ContractError(f"{name} must be strictly increasing")
        transition_steps = [step for step, _cycles in transition_adaptive_cycles_by_step]
        if any(step <= 0 for step in transition_steps):
            raise ContractError(
                "transition_adaptive_cycles_by_step keys must be positive"
            )
        if len(set(transition_steps)) != len(transition_steps):
            raise ContractError(
                "transition_adaptive_cycles_by_step keys must be unique"
            )
        for step, cycles in transition_adaptive_cycles_by_step:
            if not cycles:
                raise ContractError(
                    f"transition_adaptive_cycles_by_step[{step}] must not be empty"
                )
            if any(value <= 0 for value in cycles):
                raise ContractError(
                    f"transition_adaptive_cycles_by_step[{step}] values must be positive"
                )
            if tuple(sorted(cycles)) != cycles or len(set(cycles)) != len(cycles):
                raise ContractError(
                    f"transition_adaptive_cycles_by_step[{step}] must be strictly increasing"
                )
        if float(self.transition_adaptive_threshold) <= 0.0:
            raise ContractError("transition_adaptive_threshold must be positive")
        if float(self.final_adaptive_threshold) <= 0.0:
            raise ContractError("final_adaptive_threshold must be positive")
        for name in ("transition_l2conv", "final_l2conv"):
            value = getattr(self, name)
            if value is not None and float(value) <= 0.0:
                raise ContractError(f"{name} must be positive when set")
        for name in ("transition_time_limit_s", "final_time_limit_s"):
            if float(getattr(self, name)) <= 0.0:
                raise ContractError(f"{name} must be positive")
        if self.total_solver_time_budget_s is not None:
            if float(self.total_solver_time_budget_s) <= 0.0:
                raise ContractError("total_solver_time_budget_s must be positive when set")
            if not self.final_correction:
                raise ContractError(
                    "total_solver_time_budget_s requires final_correction"
                )
        if int(self.progress_gate_min_ank_updates) <= 0:
            raise ContractError("progress_gate_min_ank_updates must be positive")
        if int(self.progress_gate_confirmation_ank_updates) < 0:
            raise ContractError(
                "progress_gate_confirmation_ank_updates must be non-negative"
            )
        if (
            int(self.progress_gate_confirmation_ank_updates) != 0
            and int(self.progress_gate_confirmation_ank_updates)
            <= int(self.progress_gate_min_ank_updates)
        ):
            raise ContractError(
                "progress_gate_confirmation_ank_updates must exceed min updates"
            )
        for name in (
            "progress_gate_max_start_ratio",
            "progress_gate_confirmation_max_start_ratio",
            "progress_gate_max_step_ratio",
            "progress_gate_max_best_ratio",
            "progress_gate_rebound_override_start_ratio",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ContractError(f"{name} must be positive")
        if self.final_progress_gate and SolverPreset(self.final_solver_preset) != SolverPreset.PROD:
            raise ContractError("final_progress_gate requires final_solver_preset='prod'")
        if self.progress_gate_surrogate_recovery:
            if not self.final_progress_gate:
                raise ContractError(
                    "progress_gate_surrogate_recovery requires final_progress_gate"
                )
            if self.terminal_prediction_step is None:
                raise ContractError(
                    "progress_gate_surrogate_recovery requires terminal_prediction_step"
                )
            if self.total_solver_time_budget_s is None:
                raise ContractError(
                    "progress_gate_surrogate_recovery requires total_solver_time_budget_s"
                )
        for name in (
            "transition_nk_switch_tolerance",
            "final_nk_switch_tolerance",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ContractError(f"{name} must be positive")
        if int(self.ranks_per_case) <= 0:
            raise ContractError("ranks_per_case must be positive")
        if int(self.pool_count) < 0:
            raise ContractError("pool_count must be non-negative")
        if float(self.ready_timeout_sec) <= 0.0:
            raise ContractError("ready_timeout_sec must be positive")
        if float(self.submit_timeout_sec) <= 0.0:
            raise ContractError("submit_timeout_sec must be positive")
        if float(self.wait_for_manifest_sec) <= 0.0:
            raise ContractError("wait_for_manifest_sec must be positive")
        if float(self.l2conv) <= 0.0:
            raise ContractError("l2conv must be positive")
        if self.shadow_fallback and not self.transition_fallback:
            raise ContractError("shadow_fallback requires transition_fallback")
        correction_steps = self.correction_steps
        if not isinstance(correction_steps, str):
            correction_steps = tuple(int(value) for value in correction_steps)
            if any(value <= 0 for value in correction_steps):
                raise ContractError("correction_steps are 1-based and must be positive")
            if len(set(correction_steps)) != len(correction_steps):
                raise ContractError("correction_steps must be unique")
        if self.terminal_prediction_step is not None:
            terminal_prediction_step = int(self.terminal_prediction_step)
            if terminal_prediction_step <= 0:
                raise ContractError("terminal_prediction_step must be positive when set")
            object.__setattr__(
                self,
                "terminal_prediction_step",
                terminal_prediction_step,
            )
        if (
            self.precomputed_terminal_state_dir is not None
            and self.terminal_prediction_step is None
        ):
            raise ContractError(
                "precomputed_terminal_state_dir requires terminal_prediction_step"
            )
        object.__setattr__(self, "ordinals", ordinals)
        object.__setattr__(self, "custom_timesteps", _int_tuple(self.custom_timesteps))
        object.__setattr__(self, "transition_adaptive_cycles", transition_adaptive_cycles)
        object.__setattr__(
            self,
            "transition_adaptive_cycles_by_step",
            transition_adaptive_cycles_by_step,
        )
        object.__setattr__(self, "final_adaptive_cycles", final_adaptive_cycles)
        object.__setattr__(self, "correction_steps", correction_steps)
        object.__setattr__(self, "executor", executor)
        object.__setattr__(self, "metadata", _metadata(self.metadata))


@dataclass(frozen=True)
class AlternatingFSBNKCaseArtifact:
    """Per-case artifact for one alternating NK correction stage."""

    ordinal: int
    case_id: str
    step_number: int
    step_index: int
    state_name: str
    t_current: int
    t_next: int
    scheduler_state_path: str = ""
    pre_field_path: str = ""
    post_field_path: str = ""
    selected_field_path: str = ""
    payload_path: str = ""
    result_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ordinal": self.ordinal,
            "case_id": self.case_id,
            "step_number": self.step_number,
            "step_index": self.step_index,
            "state_name": self.state_name,
            "t_current": self.t_current,
            "t_next": self.t_next,
            "scheduler_state_path": self.scheduler_state_path,
            "pre_field_path": self.pre_field_path,
            "post_field_path": self.post_field_path,
            "selected_field_path": self.selected_field_path,
            "payload_path": self.payload_path,
            "result_path": self.result_path,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class AlternatingFSBNKStageArtifact:
    """One exported and optionally executed alternating correction stage."""

    stage_kind: str
    step_number: int
    step_index: int
    state_name: str
    t_current: int
    t_next: int
    manifest_path: str
    export: ExportResult | None = None
    run: ManifestRunResult | None = None
    cases: tuple[AlternatingFSBNKCaseArtifact, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_kind": self.stage_kind,
            "step_number": self.step_number,
            "step_index": self.step_index,
            "state_name": self.state_name,
            "t_current": self.t_current,
            "t_next": self.t_next,
            "manifest_path": self.manifest_path,
            "export": None if self.export is None else self.export.to_dict(),
            "run": None if self.run is None else self.run.to_dict(),
            "cases": [case.to_dict() for case in self.cases],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class AlternatingFSBNKExperimentResult:
    """Artifacts produced by clean alternating FSB/NK orchestration."""

    output_dir: str
    ordinals: tuple[int, ...]
    executor: str
    transition_count: int
    correction_steps: tuple[int, ...]
    final_correction: bool
    summary_path: str
    stages: tuple[AlternatingFSBNKStageArtifact, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "ordinals": list(self.ordinals),
            "executor": self.executor,
            "transition_count": self.transition_count,
            "correction_steps": list(self.correction_steps),
            "final_correction": self.final_correction,
            "summary_path": self.summary_path,
            "stages": [stage.to_dict() for stage in self.stages],
            "metadata": dict(self.metadata),
        }


@dataclass
class _AlternatingContext:
    batch: FSBOrdinalModelBatch
    geometry: torch.Tensor
    flow_conditions: torch.Tensor
    coords: torch.Tensor
    x1: torch.Tensor
    x_t: torch.Tensor
    latest_field: np.ndarray | None = None
    shadow_x_t: torch.Tensor | None = None
    shadow_source_step: int | None = None
    terminal_bridge_x_t: torch.Tensor | None = None
    terminal_bridge_step_index: int | None = None


def _build_backend(request: AlternatingFSBNKExperimentRequest) -> FSBPredictorBackend:
    normalizer = None
    if request.stats_path is not None:
        config = load_experiment_config(request.config_path)
        config.data.stats_path = str(request.stats_path)
        normalizer = create_normalizer_from_config(config)
    return FSBPredictorBackend(
        FSBPredictorConfig(
            config_path=str(request.config_path),
            checkpoint_path=_path_or_none(request.checkpoint_path),
            device=request.device,
            use_ema=bool(request.use_ema),
            n_inference_steps=request.n_inference_steps,
            custom_timesteps=list(request.custom_timesteps) if request.custom_timesteps else None,
            eta=float(request.eta),
            noise_mode=str(request.noise_mode),
        ),
        normalizer=normalizer,
    )


def _load_batches(request: AlternatingFSBNKExperimentRequest) -> tuple[FSBOrdinalModelBatch, ...]:
    return tuple(
        load_fsb_ordinal_model_batch(
            config_path=request.config_path,
            ordinal=ordinal,
            index_path=request.index_path,
            stats_path=request.stats_path,
            checkpoint_path=request.checkpoint_path,
        )
        for ordinal in request.ordinals
    )


def _initial_field(
    *,
    backend: FSBPredictorBackend,
    batch: FSBOrdinalModelBatch,
) -> torch.Tensor:
    device = torch.device(backend.device)
    flow_conditions = _tensor(batch.flow_conditions, name="flow_conditions", device=device)
    if flow_conditions.ndim == 1:
        flow_conditions = flow_conditions.unsqueeze(0)
    coords = _batched_tensor(batch.coords, name="coords", device=device)
    initializer = UniformFlowInitializer(
        normalizer=backend.normalizer,
        device=device,
    )
    return initializer.generate_uniform_field(
        flow_conditions=flow_conditions,
        spatial_shape=(int(coords.shape[-2]), int(coords.shape[-1])),
        coords=coords,
    )


def _plan(
    request: AlternatingFSBNKExperimentRequest,
    *,
    transition_adaptive_cycles: tuple[int, ...] | None = None,
):
    transition_cycles = (
        request.transition_adaptive_cycles
        if transition_adaptive_cycles is None
        else transition_adaptive_cycles
    )
    if transition_cycles:
        transition_work = NKWorkPlan.adaptive(
            transition_cycles,
            threshold=float(request.transition_adaptive_threshold),
            name="alternating_transition",
            solver_preset=SolverPreset(request.transition_solver_preset),
        )
    elif SolverPreset(request.transition_solver_preset) == SolverPreset.PROD:
        transition_work = NKWorkPlan.ank_nk(
            max_work=int(request.transition_fixed_cycles),
            time_limit_s=float(request.transition_time_limit_s),
            nk_switch_tolerance=float(request.transition_nk_switch_tolerance),
        )
    else:
        transition_work = NKWorkPlan.fixed(
            int(request.transition_fixed_cycles),
            solver_preset=SolverPreset(request.transition_solver_preset),
        )
    if request.final_adaptive_cycles:
        final_work = NKWorkPlan.adaptive(
            request.final_adaptive_cycles,
            threshold=float(request.final_adaptive_threshold),
            name="alternating_final",
            solver_preset=SolverPreset(request.final_solver_preset),
        )
    elif SolverPreset(request.final_solver_preset) == SolverPreset.PROD:
        final_work = NKWorkPlan.ank_nk(
            max_work=int(request.final_fixed_cycles),
            time_limit_s=float(request.final_time_limit_s),
            nk_switch_tolerance=float(request.final_nk_switch_tolerance),
        )
    else:
        final_work = NKWorkPlan.fixed(
            int(request.final_fixed_cycles),
            solver_preset=SolverPreset(request.final_solver_preset),
        )
    if request.final_progress_gate:
        final_work = replace(
            final_work,
            metadata={
                **final_work.metadata,
                "progress_gate": {
                    "min_ank_updates": int(request.progress_gate_min_ank_updates),
                    "max_start_ratio": float(request.progress_gate_max_start_ratio),
                    "confirmation_ank_updates": int(
                        request.progress_gate_confirmation_ank_updates
                    ),
                    "confirmation_max_start_ratio": float(
                        request.progress_gate_confirmation_max_start_ratio
                    ),
                    "max_step_ratio": float(request.progress_gate_max_step_ratio),
                    "max_best_ratio": float(request.progress_gate_max_best_ratio),
                    "rebound_override_start_ratio": float(
                        request.progress_gate_rebound_override_start_ratio
                    ),
                },
            },
        )
    return alternating_plan(
        transition_work=transition_work,
        final_work=final_work,
    )


def _transition_cycles_for_step(
    request: AlternatingFSBNKExperimentRequest,
    step_number: int,
) -> tuple[int, ...]:
    cycles_by_step = dict(request.transition_adaptive_cycles_by_step)
    return cycles_by_step.get(int(step_number), request.transition_adaptive_cycles)


def _resolve_timesteps(
    backend: FSBPredictorBackend,
    request: AlternatingFSBNKExperimentRequest,
) -> torch.Tensor:
    timesteps = backend.engine._resolve_timesteps(
        list(request.custom_timesteps) if request.custom_timesteps else None
    )
    if int(timesteps.numel()) < 2:
        raise ContractError("alternating FSB/NK requires at least one FSB transition")
    return timesteps.to(device=torch.device(backend.device), dtype=torch.long)


def _resolve_correction_steps(
    value: tuple[int, ...] | str,
    *,
    transition_count: int,
) -> tuple[int, ...]:
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "all":
            steps = tuple(range(1, int(transition_count) + 1))
        elif not text:
            steps = ()
        else:
            steps = _parse_int_csv(text)
    else:
        steps = tuple(int(item) for item in value)
    bad = [item for item in steps if item < 1 or item > int(transition_count)]
    if bad:
        raise ContractError(
            "correction_steps are 1-based FSB transition numbers; "
            f"out of range for {transition_count} transitions: {bad}"
        )
    return tuple(sorted(set(steps)))


def _prepare_contexts(
    *,
    backend: FSBPredictorBackend,
    batches: tuple[FSBOrdinalModelBatch, ...],
    timesteps: torch.Tensor,
) -> tuple[_AlternatingContext, ...]:
    device = torch.device(backend.device)
    contexts: list[_AlternatingContext] = []
    for batch in batches:
        geometry = _tensor(batch.geometry, name="geometry", device=device)
        if geometry.ndim == 1:
            geometry = geometry.unsqueeze(0)
        flow_conditions = _tensor(batch.flow_conditions, name="flow_conditions", device=device)
        if flow_conditions.ndim == 1:
            flow_conditions = flow_conditions.unsqueeze(0)
        coords = _batched_tensor(batch.coords, name="coords", device=device)
        x1 = _initial_field(backend=backend, batch=batch)
        x_t = backend.engine._initial_sample(x1, int(timesteps[0].item()))
        contexts.append(
            _AlternatingContext(
                batch=batch,
                geometry=geometry,
                flow_conditions=flow_conditions,
                coords=coords,
                x1=x1,
                x_t=x_t,
            )
        )
    return tuple(contexts)


def _build_case(
    *,
    request: AlternatingFSBNKExperimentRequest,
    batch: FSBOrdinalModelBatch,
    target_normalizer: Any,
    field_value: Any,
    state_name: str,
    step_index: int,
    step_number: int,
    stage_kind: str,
) -> ResumeCase:
    if not str(batch.cgns_basename).strip():
        raise ContractError("alternating case collection requires cgns_basename")
    (
        cgns_basename,
        flow_conditions_dict,
        force_coefficients,
        residual_reference,
    ) = _benchmark_case_references(
        cgns_root=request.cgns_root,
        cgns_basename=batch.cgns_basename,
    )
    suffix = "final" if state_name == "final" else f"step{int(step_number):03d}"
    case_id = f"nk_resume_ordinal{batch.ordinal:04d}_fsb_alternating_{suffix}"
    return build_fsb_case(
        case_id=case_id,
        cgns_basename=cgns_basename,
        prediction_field=_field_array(field_value, name=f"{stage_kind} prediction"),
        state_name=state_name,
        step_index=int(step_index),
        cgns_root=request.cgns_root,
        flow_conditions=_flow_tuple(batch.flow_conditions),
        flow_conditions_dict=flow_conditions_dict,
        source_info={
            **batch.source_info,
            "collector": "run_alternating_fsb_nk_experiment",
        },
        options_version=2,
        l2conv=float(
            request.transition_l2conv
            if stage_kind == "transition" and request.transition_l2conv is not None
            else request.final_l2conv
            if stage_kind == "final" and request.final_l2conv is not None
            else request.l2conv
        ),
        ranks_per_case=int(request.ranks_per_case),
        mpi_launcher=request.mpi_launcher,
        mpi_omp_threads=int(request.mpi_omp_threads),
        ground_truth_field=_target_field(batch, normalizer=target_normalizer),
        coords_center=_coords_array(batch.coords_center, name="coords_center"),
        coords_vertex=_coords_array(batch.coords_vertex, name="coords_vertex"),
        force_coefficients=force_coefficients,
        residual_reference=residual_reference,
        output_dir=Path(request.output_dir) / "cases",
        ordinal=batch.ordinal,
        dataset_index=batch.ordinal,
        config_path=batch.config_path,
        checkpoint_path=batch.checkpoint_path,
        stats_path=batch.stats_path,
        device=request.device,
        inference_steps=request.n_inference_steps,
        custom_timesteps=request.custom_timesteps,
        model_metadata={
            **batch.metadata,
            "collector": "run_alternating_fsb_nk_experiment",
        },
        prediction_metadata={
            "collector": "run_alternating_fsb_nk_experiment",
            "stage_kind": stage_kind,
            "state": state_name,
            "step_index": int(step_index),
            "step_number": int(step_number),
        },
        runtime_metadata={
            **request.metadata,
            "entrypoint": "run_alternating_fsb_nk_experiment",
        },
    )


def _predict_transition(
    *,
    engine: Any,
    context: _AlternatingContext,
    timesteps: torch.Tensor,
    step_index: int,
    x_t: torch.Tensor | None = None,
) -> tuple[np.ndarray, torch.Tensor, FSBAlternatingSchedulerState]:
    sample = context.x_t if x_t is None else x_t
    t_current = int(timesteps[step_index].item())
    t_next = int(timesteps[step_index + 1].item())
    t_batch = torch.full(
        (sample.shape[0],),
        t_current,
        device=engine.device,
        dtype=torch.long,
    )
    with torch.no_grad():
        model_output = engine._predict_model(
            noisy_fields=sample,
            timesteps=t_batch,
            geometry=context.geometry,
            flow_conditions=context.flow_conditions,
            coords=context.coords,
        )
        pred_x0 = engine.i2sb_scheduler.reconstruct_x0(sample, model_output, t_batch)
        if engine.project_x0_to_physical_bounds:
            pred_x0 = engine._project_x0_to_physical_bounds(pred_x0)
        physical = engine._physical_from_norm(pred_x0)
        scheduler_state = FSBAlternatingSchedulerState(
            resolved_timesteps=timesteps.detach().cpu(),
            target_step=int(step_index),
            x_t_before_step=sample.detach().cpu(),
            x1_norm=context.x1.detach().cpu(),
            t_current=t_current,
            t_next=t_next,
            eta=float(engine.eta),
            noise_mode=str(engine.noise_mode),
            metadata={
                "ordinal": context.batch.ordinal,
                "step_number": int(step_index) + 1,
                "stage_kind": "transition",
            },
        )
    return _field_array(physical, name="transition physical x0"), pred_x0, scheduler_state


def _advance_context(
    *,
    engine: Any,
    context: _AlternatingContext,
    timesteps: torch.Tensor,
    step_index: int,
    x0_norm: torch.Tensor,
    field_physical: np.ndarray,
) -> None:
    t_current = int(timesteps[step_index].item())
    t_next = int(timesteps[step_index + 1].item())
    with torch.no_grad():
        context.x_t = engine.i2sb_scheduler.step_from_x0(
            timestep=t_current,
            x0=x0_norm,
            x1=context.x1,
            sample=context.x_t,
            timestep_next=t_next,
            eta=float(engine.eta),
        )
    context.latest_field = np.asarray(field_physical, dtype=np.float64)


def _load_precomputed_terminal_states(
    *,
    request: AlternatingFSBNKExperimentRequest,
    backend: Any,
    contexts: tuple[_AlternatingContext, ...],
    timesteps: torch.Tensor,
) -> None:
    terminal_prediction_step = int(request.terminal_prediction_step or 0)
    step_index = terminal_prediction_step - 1
    state_root = Path(request.precomputed_terminal_state_dir or "")
    for context in contexts:
        ordinal = int(context.batch.ordinal)
        ordinal_dir = state_root / f"ordinal{ordinal:04d}"
        field_value = np.load(ordinal_dir / "fsb_x0.npy", allow_pickle=False)
        bridge_value = np.load(
            ordinal_dir / "bridge_latent_t40.npy",
            allow_pickle=False,
        )
        field_tensor = _field_tensor(
            backend.engine,
            field_value,
            dtype=context.x_t.dtype,
        )
        bridge_tensor = _field_tensor(
            backend.engine,
            bridge_value,
            dtype=context.x_t.dtype,
        )
        if tuple(field_tensor.shape) != tuple(context.x_t.shape):
            raise ContractError(
                f"precomputed fsb_x0 shape mismatch for ordinal {ordinal}: "
                f"{tuple(field_tensor.shape)} != {tuple(context.x_t.shape)}"
            )
        if tuple(bridge_tensor.shape) != tuple(context.x_t.shape):
            raise ContractError(
                f"precomputed t40 latent shape mismatch for ordinal {ordinal}: "
                f"{tuple(bridge_tensor.shape)} != {tuple(context.x_t.shape)}"
            )
        context.terminal_bridge_x_t = bridge_tensor.detach().clone()
        context.terminal_bridge_step_index = step_index
        context.x_t = backend.engine._norm_from_physical(field_tensor)
        context.latest_field = np.asarray(field_value, dtype=np.float64)


def _write_field(path: Path, field_value: Any) -> str:
    return _write_array_lossless(path, np.asarray(field_value, dtype=np.float64))


def _run_manifest_for_stage(
    *,
    request: AlternatingFSBNKExperimentRequest,
    comm: Any,
    manifest_path: str,
    summary_path: Path,
    resident_controller: ResidentWarmPoolController | None = None,
) -> ManifestRunResult:
    manifest_path = str(_comm_bcast(comm, manifest_path, root=0))
    _comm_barrier(comm)
    if resident_controller is not None:
        execution = resident_controller.project(
            manifest_path,
            output_dir=summary_path.parent / f"{summary_path.stem}.resident_runtime",
        )
        result_dicts = [
            load_projection_result_dict(result_path)
            for result_path in execution.result_paths
        ]
        return write_manifest_run_summary(
            manifest_path=manifest_path,
            executor=request.executor,
            execution=execution,
            result_dicts=result_dicts,
            summary_path=summary_path,
        )
    kwargs: dict[str, Any] = {
        "executor": request.executor,
        "ranks_per_case": int(request.ranks_per_case),
        "summary_path": summary_path,
    }
    if request.executor == "warm_pools":
        kwargs.update(
            {
                "pool_count": int(request.pool_count) or None,
                "mpi_launcher": str(request.mpi_launcher),
                "mpi_omp_threads": int(request.mpi_omp_threads),
                "runtime_output_dir": summary_path.parent
                / f"{summary_path.stem}.warm_runtime",
                "ready_timeout_sec": float(request.ready_timeout_sec),
                "submit_timeout_sec": float(request.submit_timeout_sec),
                "wait_for_manifest_sec": float(request.wait_for_manifest_sec),
            }
        )
    return run_manifest(manifest_path, **kwargs)


def _wait_for_nonprimary_stages(
    *,
    request: AlternatingFSBNKExperimentRequest,
    comm: Any,
    stage_specs: tuple[dict[str, Any], ...],
    output_dir: Path,
) -> AlternatingFSBNKExperimentResult:
    stages: list[AlternatingFSBNKStageArtifact] = []
    for spec in stage_specs:
        step_number = int(spec["step_number"])
        state_name = str(spec["state_name"])
        summary_path = output_dir / f"{state_name}_step_{step_number:03d}.{request.executor}.run_summary.json"
        run_result = _run_manifest_for_stage(
            request=request,
            comm=comm,
            manifest_path="",
            summary_path=summary_path,
        )
        stages.append(
            AlternatingFSBNKStageArtifact(
                stage_kind=str(spec["stage_kind"]),
                step_number=step_number,
                step_index=int(spec["step_index"]),
                state_name=state_name,
                t_current=int(spec["t_current"]),
                t_next=int(spec["t_next"]),
                manifest_path=run_result.manifest_path,
                run=run_result,
                metadata={"primary": False},
            )
        )
    summary_path = output_dir / "alternating_fsb_nk_experiment_summary.json"
    return AlternatingFSBNKExperimentResult(
        output_dir=str(output_dir),
        ordinals=request.ordinals,
        executor=request.executor,
        transition_count=int(stage_specs[-1]["transition_count"]) if stage_specs else 0,
        correction_steps=tuple(int(v) for v in stage_specs[0].get("correction_steps", ())) if stage_specs else (),
        final_correction=bool(request.final_correction),
        summary_path=str(summary_path),
        stages=tuple(stages),
        metadata={"primary": False},
    )


def _post_fields_from_run(
    *,
    cases: tuple[ResumeCase, ...],
    run_result: ManifestRunResult,
    state_name: str,
) -> tuple[tuple[np.ndarray, ...], tuple[str, ...]]:
    if len(cases) != len(run_result.result_paths):
        raise ContractError(
            f"alternating run result count mismatch: cases={len(cases)}, "
            f"results={len(run_result.result_paths)}"
        )
    fields: list[np.ndarray] = []
    post_paths: list[str] = []
    for case, result_path in zip(cases, run_result.result_paths):
        result = load_projection_result_dict(result_path)
        if str(result.get("case_id") or "") != case.case_id:
            raise ContractError(
                f"alternating result case_id does not match {case.case_id!r}: "
                f"{result.get('case_id')!r}"
            )
        stage = next(
            item
            for item in result["stages"]
            if str(item.get("name") or "").strip().lower() == state_name
        )
        post_field_path = str(stage["output_paths"]["post_field"])
        field_value = np.load(post_field_path, allow_pickle=False)
        fields.append(_field_array(field_value, name=f"{state_name} post field"))
        post_paths.append(post_field_path)
    return tuple(fields), tuple(post_paths)


def _solver_wall_secs_from_run(
    *,
    cases: tuple[ResumeCase, ...],
    run_result: ManifestRunResult,
    state_name: str,
) -> tuple[float, ...]:
    if len(cases) != len(run_result.result_paths):
        raise ContractError(
            f"alternating solver timing count mismatch: cases={len(cases)}, "
            f"results={len(run_result.result_paths)}"
        )
    values: list[float] = []
    for case, result_path in zip(cases, run_result.result_paths):
        result = load_projection_result_dict(result_path)
        if str(result.get("case_id") or "") != case.case_id:
            raise ContractError(
                f"alternating timing case_id does not match {case.case_id!r}: "
                f"{result.get('case_id')!r}"
            )
        stage = next(
            item
            for item in result["stages"]
            if str(item.get("name") or "").strip().lower() == state_name
        )
        solver_wall_sec = float(stage["timing"]["solver_wall_sec"])
        if not np.isfinite(solver_wall_sec) or solver_wall_sec < 0.0:
            raise ContractError(
                f"Invalid solver_wall_sec for {case.case_id}: {solver_wall_sec}"
            )
        values.append(solver_wall_sec)
    return tuple(values)


def _progress_gates_from_run(
    *,
    cases: tuple[ResumeCase, ...],
    run_result: ManifestRunResult,
    state_name: str,
) -> tuple[dict[str, Any], ...]:
    if len(cases) != len(run_result.result_paths):
        raise ContractError(
            f"alternating progress-gate count mismatch: cases={len(cases)}, "
            f"results={len(run_result.result_paths)}"
        )
    records: list[dict[str, Any]] = []
    for case, result_path in zip(cases, run_result.result_paths):
        result = load_projection_result_dict(result_path)
        if str(result.get("case_id") or "") != case.case_id:
            raise ContractError(
                f"alternating progress-gate case_id does not match {case.case_id!r}: "
                f"{result.get('case_id')!r}"
            )
        stage = next(
            item
            for item in result["stages"]
            if str(item.get("name") or "").strip().lower() == state_name
        )
        gate = dict(stage["metrics"]["solver_work"].get("progress_gate") or {})
        if not gate:
            raise ContractError(
                f"Missing solver-internal progress gate for {case.case_id}"
            )
        records.append(gate)
    return tuple(records)


def _configure_fallback_calculator(device: str) -> PDEResidualCalculator:
    calculator = PDEResidualCalculator(
        backend="torch",
        viscosity_mode="laminar+SA",
        residual_norm_mode="standard",
        weighting="uniform",
        device=device,
        gradient_method="adflow_6pt",
    )
    backend = calculator._calc
    backend.residual_operator_use_dissipation_continuation = True
    backend.residual_operator_diss_cont_magnitude = 2.0
    backend.residual_operator_diss_cont_midpoint = 20.0
    backend.residual_operator_diss_cont_sharpness = 3.0
    backend.residual_operator_total_r = 1.0
    backend.residual_operator_total_r0 = 1.0
    return calculator


def _native_history(stage_metrics: Mapping[str, Any]) -> tuple[float, ...]:
    return tuple(
        float(row["total_r"])
        for call in stage_metrics["adflow_convergence_history"]["calls"]
        for row in call["history"]["rows"]
        if row.get("total_r") is not None
    )


def _evaluate_context_fields(
    *,
    calculator: PDEResidualCalculator,
    contexts: tuple[_AlternatingContext, ...],
    states: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    coords = {
        "center": np.stack(
            [
                _coords_array(context.batch.coords_center, name="coords_center")
                for context in contexts
            ]
        ),
        "vertex": np.stack(
            [
                _coords_array(context.batch.coords_vertex, name="coords_vertex")
                for context in contexts
            ]
        ),
    }
    flow = np.stack([_flow_tuple(context.batch.flow_conditions) for context in contexts])
    wall_distance = compute_wall_distance(
        torch.as_tensor(
            coords["center"], device=calculator.device, dtype=torch.float64
        ),
        torch.as_tensor(
            coords["vertex"], device=calculator.device, dtype=torch.float64
        ),
        method="nearest_wall_segment",
        compute_dtype=torch.float64,
    )
    first_state = next(iter(states.values()))
    with torch.no_grad():
        return compute_recovery_endpoint_metrics(
            calculator,
            dict(states),
            coords,
            flow,
            residual_kwargs={
                "weights": {
                    "continuity": 1.0,
                    "momentum_x": 1.0,
                    "momentum_y": 1.0,
                    "energy": 1.0,
                    "turbulence": 1.0,
                },
                "wall_layers": int(first_state.shape[-2]),
                "wall_distance": wall_distance,
            },
            dtype=torch.float64,
        )


def _select_transition_fields(
    *,
    calculator: PDEResidualCalculator,
    contexts: tuple[_AlternatingContext, ...],
    cases: tuple[ResumeCase, ...],
    pre_fields: tuple[np.ndarray, ...],
    post_fields: tuple[np.ndarray, ...],
    run_result: ManifestRunResult,
    state_name: str = "denoise",
) -> tuple[tuple[np.ndarray, ...], tuple[dict[str, Any], ...]]:
    states = {
        "surrogate": np.stack(pre_fields),
        "recovery": np.stack(post_fields),
        # The endpoint API requires a reference state to define optional error
        # fields. Recovery acceptance uses only residuals, forces, and the
        # native trajectory, so the deployment path deliberately supplies the
        # pre-correction field rather than a hidden CFD target.
        "reference": np.stack(pre_fields),
    }
    evaluated = _evaluate_context_fields(
        calculator=calculator,
        contexts=contexts,
        states=states,
    )

    selected: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    for index, (case, result_path, pre_field, post_field) in enumerate(
        zip(cases, run_result.result_paths, pre_fields, post_fields)
    ):
        result = load_projection_result_dict(result_path)
        stage = next(
            item
            for item in result["stages"]
            if str(item.get("name") or "").strip().lower() == state_name
        )
        metrics = stage["metrics"]
        solver_work = metrics["solver_work"]
        pre_record = evaluated["states"]["surrogate"]
        post_record = evaluated["states"]["recovery"]
        post_forces = post_record["forces"]
        decision = recovery_decision(
            surrogate_state=pre_field,
            recovered_state=post_field,
            surrogate_torch_residual=float(pre_record["totalR"][index]),
            recovered_torch_residual=float(post_record["totalR"][index]),
            native_residual_history=_native_history(metrics),
            recovered_forces={
                name: float(post_forces[name][index])
                for name in ("CL", "CD", "Cm", "CDp", "CDv")
            },
            termination=str(solver_work["termination"]),
        )
        selected.append(post_field if decision.accepted else pre_field)
        records.append(
            {
                "case_id": case.case_id,
                "ordinal": int(contexts[index].batch.ordinal),
                **decision.to_dict(),
            }
        )
    return tuple(selected), tuple(records)


def _select_shadow_transition_fields(
    *,
    calculator: PDEResidualCalculator,
    contexts: tuple[_AlternatingContext, ...],
    corrected_fields: tuple[np.ndarray, ...],
    shadow_fields: tuple[np.ndarray, ...],
    maximum_corrected_over_shadow_residual: float = 2.0,
) -> tuple[tuple[np.ndarray, ...], tuple[dict[str, Any], ...]]:
    """Select the next FSB state using a broad reference-free shadow guard."""

    states = {
        "surrogate": np.stack(shadow_fields),
        "recovery": np.stack(corrected_fields),
        "reference": np.stack(shadow_fields),
    }
    evaluated = _evaluate_context_fields(
        calculator=calculator,
        contexts=contexts,
        states=states,
    )
    shadow_record = evaluated["states"]["surrogate"]
    corrected_record = evaluated["states"]["recovery"]
    corrected_forces = corrected_record["forces"]
    selected: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    for index, (context, corrected, shadow) in enumerate(
        zip(contexts, corrected_fields, shadow_fields)
    ):
        shadow_residual = float(shadow_record["totalR"][index])
        corrected_residual = float(corrected_record["totalR"][index])
        if not np.isfinite(shadow_residual) or shadow_residual <= 0.0:
            raise ContractError("shadow Torch residual must be finite and positive")
        ratio = corrected_residual / shadow_residual
        forces = {
            name: float(corrected_forces[name][index])
            for name in ("CL", "CD", "Cm", "CDp", "CDv")
        }
        accepted = True
        reason = "corrected_branch_accepted"
        if not np.isfinite(corrected).all():
            accepted = False
            reason = "nonfinite_corrected_branch"
        elif np.any(corrected[..., 0, :, :] <= 0.0):
            accepted = False
            reason = "nonpositive_corrected_density"
        elif np.any(corrected[..., 3, :, :] <= 0.0):
            accepted = False
            reason = "nonpositive_corrected_pressure"
        elif not np.isfinite(corrected_residual):
            accepted = False
            reason = "nonfinite_corrected_residual"
        elif ratio > float(maximum_corrected_over_shadow_residual):
            accepted = False
            reason = "corrected_residual_severe_rebound"
        elif not all(np.isfinite(value) for value in forces.values()):
            accepted = False
            reason = "nonfinite_corrected_force"
        elif forces["CD"] <= 0.0:
            accepted = False
            reason = "nonpositive_corrected_drag"
        elif forces["CDv"] < 0.0:
            accepted = False
            reason = "negative_corrected_viscous_drag"
        selected.append(corrected if accepted else shadow)
        records.append(
            {
                "ordinal": int(context.batch.ordinal),
                "accepted": accepted,
                "reason": reason,
                "selected_branch": "corrected" if accepted else "shadow_surrogate",
                "shadow_torch_residual": shadow_residual,
                "corrected_torch_residual": corrected_residual,
                "corrected_over_shadow_residual": ratio,
                "maximum_corrected_over_shadow_residual": float(
                    maximum_corrected_over_shadow_residual
                ),
                "corrected_forces": forces,
            }
        )
    return tuple(selected), tuple(records)


def _merge_case_artifacts(
    artifacts: tuple[AlternatingFSBNKCaseArtifact, ...],
    *,
    export: ExportResult,
    run_result: ManifestRunResult,
    post_field_paths: tuple[str, ...],
    selected_field_paths: tuple[str, ...] = (),
    metadata_by_case: tuple[Mapping[str, Any], ...] = (),
) -> tuple[AlternatingFSBNKCaseArtifact, ...]:
    out: list[AlternatingFSBNKCaseArtifact] = []
    for index, artifact in enumerate(artifacts):
        out.append(
            AlternatingFSBNKCaseArtifact(
                ordinal=artifact.ordinal,
                case_id=artifact.case_id,
                step_number=artifact.step_number,
                step_index=artifact.step_index,
                state_name=artifact.state_name,
                t_current=artifact.t_current,
                t_next=artifact.t_next,
                scheduler_state_path=artifact.scheduler_state_path,
                pre_field_path=artifact.pre_field_path,
                post_field_path=post_field_paths[index] if index < len(post_field_paths) else "",
                selected_field_path=(
                    selected_field_paths[index]
                    if index < len(selected_field_paths)
                    else post_field_paths[index]
                    if index < len(post_field_paths)
                    else ""
                ),
                payload_path=export.payload_paths[index] if index < len(export.payload_paths) else "",
                result_path=run_result.result_paths[index] if index < len(run_result.result_paths) else "",
                metadata={
                    **artifact.metadata,
                    **(
                        dict(metadata_by_case[index])
                        if index < len(metadata_by_case)
                        else {}
                    ),
                },
            )
        )
    return tuple(out)


def _stage_specs(
    *,
    timesteps: torch.Tensor,
    correction_steps: tuple[int, ...],
    final_correction: bool,
) -> tuple[dict[str, Any], ...]:
    transition_count = int(timesteps.numel()) - 1
    specs: list[dict[str, Any]] = []
    for step_number in correction_steps:
        step_index = int(step_number) - 1
        specs.append(
            {
                "stage_kind": "transition",
                "step_number": int(step_number),
                "step_index": step_index,
                "state_name": "denoise",
                "t_current": int(timesteps[step_index].item()),
                "t_next": int(timesteps[step_index + 1].item()),
                "transition_count": transition_count,
                "correction_steps": list(correction_steps),
            }
        )
    if final_correction:
        specs.append(
            {
                "stage_kind": "final",
                "step_number": transition_count + 1,
                "step_index": transition_count,
                "state_name": "final",
                "t_current": 0,
                "t_next": 0,
                "transition_count": transition_count,
                "correction_steps": list(correction_steps),
            }
        )
    return tuple(specs)


def _run_alternating_fsb_nk_experiment(
    request: AlternatingFSBNKExperimentRequest,
    *,
    resident_controller: ResidentWarmPoolController | None = None,
) -> AlternatingFSBNKExperimentResult:
    """Run a clean FSB schedule with NK feedback after selected transitions."""

    output_dir = Path(request.output_dir)
    comm = _mpi_comm() if request.executor == "pools" else None
    is_primary = _comm_rank(comm) == 0
    if is_primary:
        output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "alternating_fsb_nk_experiment_summary.json"

    default_plan = _plan(request)
    stage_specs: tuple[dict[str, Any], ...] = ()
    if is_primary:
        backend = _build_backend(request)
        batches = _load_batches(request)
        timesteps = _resolve_timesteps(backend, request)
        transition_count = int(timesteps.numel()) - 1
        correction_steps = _resolve_correction_steps(
            request.correction_steps,
            transition_count=transition_count,
        )
        if request.shadow_fallback and any(
            step_number >= transition_count for step_number in correction_steps
        ):
            raise ContractError(
                "shadow_fallback requires one later FSB transition after every correction"
            )
        if request.terminal_prediction_step is not None:
            terminal_prediction_step = int(request.terminal_prediction_step)
            if terminal_prediction_step > transition_count:
                raise ContractError(
                    "terminal_prediction_step exceeds the resolved FSB transition count"
                )
            if any(
                step_number >= terminal_prediction_step
                for step_number in correction_steps
            ):
                raise ContractError(
                    "all correction_steps must precede terminal_prediction_step"
                )
        contexts = _prepare_contexts(backend=backend, batches=batches, timesteps=timesteps)
        if request.precomputed_terminal_state_dir is not None:
            if correction_steps:
                raise ContractError(
                    "precomputed terminal states require correction_steps=()"
                )
            _load_precomputed_terminal_states(
                request=request,
                backend=backend,
                contexts=contexts,
                timesteps=timesteps,
            )
        stage_specs = _stage_specs(
            timesteps=timesteps,
            correction_steps=correction_steps,
            final_correction=bool(request.final_correction),
        )
    else:
        backend = None
        batches = ()
        timesteps = None
        transition_count = 0
        correction_steps = ()
        contexts = ()

    stage_specs = tuple(_comm_bcast(comm, stage_specs, root=0))
    if not is_primary:
        return _wait_for_nonprimary_stages(
            request=request,
            comm=comm,
            stage_specs=stage_specs,
            output_dir=output_dir,
        )

    if backend is None or timesteps is None:
        raise ContractError("primary alternating run has no backend or timesteps")
    fallback_calculator = (
        _configure_fallback_calculator(request.device)
        if request.transition_fallback or request.progress_gate_surrogate_recovery
        else None
    )
    stage_by_step = {
        (str(spec["stage_kind"]), int(spec["step_number"])): spec for spec in stage_specs
    }
    state_dir = output_dir / "scheduler_state"
    field_dir = output_dir / "fields"
    stages: list[AlternatingFSBNKStageArtifact] = []
    shadow_fallback_records: list[dict[str, Any]] = []
    progress_gate_endpoint_records: list[dict[str, Any]] = []
    solver_time_spent_by_ordinal = {
        int(context.batch.ordinal): 0.0 for context in contexts
    }
    solver_time_budget_audit: dict[int, dict[str, Any]] = {
        int(context.batch.ordinal): {
            "ordinal": int(context.batch.ordinal),
            "transition_solver_wall_sec": 0.0,
            "final_requested_time_limit_s": float(request.final_time_limit_s),
        }
        for context in contexts
    }

    prediction_step_indices = (
        ()
        if request.precomputed_terminal_state_dir is not None
        else range(transition_count)
    )
    for step_index in prediction_step_indices:
        step_number = step_index + 1
        predicted: list[tuple[np.ndarray, torch.Tensor, FSBAlternatingSchedulerState]] = []
        for context in contexts:
            predicted.append(
                _predict_transition(
                    engine=backend.engine,
                    context=context,
                    timesteps=timesteps,
                    step_index=step_index,
                )
            )

        pending_indices = [
            index
            for index, context in enumerate(contexts)
            if context.shadow_x_t is not None
        ]
        if pending_indices:
            pending_contexts = tuple(contexts[index] for index in pending_indices)
            shadow_predicted = tuple(
                _predict_transition(
                    engine=backend.engine,
                    context=contexts[index],
                    timesteps=timesteps,
                    step_index=step_index,
                    x_t=contexts[index].shadow_x_t,
                )
                for index in pending_indices
            )
            selected_shadow_fields, records = _select_shadow_transition_fields(
                calculator=fallback_calculator,
                contexts=pending_contexts,
                corrected_fields=tuple(predicted[index][0] for index in pending_indices),
                shadow_fields=tuple(item[0] for item in shadow_predicted),
            )
            for local_index, (context_index, record) in enumerate(
                zip(pending_indices, records)
            ):
                context = contexts[context_index]
                source_step = int(context.shadow_source_step or 0)
                if step_number != source_step + 1:
                    raise ContractError(
                        "shadow fallback must be evaluated on the next FSB transition"
                    )
                corrected_path = _write_field(
                    field_dir
                    / f"ordinal{context.batch.ordinal:04d}.step{step_number:03d}.corrected_branch.npy",
                    predicted[context_index][0],
                )
                shadow_path = _write_field(
                    field_dir
                    / f"ordinal{context.batch.ordinal:04d}.step{step_number:03d}.shadow_branch.npy",
                    shadow_predicted[local_index][0],
                )
                chosen = (
                    predicted[context_index]
                    if bool(record["accepted"])
                    else shadow_predicted[local_index]
                )
                predicted[context_index] = (
                    selected_shadow_fields[local_index],
                    chosen[1],
                    chosen[2],
                )
                shadow_fallback_records.append(
                    {
                        **record,
                        "source_correction_step": source_step,
                        "evaluation_step": step_number,
                        "corrected_branch_field_path": corrected_path,
                        "shadow_branch_field_path": shadow_path,
                    }
                )
                context.shadow_x_t = None
                context.shadow_source_step = None
            _write_json_atomic(
                output_dir / f"shadow_fallback_step_{step_number:03d}.json",
                {
                    "schema_version": "alternating_shadow_fallback_v1",
                    "evaluation_step": step_number,
                    "maximum_corrected_over_shadow_residual": 2.0,
                    "decisions": [
                        record
                        for record in shadow_fallback_records
                        if int(record["evaluation_step"]) == step_number
                    ],
                },
            )

        if request.terminal_prediction_step == step_number:
            t_current = int(timesteps[step_index].item())
            t_next = int(timesteps[step_index + 1].item())
            if request.progress_gate_surrogate_recovery and (t_current, t_next) != (40, 20):
                raise ContractError(
                    "The staged default contract requires its terminal latent at "
                    f"t40 with the next bridge state t20; got t{t_current}->t{t_next}"
                )
            for context, (field_value, x0_norm, _state) in zip(contexts, predicted):
                context.terminal_bridge_x_t = context.x_t.detach().clone()
                context.terminal_bridge_step_index = step_index
                context.x_t = x0_norm
                context.latest_field = np.asarray(field_value, dtype=np.float64)
            break

        spec = stage_by_step.get(("transition", step_number))
        if spec is None:
            for context, (field_value, x0_norm, _state) in zip(contexts, predicted):
                _advance_context(
                    engine=backend.engine,
                    context=context,
                    timesteps=timesteps,
                    step_index=step_index,
                    x0_norm=x0_norm,
                    field_physical=field_value,
                )
            continue

        cases: list[ResumeCase] = []
        artifacts: list[AlternatingFSBNKCaseArtifact] = []
        for context, (field_value, _x0_norm, scheduler_state) in zip(contexts, predicted):
            batch = context.batch
            state_path = write_alternating_scheduler_state(
                scheduler_state,
                state_dir
                / f"ordinal{batch.ordinal:04d}.step{step_number:03d}.scheduler_state.npz",
            )
            pre_path = _write_field(
                field_dir / f"ordinal{batch.ordinal:04d}.step{step_number:03d}.pre.npy",
                field_value,
            )
            case = _build_case(
                request=request,
                batch=batch,
                target_normalizer=backend.normalizer,
                field_value=field_value,
                state_name="denoise",
                step_index=step_index,
                step_number=step_number,
                stage_kind="transition",
            )
            cases.append(case)
            artifacts.append(
                AlternatingFSBNKCaseArtifact(
                    ordinal=batch.ordinal,
                    case_id=case.case_id,
                    step_number=step_number,
                    step_index=step_index,
                    state_name="denoise",
                    t_current=int(spec["t_current"]),
                    t_next=int(spec["t_next"]),
                    scheduler_state_path=state_path,
                    pre_field_path=pre_path,
                    metadata={
                        "stage_kind": "transition",
                        "resolved_timesteps": [int(v) for v in timesteps.detach().cpu().tolist()],
                    },
                )
            )

        transition_plan = _plan(
            request,
            transition_adaptive_cycles=_transition_cycles_for_step(
                request, step_number
            ),
        )
        export = create_pipeline().export_cases(
            tuple(cases),
            transition_plan,
            output_dir=str(output_dir / f"transition_step_{step_number:03d}_export"),
        )
        run_result = _run_manifest_for_stage(
            request=request,
            comm=comm,
            manifest_path=export.manifest_path,
            summary_path=output_dir
            / f"denoise_step_{step_number:03d}.{request.executor}.run_summary.json",
            resident_controller=resident_controller,
        )
        transition_solver_wall_secs = _solver_wall_secs_from_run(
            cases=tuple(cases),
            run_result=run_result,
            state_name="denoise",
        )
        for context, solver_wall_sec in zip(contexts, transition_solver_wall_secs):
            ordinal = int(context.batch.ordinal)
            solver_time_spent_by_ordinal[ordinal] += float(solver_wall_sec)
            solver_time_budget_audit[ordinal]["transition_solver_wall_sec"] = float(
                solver_time_spent_by_ordinal[ordinal]
            )
        post_fields, post_paths = _post_fields_from_run(
            cases=tuple(cases),
            run_result=run_result,
            state_name="denoise",
        )
        selected_fields = post_fields
        decision_records: tuple[dict[str, Any], ...] = ()
        selected_paths = post_paths
        if fallback_calculator is not None:
            selected_fields, decision_records = _select_transition_fields(
                calculator=fallback_calculator,
                contexts=contexts,
                cases=tuple(cases),
                pre_fields=tuple(item[0] for item in predicted),
                post_fields=post_fields,
                run_result=run_result,
            )
            selected_paths = tuple(
                _write_field(
                    field_dir
                    / f"ordinal{context.batch.ordinal:04d}.step{step_number:03d}.selected.npy",
                    field_value,
                )
                for context, field_value in zip(contexts, selected_fields)
            )
            _write_json_atomic(
                output_dir / f"transition_step_{step_number:03d}_fallback.json",
                {
                    "step_number": step_number,
                    "policy": "NK_resume.recovery_decision.default",
                    "decisions": decision_records,
                },
            )
        if request.shadow_fallback:
            for index, context in enumerate(contexts):
                if not bool(decision_records[index]["accepted"]):
                    continue
                t_current = int(timesteps[step_index].item())
                t_next = int(timesteps[step_index + 1].item())
                with torch.no_grad():
                    context.shadow_x_t = backend.engine.i2sb_scheduler.step_from_x0(
                        timestep=t_current,
                        x0=predicted[index][1],
                        x1=context.x1,
                        sample=context.x_t,
                        timestep_next=t_next,
                        eta=float(backend.engine.eta),
                    )
                context.shadow_source_step = step_number
        for context, field_value in zip(contexts, selected_fields):
            x0_physical = _field_tensor(
                backend.engine,
                field_value,
                dtype=context.x_t.dtype,
            )
            x0_norm = backend.engine._norm_from_physical(x0_physical)
            _advance_context(
                engine=backend.engine,
                context=context,
                timesteps=timesteps,
                step_index=step_index,
                x0_norm=x0_norm,
                field_physical=field_value,
            )
        merged_artifacts = _merge_case_artifacts(
            tuple(artifacts),
            export=export,
            run_result=run_result,
            post_field_paths=post_paths,
            selected_field_paths=selected_paths,
            metadata_by_case=tuple(
                {
                    "transition_solver_wall_sec": float(
                        transition_solver_wall_secs[index]
                    ),
                    "cumulative_transition_solver_wall_sec": float(
                        solver_time_spent_by_ordinal[int(context.batch.ordinal)]
                    ),
                    **(
                        {"transition_fallback": decision_records[index]}
                        if index < len(decision_records)
                        else {}
                    ),
                }
                for index, context in enumerate(contexts)
            ),
        )
        stages.append(
            AlternatingFSBNKStageArtifact(
                stage_kind="transition",
                step_number=step_number,
                step_index=step_index,
                state_name="denoise",
                t_current=int(spec["t_current"]),
                t_next=int(spec["t_next"]),
                manifest_path=export.manifest_path,
                export=export,
                run=run_result,
                cases=merged_artifacts,
            )
        )

    final_artifacts_tuple: tuple[AlternatingFSBNKCaseArtifact, ...] = ()
    recovery_artifacts_tuple: tuple[AlternatingFSBNKCaseArtifact, ...] = ()
    recovery_fallback_records: tuple[dict[str, Any], ...] = ()
    final_spec = stage_by_step.get(("final", transition_count + 1))
    if final_spec is not None:
        final_cases: list[ResumeCase] = []
        final_artifacts: list[AlternatingFSBNKCaseArtifact] = []
        for context in contexts:
            if request.precomputed_terminal_state_dir is not None:
                field_value = np.asarray(context.latest_field, dtype=np.float64)
            else:
                with torch.no_grad():
                    final_field = backend.engine._physical_from_norm(context.x_t)
                field_value = _field_array(
                    final_field,
                    name="alternating final field",
                )
            context.latest_field = field_value
            pre_path = _write_field(
                field_dir / f"ordinal{context.batch.ordinal:04d}.final.pre.npy",
                field_value,
            )
            case = _build_case(
                request=request,
                batch=context.batch,
                target_normalizer=backend.normalizer,
                field_value=field_value,
                state_name="final",
                step_index=transition_count,
                step_number=transition_count + 1,
                stage_kind="final",
            )
            final_cases.append(case)
            final_artifacts.append(
                AlternatingFSBNKCaseArtifact(
                    ordinal=context.batch.ordinal,
                    case_id=case.case_id,
                    step_number=transition_count + 1,
                    step_index=transition_count,
                    state_name="final",
                    t_current=0,
                    t_next=0,
                    pre_field_path=pre_path,
                    metadata={"stage_kind": "final"},
                )
            )
        final_time_limit_s_by_case_id: dict[str, float] | None = None
        if request.total_solver_time_budget_s is not None:
            total_budget = float(request.total_solver_time_budget_s)
            final_time_limit_s_by_case_id = {}
            for context, case in zip(contexts, final_cases):
                ordinal = int(context.batch.ordinal)
                remaining = total_budget - solver_time_spent_by_ordinal[ordinal]
                if remaining <= 0.0:
                    raise ContractError(
                        "Intermediate correction exhausted the total solver-time budget "
                        f"for ordinal {ordinal}: spent={solver_time_spent_by_ordinal[ordinal]:.6f}s, "
                        f"budget={total_budget:.6f}s"
                    )
                final_time_limit_s_by_case_id[case.case_id] = float(remaining)
                solver_time_budget_audit[ordinal][
                    "final_requested_time_limit_s"
                ] = float(remaining)
        final_export = create_pipeline().export_cases(
            tuple(final_cases),
            default_plan,
            output_dir=str(output_dir / "final_export"),
            time_limit_s_by_case_id=final_time_limit_s_by_case_id,
        )
        final_run = _run_manifest_for_stage(
            request=request,
            comm=comm,
            manifest_path=final_export.manifest_path,
            summary_path=output_dir / f"final.{request.executor}.run_summary.json",
            resident_controller=resident_controller,
        )
        final_post_fields, final_post_paths = _post_fields_from_run(
            cases=tuple(final_cases),
            run_result=final_run,
            state_name="final",
        )
        final_solver_wall_secs = _solver_wall_secs_from_run(
            cases=tuple(final_cases),
            run_result=final_run,
            state_name="final",
        )
        final_progress_gates = (
            _progress_gates_from_run(
                cases=tuple(final_cases),
                run_result=final_run,
                state_name="final",
            )
            if request.final_progress_gate
            else tuple({} for _case in final_cases)
        )
        for context, solver_wall_sec in zip(contexts, final_solver_wall_secs):
            ordinal = int(context.batch.ordinal)
            solver_time_spent_by_ordinal[ordinal] += float(solver_wall_sec)
            record = solver_time_budget_audit[ordinal]
            record["final_solver_wall_sec"] = float(solver_wall_sec)
            record["cumulative_solver_wall_sec"] = float(
                solver_time_spent_by_ordinal[ordinal]
            )
            if request.total_solver_time_budget_s is not None:
                record["total_solver_time_budget_s"] = float(
                    request.total_solver_time_budget_s
                )
                record["actual_solver_time_overrun_s"] = float(
                    record["cumulative_solver_wall_sec"]
                    - float(request.total_solver_time_budget_s)
                )
        for context, field_value in zip(contexts, final_post_fields):
            context.latest_field = np.asarray(field_value, dtype=np.float64)
        final_artifacts_tuple = _merge_case_artifacts(
            tuple(final_artifacts),
            export=final_export,
            run_result=final_run,
            post_field_paths=final_post_paths,
            metadata_by_case=tuple(
                {
                    "solver_time_budget": dict(
                        solver_time_budget_audit[int(context.batch.ordinal)]
                    ),
                    "progress_gate": final_progress_gates[index],
                }
                for index, context in enumerate(contexts)
            ),
        )
        stages.append(
            AlternatingFSBNKStageArtifact(
                stage_kind="final",
                step_number=transition_count + 1,
                step_index=transition_count,
                state_name="final",
                t_current=0,
                t_next=0,
                manifest_path=final_export.manifest_path,
                export=final_export,
                run=final_run,
                cases=final_artifacts_tuple,
            )
        )

        triggered_indices = tuple(
            index
            for index, gate in enumerate(final_progress_gates)
            if bool(gate.get("triggered", False))
        )
        if request.progress_gate_surrogate_recovery and triggered_indices:
            recovery_cases: list[ResumeCase] = []
            recovery_artifacts: list[AlternatingFSBNKCaseArtifact] = []
            recovery_bridge_paths: list[str] = []
            recovery_contexts: list[_AlternatingContext] = []
            for index in triggered_indices:
                context = contexts[index]
                if context.terminal_bridge_x_t is None:
                    raise ContractError(
                        "progress-gate recovery is missing its terminal bridge state"
                    )
                step_index = context.terminal_bridge_step_index
                if step_index is None or step_index + 1 >= transition_count:
                    raise ContractError(
                        "progress-gate recovery requires one remaining FSB bridge transition"
                    )
                context.x_t = context.terminal_bridge_x_t
                probe_field = final_post_fields[index]
                probe_tensor = _field_tensor(
                    backend.engine,
                    probe_field,
                    dtype=context.x_t.dtype,
                )
                probe_x0_norm = backend.engine._norm_from_physical(probe_tensor)
                _advance_context(
                    engine=backend.engine,
                    context=context,
                    timesteps=timesteps,
                    step_index=step_index,
                    x0_norm=probe_x0_norm,
                    field_physical=probe_field,
                )
                bridge_field, _bridge_x0, _bridge_state = _predict_transition(
                    engine=backend.engine,
                    context=context,
                    timesteps=timesteps,
                    step_index=step_index + 1,
                )
                bridge_path = _write_field(
                    field_dir
                    / f"ordinal{context.batch.ordinal:04d}.progress_gate_bridge.pre.npy",
                    bridge_field,
                )
                recovery_case = _build_case(
                    request=request,
                    batch=context.batch,
                    target_normalizer=backend.normalizer,
                    field_value=bridge_field,
                    state_name="final",
                    step_index=transition_count,
                    step_number=transition_count + 1,
                    stage_kind="progress_gate_recovery",
                )
                recovery_cases.append(recovery_case)
                recovery_contexts.append(context)
                recovery_bridge_paths.append(bridge_path)
                recovery_artifacts.append(
                    AlternatingFSBNKCaseArtifact(
                        ordinal=context.batch.ordinal,
                        case_id=recovery_case.case_id,
                        step_number=transition_count + 2,
                        step_index=transition_count,
                        state_name="final",
                        t_current=0,
                        t_next=0,
                        pre_field_path=bridge_path,
                        metadata={
                            "stage_kind": "progress_gate_recovery",
                            "progress_gate": final_progress_gates[index],
                            "surrogate_bridge": "x0_to_x20_to_x0",
                        },
                    )
                )

            total_budget = float(request.total_solver_time_budget_s)
            recovery_time_limits: dict[str, float] = {}
            for context, case in zip(recovery_contexts, recovery_cases):
                ordinal = int(context.batch.ordinal)
                remaining = total_budget - solver_time_spent_by_ordinal[ordinal]
                if remaining <= 0.0:
                    raise ContractError(
                        "Progress-gate probe exhausted the total solver-time budget "
                        f"for ordinal {ordinal}: "
                        f"spent={solver_time_spent_by_ordinal[ordinal]:.6f}s, "
                        f"budget={total_budget:.6f}s"
                    )
                recovery_time_limits[case.case_id] = float(remaining)
                solver_time_budget_audit[ordinal][
                    "progress_gate_recovery_requested_time_limit_s"
                ] = float(remaining)

            recovery_plan = _plan(
                replace(
                    request,
                    final_progress_gate=False,
                    progress_gate_surrogate_recovery=False,
                )
            )
            recovery_export = create_pipeline().export_cases(
                tuple(recovery_cases),
                recovery_plan,
                output_dir=str(output_dir / "progress_gate_recovery_export"),
                time_limit_s_by_case_id=recovery_time_limits,
            )
            recovery_run = _run_manifest_for_stage(
                request=request,
                comm=comm,
                manifest_path=recovery_export.manifest_path,
                summary_path=output_dir
                / f"progress_gate_recovery.{request.executor}.run_summary.json",
                resident_controller=resident_controller,
            )
            recovery_post_fields, recovery_post_paths = _post_fields_from_run(
                cases=tuple(recovery_cases),
                run_result=recovery_run,
                state_name="final",
            )
            recovery_selected_fields, recovery_fallback_records = (
                _select_transition_fields(
                    calculator=fallback_calculator,
                    contexts=tuple(recovery_contexts),
                    cases=tuple(recovery_cases),
                    pre_fields=tuple(
                        np.load(path, allow_pickle=False)
                        for path in recovery_bridge_paths
                    ),
                    post_fields=recovery_post_fields,
                    run_result=recovery_run,
                    state_name="final",
                )
            )
            # The deployed endpoint is a source reference, not a third copy of
            # the same array. Preserve both raw candidates and point selection
            # at the accepted source losslessly.
            recovery_selected_paths = tuple(
                recovery_post_paths[index]
                if bool(recovery_fallback_records[index]["accepted"])
                else recovery_bridge_paths[index]
                for index in range(len(recovery_contexts))
            )
            _write_json_atomic(
                output_dir / "progress_gate_recovery_fallback.json",
                {
                    "schema_version": "progress_gate_recovery_fallback_v1",
                    "policy": "NK_resume.recovery_decision.default",
                    "records": recovery_fallback_records,
                },
            )
            recovery_solver_wall_secs = _solver_wall_secs_from_run(
                cases=tuple(recovery_cases),
                run_result=recovery_run,
                state_name="final",
            )
            for context, field_value, solver_wall_sec in zip(
                recovery_contexts,
                recovery_selected_fields,
                recovery_solver_wall_secs,
            ):
                ordinal = int(context.batch.ordinal)
                context.latest_field = np.asarray(field_value, dtype=np.float64)
                solver_time_spent_by_ordinal[ordinal] += float(solver_wall_sec)
                record = solver_time_budget_audit[ordinal]
                record["progress_gate_recovery_solver_wall_sec"] = float(
                    solver_wall_sec
                )
                record["cumulative_solver_wall_sec"] = float(
                    solver_time_spent_by_ordinal[ordinal]
                )
                record["actual_solver_time_overrun_s"] = float(
                    solver_time_spent_by_ordinal[ordinal] - total_budget
                )
            recovery_artifacts_tuple = _merge_case_artifacts(
                tuple(recovery_artifacts),
                export=recovery_export,
                run_result=recovery_run,
                post_field_paths=recovery_post_paths,
                selected_field_paths=recovery_selected_paths,
                metadata_by_case=tuple(
                    {
                        "solver_time_budget": dict(
                            solver_time_budget_audit[int(context.batch.ordinal)]
                        ),
                        "progress_gate_recovery_fallback": recovery_fallback_records[
                            index
                        ],
                    }
                    for index, context in enumerate(recovery_contexts)
                ),
            )
            stages.append(
                AlternatingFSBNKStageArtifact(
                    stage_kind="progress_gate_recovery",
                    step_number=transition_count + 2,
                    step_index=transition_count,
                    state_name="final",
                    t_current=0,
                    t_next=0,
                    manifest_path=recovery_export.manifest_path,
                    export=recovery_export,
                    run=recovery_run,
                    cases=recovery_artifacts_tuple,
                    metadata={"surrogate_bridge": "x0_to_x20_to_x0"},
                )
            )

            recovery_path_by_ordinal = {
                int(context.batch.ordinal): path
                for context, path in zip(recovery_contexts, recovery_selected_paths)
            }
            recovery_raw_path_by_ordinal = {
                int(context.batch.ordinal): path
                for context, path in zip(recovery_contexts, recovery_post_paths)
            }
            recovery_fallback_by_ordinal = {
                int(record["ordinal"]): record
                for record in recovery_fallback_records
            }
            bridge_path_by_ordinal = {
                int(context.batch.ordinal): path
                for context, path in zip(recovery_contexts, recovery_bridge_paths)
            }
        else:
            recovery_path_by_ordinal = {}
            recovery_raw_path_by_ordinal = {}
            recovery_fallback_by_ordinal = {}
            bridge_path_by_ordinal = {}

        if request.final_progress_gate:
            for index, context in enumerate(contexts):
                ordinal = int(context.batch.ordinal)
                recovered = ordinal in recovery_path_by_ordinal
                triggered = bool(final_progress_gates[index].get("triggered", False))
                if triggered and not recovered:
                    raise ContractError(
                        "A triggered staged probe is incomplete without its "
                        f"bridge+fresh recovery: ordinal={ordinal}"
                    )
                if recovered and bool(
                    recovery_fallback_by_ordinal[ordinal]["accepted"]
                ):
                    selected_branch = "surrogate_bridge_then_ank_nk"
                    selected_source_role = "recovery_raw_post"
                elif recovered:
                    selected_branch = "surrogate_bridge_fallback"
                    selected_source_role = "bridge_pre"
                else:
                    selected_branch = "direct_uninterrupted_ank_nk"
                    selected_source_role = "probe_raw_post"
                progress_gate_endpoint_records.append(
                    {
                        "ordinal": ordinal,
                        "progress_gate": final_progress_gates[index],
                        "selected_branch": selected_branch,
                        "probe_post_field_path": final_post_paths[index],
                        "bridge_pre_field_path": bridge_path_by_ordinal.get(ordinal),
                        "recovery_raw_post_field_path": (
                            recovery_raw_path_by_ordinal.get(ordinal)
                        ),
                        "selected_source_role": selected_source_role,
                        "selected_post_field_path": recovery_path_by_ordinal.get(
                            ordinal, final_post_paths[index]
                        ),
                        "solver_time_budget": dict(
                            solver_time_budget_audit[ordinal]
                        ),
                    }
                )
            _write_json_atomic(
                output_dir / "progress_gate_endpoint_selection.json",
                {
                    "schema_version": "progress_gated_staged_endpoint_selection_v1",
                    "records": progress_gate_endpoint_records,
                },
            )

    result = AlternatingFSBNKExperimentResult(
        output_dir=str(output_dir),
        ordinals=request.ordinals,
        executor=request.executor,
        transition_count=transition_count,
        correction_steps=correction_steps,
        final_correction=bool(request.final_correction),
        summary_path=str(summary_path),
        stages=tuple(stages),
        metadata={
            "schema_version": ALTERNATING_FSB_NK_EXPERIMENT_SUMMARY_SCHEMA,
            "config_path": str(request.config_path),
            "checkpoint_path": "" if request.checkpoint_path is None else str(request.checkpoint_path),
            "device": request.device,
            "custom_timesteps": [int(v) for v in request.custom_timesteps],
            "terminal_prediction_step": request.terminal_prediction_step,
            "precomputed_terminal_state_dir": (
                None
                if request.precomputed_terminal_state_dir is None
                else str(request.precomputed_terminal_state_dir)
            ),
            "executed_fsb_prediction_count": int(
                0
                if request.precomputed_terminal_state_dir is not None
                else (request.terminal_prediction_step or transition_count)
            ),
            "transition_solver_preset": str(request.transition_solver_preset),
            "transition_fixed_cycles": int(request.transition_fixed_cycles),
            "transition_adaptive_cycles": [
                int(value) for value in request.transition_adaptive_cycles
            ],
            "transition_adaptive_cycles_by_step": {
                str(step): [int(value) for value in cycles]
                for step, cycles in request.transition_adaptive_cycles_by_step
            },
            "transition_adaptive_threshold": float(
                request.transition_adaptive_threshold
            ),
            "transition_l2conv": float(
                request.l2conv
                if request.transition_l2conv is None
                else request.transition_l2conv
            ),
            "transition_time_limit_s": float(request.transition_time_limit_s),
            "transition_nk_switch_tolerance": float(
                request.transition_nk_switch_tolerance
            ),
            "transition_fallback": bool(request.transition_fallback),
            "shadow_fallback": bool(request.shadow_fallback),
            "shadow_fallback_policy": (
                {
                    "schema_version": "alternating_shadow_fallback_v1",
                    "evaluation_delay_fsb_transitions": 1,
                    "maximum_corrected_over_shadow_residual": 2.0,
                    "requires_immediate_transition_fallback_acceptance": True,
                    "reference_cfd_used": False,
                }
                if request.shadow_fallback
                else None
            ),
            "shadow_fallback_decisions": shadow_fallback_records,
            "final_solver_preset": str(request.final_solver_preset),
            "final_fixed_cycles": int(request.final_fixed_cycles),
            "final_adaptive_cycles": [int(value) for value in request.final_adaptive_cycles],
            "final_adaptive_threshold": float(request.final_adaptive_threshold),
            "final_l2conv": float(
                request.l2conv if request.final_l2conv is None else request.final_l2conv
            ),
            "final_time_limit_s": float(request.final_time_limit_s),
            "total_solver_time_budget_s": (
                None
                if request.total_solver_time_budget_s is None
                else float(request.total_solver_time_budget_s)
            ),
            "solver_time_budget_policy": (
                "per_case_actual_transition_solver_time_transfer"
                if request.total_solver_time_budget_s is not None
                else "independent_stage_time_limits"
            ),
            "solver_time_budget_by_ordinal": {
                str(ordinal): record
                for ordinal, record in solver_time_budget_audit.items()
            },
            "final_nk_switch_tolerance": float(request.final_nk_switch_tolerance),
            "final_progress_gate": bool(request.final_progress_gate),
            "progress_gate_policy": (
                {
                    "schema_version": "adflow_progress_gate_v1",
                    "min_ank_updates": int(request.progress_gate_min_ank_updates),
                    "max_start_ratio": float(request.progress_gate_max_start_ratio),
                    "confirmation_ank_updates": int(
                        request.progress_gate_confirmation_ank_updates
                    ),
                    "confirmation_max_start_ratio": float(
                        request.progress_gate_confirmation_max_start_ratio
                    ),
                    "max_step_ratio": float(request.progress_gate_max_step_ratio),
                    "max_best_ratio": float(request.progress_gate_max_best_ratio),
                    "rebound_override_start_ratio": float(
                        request.progress_gate_rebound_override_start_ratio
                    ),
                }
                if request.final_progress_gate
                else None
            ),
            "progress_gate_surrogate_recovery": bool(
                request.progress_gate_surrogate_recovery
            ),
            "progress_gate_endpoint_records": progress_gate_endpoint_records,
            "resident_pool_session": (
                resident_controller.lifecycle_metadata()
                if resident_controller is not None
                else None
            ),
        },
    )
    _write_json_atomic(
        summary_path,
        {
            "schema_version": ALTERNATING_FSB_NK_EXPERIMENT_SUMMARY_SCHEMA,
            **result.to_dict(),
        },
    )
    return result


def run_alternating_fsb_nk_experiment(
    request: AlternatingFSBNKExperimentRequest,
) -> AlternatingFSBNKExperimentResult:
    """Run alternating FSB/NK with one resident warm-pool session when requested."""

    experiment_t0 = time.perf_counter()
    if request.executor != "warm_pools":
        result = _run_alternating_fsb_nk_experiment(request)
        result = replace(
            result,
            metadata={
                **result.metadata,
                "experiment_wall_sec": float(time.perf_counter() - experiment_t0),
            },
        )
        _write_json_atomic(
            Path(result.summary_path),
            {
                "schema_version": ALTERNATING_FSB_NK_EXPERIMENT_SUMMARY_SCHEMA,
                **result.to_dict(),
            },
        )
        return result

    pool_count = int(request.pool_count) or min(5, len(request.ordinals))
    if pool_count > len(request.ordinals):
        raise ContractError(
            f"pool_count={pool_count} is larger than ordinal count={len(request.ordinals)}"
        )
    max_requests_per_worker = max(
        7,
        len(request.custom_timesteps),
        int(request.n_inference_steps or 0) + 1,
    )
    controller = ResidentWarmPoolController(
        ranks_per_case=int(request.ranks_per_case),
        pool_count=pool_count,
        mpi_launcher=str(request.mpi_launcher),
        mpi_omp_threads=int(request.mpi_omp_threads),
        output_dir=Path(request.output_dir) / "resident_warm_runtime",
        ready_timeout_sec=float(request.ready_timeout_sec),
        submit_timeout_sec=float(request.submit_timeout_sec),
        max_requests_per_worker=max_requests_per_worker,
    )
    try:
        controller.start()
        result = _run_alternating_fsb_nk_experiment(
            request,
            resident_controller=controller,
        )
    finally:
        controller.close()
    result = replace(
        result,
        metadata={
            **result.metadata,
            "experiment_wall_sec": float(time.perf_counter() - experiment_t0),
            "resident_pool_closed_after_experiment": True,
        },
    )
    _write_json_atomic(
        Path(result.summary_path),
        {
            "schema_version": ALTERNATING_FSB_NK_EXPERIMENT_SUMMARY_SCHEMA,
            **result.to_dict(),
        },
    )
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run clean alternating FSB/NK experiments.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--ordinals", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--index")
    parser.add_argument("--stats")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--n-inference-steps", type=int)
    parser.add_argument("--custom-timesteps", default="")
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--noise-mode", default="zeros")
    parser.add_argument("--correction-steps", default="all")
    parser.add_argument("--terminal-prediction-step", type=int)
    parser.add_argument("--precomputed-terminal-state-dir")
    parser.add_argument("--no-final-correction", action="store_true")
    parser.add_argument("--cgns-root", default="")
    parser.add_argument("--ranks-per-case", type=int, default=8)
    parser.add_argument("--mpi-launcher", default="auto")
    parser.add_argument("--mpi-omp-threads", type=int, default=1)
    parser.add_argument("--pool-count", type=int, default=0)
    parser.add_argument("--ready-timeout-sec", type=float, default=300.0)
    parser.add_argument("--submit-timeout-sec", type=float, default=1800.0)
    parser.add_argument("--wait-for-manifest-sec", type=float, default=120.0)
    parser.add_argument("--transition-solver-preset", choices=("none", "nk", "prod", "pseudo"), default="nk")
    parser.add_argument("--transition-fixed-cycles", type=int, default=6)
    parser.add_argument("--transition-adaptive-cycles", default="")
    parser.add_argument(
        "--transition-adaptive-cycles-by-step",
        default="",
        help="Per-step adaptive schedules, for example '5=1,2;6=1,2,3'",
    )
    parser.add_argument("--transition-adaptive-threshold", type=float, default=1.0e-4)
    parser.add_argument("--transition-l2conv", type=float)
    parser.add_argument("--transition-time-limit-sec", type=float, default=120.0)
    parser.add_argument("--transition-nk-switch-tolerance", type=float, default=1.0e-4)
    parser.add_argument("--transition-fallback", action="store_true")
    parser.add_argument("--shadow-fallback", action="store_true")
    parser.add_argument("--final-solver-preset", choices=("none", "nk", "prod", "pseudo"), default="nk")
    parser.add_argument("--final-fixed-cycles", type=int, default=6)
    parser.add_argument("--final-adaptive-cycles", default="")
    parser.add_argument("--final-adaptive-threshold", type=float, default=1.0e-8)
    parser.add_argument("--final-l2conv", type=float)
    parser.add_argument("--final-time-limit-sec", type=float, default=120.0)
    parser.add_argument("--total-solver-time-budget-sec", type=float)
    parser.add_argument("--final-nk-switch-tolerance", type=float, default=1.0e-4)
    parser.add_argument("--final-progress-gate", action="store_true")
    parser.add_argument("--progress-gate-min-ank-updates", type=int, default=5)
    parser.add_argument("--progress-gate-max-start-ratio", type=float, default=0.50)
    parser.add_argument(
        "--progress-gate-confirmation-ank-updates", type=int, default=6
    )
    parser.add_argument(
        "--progress-gate-confirmation-max-start-ratio", type=float, default=0.30
    )
    parser.add_argument("--progress-gate-max-step-ratio", type=float, default=10.0)
    parser.add_argument("--progress-gate-max-best-ratio", type=float, default=10.0)
    parser.add_argument(
        "--progress-gate-rebound-override-start-ratio",
        type=float,
        default=0.01,
    )
    parser.add_argument("--progress-gate-surrogate-recovery", action="store_true")
    parser.add_argument(
        "--executor",
        choices=("sequential", "pools", "warm_pools"),
        default="sequential",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    custom_timesteps = _parse_int_csv(args.custom_timesteps)
    result = run_alternating_fsb_nk_experiment(
        AlternatingFSBNKExperimentRequest(
            config_path=args.config,
            ordinals=_parse_ordinals(args.ordinals),
            output_dir=args.output_dir,
            index_path=args.index,
            stats_path=args.stats,
            checkpoint_path=args.checkpoint,
            device=args.device,
            use_ema=not bool(args.no_ema),
            n_inference_steps=args.n_inference_steps,
            custom_timesteps=custom_timesteps,
            eta=float(args.eta),
            noise_mode=args.noise_mode,
            correction_steps=args.correction_steps,
            terminal_prediction_step=args.terminal_prediction_step,
            precomputed_terminal_state_dir=args.precomputed_terminal_state_dir,
            final_correction=not bool(args.no_final_correction),
            cgns_root=args.cgns_root,
            ranks_per_case=int(args.ranks_per_case),
            mpi_launcher=args.mpi_launcher,
            mpi_omp_threads=int(args.mpi_omp_threads),
            transition_solver_preset=args.transition_solver_preset,
            transition_fixed_cycles=int(args.transition_fixed_cycles),
            transition_adaptive_cycles=_parse_int_csv(args.transition_adaptive_cycles),
            transition_adaptive_cycles_by_step=_parse_step_cycles(
                args.transition_adaptive_cycles_by_step
            ),
            transition_adaptive_threshold=float(args.transition_adaptive_threshold),
            transition_l2conv=args.transition_l2conv,
            transition_time_limit_s=float(args.transition_time_limit_sec),
            transition_nk_switch_tolerance=float(
                args.transition_nk_switch_tolerance
            ),
            transition_fallback=bool(args.transition_fallback),
            shadow_fallback=bool(args.shadow_fallback),
            final_solver_preset=args.final_solver_preset,
            final_fixed_cycles=int(args.final_fixed_cycles),
            final_adaptive_cycles=_parse_int_csv(args.final_adaptive_cycles),
            final_adaptive_threshold=float(args.final_adaptive_threshold),
            final_l2conv=args.final_l2conv,
            final_time_limit_s=float(args.final_time_limit_sec),
            total_solver_time_budget_s=args.total_solver_time_budget_sec,
            final_nk_switch_tolerance=float(args.final_nk_switch_tolerance),
            final_progress_gate=bool(args.final_progress_gate),
            progress_gate_min_ank_updates=int(args.progress_gate_min_ank_updates),
            progress_gate_max_start_ratio=float(args.progress_gate_max_start_ratio),
            progress_gate_confirmation_ank_updates=int(
                args.progress_gate_confirmation_ank_updates
            ),
            progress_gate_confirmation_max_start_ratio=float(
                args.progress_gate_confirmation_max_start_ratio
            ),
            progress_gate_max_step_ratio=float(args.progress_gate_max_step_ratio),
            progress_gate_max_best_ratio=float(args.progress_gate_max_best_ratio),
            progress_gate_rebound_override_start_ratio=float(
                args.progress_gate_rebound_override_start_ratio
            ),
            progress_gate_surrogate_recovery=bool(
                args.progress_gate_surrogate_recovery
            ),
            executor=args.executor,
            pool_count=int(args.pool_count),
            ready_timeout_sec=float(args.ready_timeout_sec),
            submit_timeout_sec=float(args.submit_timeout_sec),
            wait_for_manifest_sec=float(args.wait_for_manifest_sec),
        )
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ALTERNATING_FSB_NK_EXPERIMENT_SUMMARY_SCHEMA",
    "AlternatingFSBNKCaseArtifact",
    "AlternatingFSBNKExperimentRequest",
    "AlternatingFSBNKExperimentResult",
    "AlternatingFSBNKStageArtifact",
    "run_alternating_fsb_nk_experiment",
]
