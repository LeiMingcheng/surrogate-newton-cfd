"""Run the paper airfoil example from its extracted source-data directory."""

from __future__ import annotations

import argparse
import csv
from importlib.resources import files
from pathlib import Path
import shutil

from surrogate.nk_resume.alternating import main as solve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mpi-launcher", default="auto")
    parser.add_argument("--ranks", type=int, default=8)
    parser.add_argument("--solver-budget", type=float, default=12.0, metavar="SECONDS")
    parser.add_argument("--repredict", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    case = args.case.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    stats = args.stats.resolve(strict=True)
    grid_file = (case / "grid.cgns").resolve(strict=True)
    with (case / "index.csv").open(newline="") as stream:
        row, = csv.DictReader(stream)
    basename = row["cgns_basename"]
    suffix = "_000_vol.cgns"
    if basename != Path(basename).name or not basename.endswith(suffix):
        raise ValueError("index.csv must name a structured-volume CGNS file")

    output = args.output.resolve()
    output.mkdir(parents=True)
    grid_root = output / "grid"
    grid_directory = grid_root / basename.removesuffix(suffix)
    grid_directory.mkdir(parents=True)
    shutil.copyfile(grid_file, grid_directory / basename)
    config = files("surrogate").joinpath("configs", "training", "fsb_dit.yaml")
    options = [
        "--config", str(config),
        "--ordinals", "0",
        "--output-dir", str(output / "result"),
        "--index", str(case / "index.csv"),
        "--cgns-root", str(grid_root),
        "--checkpoint", str(checkpoint),
        "--stats", str(stats),
        "--device", args.device,
        "--custom-timesteps", "999,874,499,124,80,40,20,0",
        "--eta", "0",
        "--noise-mode", "zeros",
        "--correction-steps", "",
        "--terminal-prediction-step", "6",
        "--pool-count", "1",
        "--ranks-per-case", str(args.ranks),
        "--mpi-launcher", args.mpi_launcher,
        "--mpi-omp-threads", "1",
        "--final-solver-preset", "prod",
        "--final-fixed-cycles", "2000",
        "--final-l2conv", "1e-8",
        "--final-time-limit-sec", str(args.solver_budget),
        "--total-solver-time-budget-sec", str(args.solver_budget),
        "--final-nk-switch-tolerance", "1e-4",
        "--executor", "warm_pools",
    ]
    if args.repredict:
        options.extend(("--final-progress-gate", "--progress-gate-surrogate-recovery"))
    return solve(options)


if __name__ == "__main__":
    raise SystemExit(main())
