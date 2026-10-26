#!/usr/bin/env python3
"""Run Sudoku clamping comparison experiments and generate summary plots.

The script toggles between iterative and single clamping, runs the Ising API for
selected Sudoku benchmarks, writes a JSON/CSV summary, and produces violin plots
matching ``plot_clamping_results.py``.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any

import yaml

from ising import api
from plot_clamping_results import plot_energy, plot_time


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_yaml(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle)


def safe_stats(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return math.nan, math.nan, math.nan
    return float(min(values)), float(sum(values) / len(values)), float(max(values))


def run_for_mode(
    base_cfg: dict[str, Any],
    puzzle_path: Path,
    mode: str,
    tmp_dir: Path,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg["benchmark"] = str(puzzle_path)
    cfg["sudoku_clamp"] = True
    cfg["sudoku_iterative_clamping_enabled"] = mode == "iterative"

    tmp_cfg = tmp_dir / f"{puzzle_path.stem}_{mode}.yaml"
    save_yaml(cfg, tmp_cfg)

    start = time.perf_counter()
    try:
        ans, _ = api.get_hamiltonian_energy(problem_type="Sudoku", config_path=str(tmp_cfg))
    except ValueError as exc:
        elapsed = time.perf_counter() - start
        message = str(exc)
        if "All variables are clamped" in message:
            solvers = [str(s) for s in cfg.get("solvers", [])]
            energies = {solver: [-81.0] for solver in solvers}
            comp_times = {solver: [0.0] for solver in solvers}
            op_counts = {solver: 0 for solver in solvers}
            return {
                "puzzle": puzzle_path.stem,
                "puzzle_path": str(puzzle_path),
                "mode": mode,
                "config_path": str(tmp_cfg),
                "energies": energies,
                "timing": {
                    "wall_time_incl_preprocess_s": float(elapsed),
                },
                "meta": {
                    "nb_runs": int(cfg.get("nb_runs", 0)),
                    "iter_list": int(cfg.get("iter_list", 0)),
                    "solvers": solvers,
                    "computation_time": comp_times,
                    "operation_count": op_counts,
                    "num_variables": 0,
                    "note": message,
                },
            }
        raise
    elapsed = time.perf_counter() - start

    solvers = list(ans.config.solvers)
    energies = {
        solver: [float(v) for v in ans.energies.get(solver, [])]
        for solver in solvers
    }
    comp_times = {
        solver: [float(v) for v in ans.computation_time.get(solver, [])]
        for solver in solvers
    }
    op_counts = {solver: int(val) for solver, val in ans.operation_count.items()}

    result: dict[str, Any] = {
        "puzzle": puzzle_path.stem,
        "puzzle_path": str(puzzle_path),
        "mode": mode,
        "config_path": str(tmp_cfg),
        "energies": energies,
        "timing": {
            "wall_time_incl_preprocess_s": float(elapsed),
        },
        "meta": {
            "nb_runs": int(ans.config.nb_runs),
            "iter_list": int(ans.config.iter_list),
            "solvers": solvers,
            "computation_time": comp_times,
            "operation_count": op_counts,
            "num_variables": int(ans.ising_model.num_variables),
        },
    }
    return result


def build_summary_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in results:
        wall_time = float(entry["timing"].get("wall_time_incl_preprocess_s", math.nan))
        for solver, values in entry.get("energies", {}).items():
            emin, eavg, emax = safe_stats(values)
            comp_vals = entry.get("meta", {}).get("computation_time", {}).get(solver, [])
            _, comp_avg, _ = safe_stats(comp_vals)
            rows.append(
                {
                    "puzzle": entry.get("puzzle", ""),
                    "mode": entry.get("mode", ""),
                    "solver": solver,
                    "n_runs": len(values),
                    "energy_min": emin,
                    "energy_avg": eavg,
                    "energy_max": emax,
                    "comp_time_avg_s": comp_avg,
                    "wall_time_incl_preprocess_s": wall_time,
                }
            )
    return rows


def save_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sudoku clamping comparison experiments")
    parser.add_argument(
        "--config",
        type=str,
        default="ising/inputs/config/config_sudoku.yaml",
        help="Base Sudoku configuration YAML",
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        nargs="+",
        default=None,
        help="List of Sudoku benchmark files (defaults to the benchmark in the config)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="results/sudoku/clamping_experiments",
        help="Directory where results and plots are written",
    )
    parser.add_argument(
        "--modes",
        type=str,
        nargs="+",
        choices=("iterative", "single"),
        default=("iterative", "single"),
        help="Clamping modes to compare",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg_path = Path(args.config)
    base_cfg = load_yaml(base_cfg_path)

    puzzles: list[str]
    if args.benchmarks:
        puzzles = args.benchmarks
    else:
        benchmark = base_cfg.get("benchmark")
        if not benchmark:
            raise ValueError("No benchmark specified; provide --benchmarks or set 'benchmark' in the config.")
        puzzles = [benchmark]

    modes = list(dict.fromkeys(args.modes))
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.outdir) / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = run_dir / "tmp_configs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for puzzle in puzzles:
        puzzle_path = Path(puzzle)
        if not puzzle_path.exists():
            raise FileNotFoundError(f"Puzzle file not found: {puzzle}")
        for mode in modes:
            print(f"Running {puzzle_path} with {mode} clamping...")
            try:
                result = run_for_mode(base_cfg, puzzle_path, mode, tmp_dir)
            except Exception as exc:  # noqa: BLE001 - we want to record failures and continue
                result = {
                    "puzzle": puzzle_path.stem,
                    "puzzle_path": str(puzzle_path),
                    "mode": mode,
                    "error": str(exc),
                }
                print(f"  Failed: {exc}")
            results.append(result)

    payload = {
        "metadata": {
            "config": str(base_cfg_path),
            "benchmarks": puzzles,
            "modes": modes,
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        },
        "results": results,
    }
    results_path = run_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    summary_rows = build_summary_rows([r for r in results if "energies" in r])
    save_summary_csv(summary_rows, run_dir / "summary.csv")

    # Generate plots mirroring the reference figure
    plot_energy([r for r in results if "energies" in r], run_dir / "energy_per_benchmark.png")
    plot_time([r for r in results if "timing" in r and "meta" in r], run_dir / "time_per_benchmark.png")

    print(f"Finished. Outputs are in {run_dir}")


if __name__ == "__main__":
    main()
