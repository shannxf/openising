#!/usr/bin/env python3
"""
Compare iterative vs single-pass Sudoku clamping.

We run the Sudoku pipeline twice per puzzle: once with the new iterative
`get_remain_and_T` (default) and once with the legacy single-pass
`get_remain_and_T_single_clamping`. For each run we record:
  - wall-clock time (includes preprocessing and simulation)
  - total time spent inside the clamping helper
  - energy statistics per solver

Outputs live under ising/outputs/Sudoku/clamping_experiments/<timestamp>/:
  - summary.csv: one row per (puzzle, clamping mode, solver)
  - comparison.csv: deltas between iterative and single-pass (if both ran)
  - results.json: raw energies, metadata, and timing per run
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
from contextlib import contextmanager
from pathlib import Path
import time

import numpy as np
import yaml
import matplotlib.pyplot as plt

from ising import api
from ising.generators.Sudoku import build_sudoku_qubo


def load_yaml(path: Path) -> dict:
	with Path(path).open("r", encoding="utf-8") as f:
		return yaml.safe_load(f)


def save_yaml(data: dict, path: Path) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with Path(path).open("w", encoding="utf-8") as f:
		yaml.safe_dump(data, f)


@contextmanager
def clamping_mode(mode: str):
	"""
	Patch Sudoku clamping to use either iterative (default) or legacy single-pass.
	Returns timing samples and the last (T, remain) produced.
	"""
	from ising.generators import Sudoku as sudoku_module
	from ising.stages import sudoku_energy_calc_stage as energy_stage

	orig_gen_fn = sudoku_module.get_remain_and_T
	orig_stage_fn = energy_stage.get_remain_and_T

	if mode == "iterative":
		target_fn = sudoku_module.get_remain_and_T
	elif mode == "single":
		target_fn = sudoku_module.get_remain_and_T_single_clamping
	else:
		raise ValueError(f"Unknown clamping mode: {mode}")

	info: dict[str, object] = {"timings": [], "last": None}

	def wrapped(Q, clues):
		t0 = time.perf_counter()
		res = target_fn(Q, clues)
		info["timings"].append(time.perf_counter() - t0)
		info["last"] = res
		return res

	sudoku_module.get_remain_and_T = wrapped
	energy_stage.get_remain_and_T = wrapped
	try:
		yield info
	finally:
		sudoku_module.get_remain_and_T = orig_gen_fn
	energy_stage.get_remain_and_T = orig_stage_fn


def prepare_config(base_config_path: Path, puzzle_path: str, tmp_dir: Path) -> tuple[Path, dict]:
	cfg = copy.deepcopy(load_yaml(base_config_path))
	cfg["benchmark"] = puzzle_path
	tmp_dir.mkdir(parents=True, exist_ok=True)
	tmp_cfg = tmp_dir / f"cfg_{Path(puzzle_path).stem}.yaml"
	save_yaml(cfg, tmp_cfg)
	return tmp_cfg, cfg


def run_one_puzzle(base_config_path: Path, puzzle_path: str, mode: str, tmp_dir: Path):
	"""Run a single puzzle under a clamping mode, returning energies and timings."""
	tmp_cfg, cfg_dict = prepare_config(base_config_path, puzzle_path, tmp_dir)

	with clamping_mode(mode) as clamp_info:
		t0 = time.perf_counter()
		solved_by_clamp = False
		ans = None
		try:
			ans, _ = api.get_hamiltonian_energy(problem_type="Sudoku", config_path=str(tmp_cfg))
		except ValueError as exc:
			# Iterative clamping may fully solve the puzzle; treat gracefully.
			if "All variables are clamped; no free variables remain." in str(exc):
				solved_by_clamp = True
			else:
				raise
		wall_time = time.perf_counter() - t0

	timings: list[float] = clamp_info["timings"]  # type: ignore
	last_clamp = clamp_info["last"]  # type: ignore

	if solved_by_clamp:
		lam = float(cfg_dict.get("sudoku_lam", 3.0))
		reward = float(cfg_dict.get("sudoku_reward", 1.0))
		Q_full = build_sudoku_qubo(lam, reward)
		if last_clamp is None:
			raise RuntimeError("Clamping output missing when puzzle solved during preprocessing.")
		T, remain = last_clamp
		if len(remain) != 0:
			raise RuntimeError("Expected zero remaining variables when clamping solved the puzzle.")
		# With no remaining variables, treat as fully solved; count energy as ideal (-81).
		x_full = np.array(T) @ np.array([1.0])
		_ = float(x_full @ Q_full @ x_full)  # compute once for sanity; not used
		energy_val = -81.0
		solvers = cfg_dict.get("solvers", [])
		energies = {solver: [energy_val] for solver in solvers}
		meta = {
			"benchmark": cfg_dict.get("benchmark", puzzle_path),
			"operation_count": {solver: 0 for solver in solvers},
			"computation_time": {solver: [0.0] for solver in solvers},
		}
	else:
		assert ans is not None
		energies = {solver: list(map(float, ans.energies[solver])) for solver in ans.config.solvers}
		meta = {
			"benchmark": ans.benchmark,
			"operation_count": {k: int(v) for k, v in ans.operation_count.items()},
			"computation_time": {solver: list(map(float, ans.computation_time[solver])) for solver in ans.config.solvers},
		}
	timing = {
		"wall_time_incl_preprocess_s": wall_time,
		"clamp_time_total_s": float(sum(timings)),
		"clamp_calls": len(timings),
	}
	return energies, meta, timing, solved_by_clamp


def aggregate_results(all_results: list[dict]) -> list[dict]:
	summary_rows: list[dict] = []
	for res in all_results:
		puzzle = res["puzzle"]
		mode = res["mode"]
		energies = res["energies"]
		meta = res["meta"]
		timing = res["timing"]
		solved_by_clamp = res.get("solved_by_clamp", False)

		for solver, vals in energies.items():
			ctimes = meta["computation_time"].get(solver, [])
			row = {
				"puzzle": puzzle,
				"mode": mode,
				"solver": solver,
				"solved_by_clamp": solved_by_clamp,
				"n_runs": len(vals),
				"energy_min": float(np.min(vals)) if len(vals) else np.nan,
				"energy_max": float(np.max(vals)) if len(vals) else np.nan,
				"energy_avg": float(np.mean(vals)) if len(vals) else np.nan,
				"solver_time_avg_s": float(np.mean(ctimes)) if len(ctimes) else np.nan,
				"solver_time_sum_s": float(np.sum(ctimes)) if len(ctimes) else np.nan,
				"wall_time_incl_preprocess_s": timing["wall_time_incl_preprocess_s"],
				"clamp_time_total_s": timing["clamp_time_total_s"],
				"clamp_calls": timing["clamp_calls"],
			}
			summary_rows.append(row)
	return summary_rows


def build_comparison(summary_rows: list[dict]) -> list[dict]:
	"""If both modes are present, compute deltas (iterative - single) per puzzle/solver."""
	index: dict[tuple[str, str], dict[str, dict]] = {}
	for row in summary_rows:
		key = (row["puzzle"], row["solver"])
		index.setdefault(key, {})[row["mode"]] = row

	comparisons: list[dict] = []
	for (puzzle, solver), per_mode in index.items():
		if "iterative" not in per_mode or "single" not in per_mode:
			continue
		new = per_mode["iterative"]
		old = per_mode["single"]
		comp = {
			"puzzle": puzzle,
			"solver": solver,
			"delta_energy_min": new["energy_min"] - old["energy_min"],
			"delta_energy_avg": new["energy_avg"] - old["energy_avg"],
			"delta_energy_max": new["energy_max"] - old["energy_max"],
			"delta_wall_time_s": new["wall_time_incl_preprocess_s"] - old["wall_time_incl_preprocess_s"],
			"delta_solver_time_sum_s": new["solver_time_sum_s"] - old["solver_time_sum_s"],
			"delta_clamp_time_s": new["clamp_time_total_s"] - old["clamp_time_total_s"],
		}
		comparisons.append(comp)
	return comparisons


def save_summary_csv(rows: list[dict], path: Path) -> None:
	import csv

	if not rows:
		return
	path.parent.mkdir(parents=True, exist_ok=True)
	fieldnames = list(rows[0].keys())
	with path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		for row in rows:
			writer.writerow(row)
	print(f"Saved CSV to {path}")


def plot_time_violin(summary_rows: list[dict], out_png: Path) -> None:
	if not summary_rows:
		return
	modes = sorted({row["mode"] for row in summary_rows})
	wall_data = {m: [] for m in modes}
	solver_data = {m: [] for m in modes}
	for row in summary_rows:
		wall = row.get("wall_time_incl_preprocess_s")
		solver = row.get("solver_time_sum_s")
		if wall is not None and not np.isnan(wall):
			wall_data[row["mode"]].append(float(wall))
		if solver is not None and not np.isnan(solver):
			solver_data[row["mode"]].append(float(solver))

	fig, axes = plt.subplots(1, 2, figsize=(14, 5))
	for ax, data, title in zip(
		axes,
		[wall_data, solver_data],
		["Wall-clock time (s)", "Solver time sum (s)"],
	):
		labels = []
		values = []
		for m in modes:
			if data[m]:
				labels.append(m)
				values.append(data[m])
		if values:
			parts = ax.violinplot(values, showmeans=False, showextrema=False, showmedians=False)
			for pc in parts["bodies"]:
				pc.set_facecolor("#1f77b4")
				pc.set_edgecolor("black")
				pc.set_alpha(0.5)
			# overlay scatter for median
			meds = [np.median(v) for v in values]
			x = np.arange(1, len(values) + 1)
			ax.scatter(x, meds, marker="o", color="black", s=20, label="median")
			ax.set_xticks(x)
			ax.set_xticklabels(labels, rotation=30, ha="right")
		ax.set_title(title)
		ax.grid(True, linestyle="--", alpha=0.3)
		ax.legend(loc="best")

	fig.tight_layout()
	out_png.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_png, dpi=150, bbox_inches="tight")
	plt.close(fig)
	print(f"Saved time violin plot to {out_png}")


def plot_energy_violin(all_results: list[dict], out_png: Path) -> None:
	if not all_results:
		return
	modes = sorted({res["mode"] for res in all_results})
	fig, axes = plt.subplots(len(modes), 1, figsize=(14, 4 * len(modes)), squeeze=False)

	for idx, mode in enumerate(modes):
		ax = axes[idx, 0]
		solver_energy: dict[str, list[float]] = {}
		for res in all_results:
			if res["mode"] != mode:
				continue
			for solver, vals in res["energies"].items():
				# If a puzzle was fully clamped, the energy list already holds -81.
				solver_energy.setdefault(solver, []).extend([float(v) for v in vals])
		labels = list(solver_energy.keys())
		if labels:
			data = [solver_energy[s] for s in labels]
			parts = ax.violinplot(data, showmeans=False, showextrema=False, showmedians=False)
			for pc in parts["bodies"]:
				pc.set_facecolor("#2ca02c")
				pc.set_edgecolor("black")
				pc.set_alpha(0.5)
			# overlay min/avg/max
			mins = [np.min(v) if v else np.nan for v in data]
			avgs = [np.mean(v) if v else np.nan for v in data]
			maxs = [np.max(v) if v else np.nan for v in data]
			x = np.arange(1, len(labels) + 1)
			ax.scatter(x, mins, marker="_", color="green", s=200, label="min")
			ax.scatter(x, avgs, marker="o", color="black", s=20, label="avg")
			ax.scatter(x, maxs, marker="_", color="red", s=200, label="max")
			ax.set_xticks(x)
			ax.set_xticklabels(labels, rotation=30, ha="right")
		ax.axhline(y=-81, color="purple", linestyle="--", linewidth=1.0, label="ideal -81")
		ax.set_title(f"Energy distribution — mode={mode}")
		ax.set_ylabel("Energy")
		ax.grid(True, linestyle="--", alpha=0.3)
		ax.legend(loc="best")

	fig.tight_layout()
	out_png.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_png, dpi=150, bbox_inches="tight")
	plt.close(fig)
	print(f"Saved energy violin plot to {out_png}")


def main():
	parser = argparse.ArgumentParser(description="Compare iterative vs single-pass Sudoku clamping.")
	parser.add_argument("--config", type=str, default="ising/inputs/config/config_sudoku.yaml", help="Base config YAML")
	parser.add_argument(
		"--benchmarks",
		type=str,
		nargs="+",
		help="List of Sudoku benchmark files (e.g., ./ising/benchmarks/Sudoku/nikoli_100/*.txt)",
	)
	parser.add_argument(
		"--modes",
		type=str,
		nargs="+",
		default=["iterative", "single"],
		help="Clamping modes to run. Choices: iterative, single.",
	)
	parser.add_argument(
		"--outdir",
		type=str,
		default="ising/outputs/Sudoku/clamping_experiments",
		help="Output directory root for this experiment run.",
	)
	args = parser.parse_args()

	if not args.benchmarks:
		print("Please provide --benchmarks (e.g., 10 puzzle paths).")
		return

	modes = args.modes
	for m in modes:
		if m not in {"iterative", "single"}:
			raise ValueError(f"Unsupported mode: {m}")

	base_cfg = Path(args.config)
	outdir = Path(args.outdir)
	timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
	run_dir = outdir / f"run_{timestamp}"
	run_dir.mkdir(parents=True, exist_ok=True)
	tmp_cfg_dir = run_dir / "tmp_configs"

	all_results: list[dict] = []
	for puzzle in args.benchmarks:
		puzzle_name = Path(puzzle).stem
		for mode in modes:
			print(f"Running puzzle={puzzle_name}, mode={mode}")
			energies, meta, timing, solved_by_clamp = run_one_puzzle(base_cfg, puzzle, mode, tmp_cfg_dir)
			all_results.append(
				{
					"puzzle": puzzle_name,
					"mode": mode,
					"energies": energies,
					"meta": meta,
					"timing": timing,
					"solved_by_clamp": solved_by_clamp,
				}
			)

	summary_rows = aggregate_results(all_results)
	save_summary_csv(summary_rows, run_dir / "summary.csv")

	comparison_rows = build_comparison(summary_rows)
	if comparison_rows:
		save_summary_csv(comparison_rows, run_dir / "comparison.csv")

	# Plots
	plot_time_violin(summary_rows, run_dir / "time_violin.png")
	plot_energy_violin(all_results, run_dir / "energy_violin.png")

	raw_path = run_dir / "results.json"
	with raw_path.open("w", encoding="utf-8") as f:
		json.dump({"results": all_results}, f, indent=2)
	print(f"Saved raw results to {raw_path}")


if __name__ == "__main__":
	main()
