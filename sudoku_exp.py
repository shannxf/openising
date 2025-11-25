#!/usr/bin/env python3
"""
Run Sudoku experiments on multiple benchmark puzzles and visualize energy distributions.

Usage:
  python sudoku_benchmark_exp.py \
	--config ising/inputs/config/config_sudoku.yaml \
	--benchmarks ./ising/benchmarks/Sudoku/nikoli_100/puzzle1.txt \
				./ising/benchmarks/Sudoku/nikoli_100/puzzle2.txt \
				...

Notes:
  - We'll generate a temporary config per puzzle (override 'benchmark') and call the API.
  - Results are aggregated per solver and puzzle.
  - We output a CSV summary and a violin plot figure with min/avg/max overlays.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import datetime as dt
import json
import copy

import numpy as np
import matplotlib.pyplot as plt
import yaml

from ising import api


def load_yaml(path: Path) -> dict:
	with Path(path).open("r", encoding="utf-8") as f:
		return yaml.safe_load(f)


def save_yaml(data: dict, path: Path) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with Path(path).open("w", encoding="utf-8") as f:
		yaml.safe_dump(data, f)


def run_one_puzzle(base_config_path: Path, puzzle_path: str) -> tuple[dict, dict, dict]:
	"""
	Run the Ising API for a single Sudoku puzzle, returning per-solver energies, states, and metadata.
	Returns:
	  energies: {solver: [float]}
	  states: {solver: [np.ndarray]}
	  meta: {"benchmark": str, "operation_count": {solver: int}, "computation_time": {solver: [float]}}
	"""
	cfg = load_yaml(base_config_path)
	cfg = copy.deepcopy(cfg)
	cfg["benchmark"] = puzzle_path

	# Write a temp config alongside outputs
	tmp_dir = Path("ising/outputs/Sudoku/tmp_configs")
	tmp_dir.mkdir(parents=True, exist_ok=True)
	tmp_cfg = tmp_dir / f"cfg_{Path(puzzle_path).stem}.yaml"
	save_yaml(cfg, tmp_cfg)

	ans, _ = api.get_hamiltonian_energy(problem_type="Sudoku", config_path=str(tmp_cfg))

	energies = {solver: list(map(float, ans.energies[solver])) for solver in ans.config.solvers}
	states = {solver: ans.states[solver] for solver in ans.config.solvers}
	meta = {
		"benchmark": ans.benchmark,
		"operation_count": ans.operation_count,
		"computation_time": {solver: list(map(float, ans.computation_time[solver])) for solver in ans.config.solvers},
	}
	return energies, states, meta


def aggregate_results(all_results: list[tuple[str, dict, dict, dict]]):
	"""
	Build structures convenient for plotting and CSV export.
	Returns:
	  agg: {solver: {puzzle: [energies...]}}
	  summary: list of rows dicts for CSV/JSON
	"""
	agg: dict[str, dict[str, list[float]]] = {}
	summary_rows: list[dict] = []
	for puzzle_name, energies, _states, meta in all_results:
		for solver, vals in energies.items():
			agg.setdefault(solver, {})[puzzle_name] = vals
			row = {
				"puzzle": puzzle_name,
				"solver": solver,
				"n_runs": len(vals),
				"energy_min": float(np.min(vals)) if len(vals) else np.nan,
				"energy_max": float(np.max(vals)) if len(vals) else np.nan,
				"energy_avg": float(np.mean(vals)) if len(vals) else np.nan,
			}
			summary_rows.append(row)
	return agg, summary_rows


def plot_violins(agg: dict[str, dict[str, list[float]]], out_png: Path, title: str = "Sudoku energies") -> None:
	"""
	For each solver, create a subplot with violins across puzzles. Overlay min/avg/max per puzzle.
	"""
	solvers = list(agg.keys())
	n_solvers = len(solvers)
	fig, axes = plt.subplots(n_solvers, 1, figsize=(14, 4 * n_solvers), squeeze=False)

	for si, solver in enumerate(solvers):
		ax = axes[si, 0]
		puzzle_names = list(agg[solver].keys())
		energy_lists = [agg[solver][p] for p in puzzle_names]

		parts = ax.violinplot(energy_lists, showmeans=False, showextrema=False, showmedians=False)
		for pc in parts['bodies']:
			pc.set_facecolor('#1f77b4')
			pc.set_edgecolor('black')
			pc.set_alpha(0.5)

		# Overlay min/avg/max
		mins = [np.min(e) if len(e) else np.nan for e in energy_lists]
		avgs = [np.mean(e) if len(e) else np.nan for e in energy_lists]
		maxs = [np.max(e) if len(e) else np.nan for e in energy_lists]
		x = np.arange(1, len(puzzle_names) + 1)
		ax.scatter(x, mins, marker='_', color='green', s=200, label='min')
		ax.scatter(x, avgs, marker='o', color='black', s=20, label='avg')
		ax.scatter(x, maxs, marker='_', color='red', s=200, label='max')

		ax.set_title(f"{title} — {solver}")
		ax.set_xticks(x)
		ax.set_xticklabels(puzzle_names, rotation=45, ha='right')
		ax.set_ylabel('Energy')
		ax.grid(True, linestyle='--', alpha=0.3)
		ax.legend(loc='best')

	fig.tight_layout()
	out_png.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_png, dpi=150, bbox_inches='tight')
	plt.close(fig)
	print(f"Saved violin plot to {out_png}")


def save_summary_csv(summary_rows: list[dict], out_csv: Path) -> None:
	import csv
	out_csv.parent.mkdir(parents=True, exist_ok=True)
	if not summary_rows:
		return
	fieldnames = list(summary_rows[0].keys())
	with out_csv.open('w', newline='', encoding='utf-8') as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		for row in summary_rows:
			writer.writerow(row)
	print(f"Saved summary to {out_csv}")


def main():
	parser = argparse.ArgumentParser(description="Sudoku benchmark experiment runner")
	parser.add_argument("--config", type=str, default="ising/inputs/config/config_sudoku.yaml", help="Base config YAML")
	parser.add_argument(
		"--benchmarks",
		type=str,
		nargs="+",
		help="List of 10 Sudoku benchmark files under ./ising/benchmarks/Sudoku/nikoli_100",
	)
	parser.add_argument("--outdir", type=str, default="ising/outputs/Sudoku/experiments", help="Output directory")
	args = parser.parse_args()

	base_cfg = Path(args.config)
	outdir = Path(args.outdir)
	timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
	run_dir = outdir / f"run_{timestamp}"
	run_dir.mkdir(parents=True, exist_ok=True)

	if not args.benchmarks:
		# Placeholder list for user to fill in
		print("Please provide --benchmarks with 10 puzzle paths; example:")
		print("  --benchmarks ./ising/benchmarks/Sudoku/nikoli_100/p1.txt ... p10.txt")
		sys.exit(2)

	all_results: list[tuple[str, dict, dict, dict]] = []
	for puzzle in args.benchmarks:
		puzzle_name = Path(puzzle).stem
		print(f"Running puzzle: {puzzle}")
		energies, states, meta = run_one_puzzle(base_cfg, puzzle)
		all_results.append((puzzle_name, energies, states, meta))

	agg, summary = aggregate_results(all_results)

	# Save raw results for reproducibility
	raw_path = run_dir / "results.json"
	with raw_path.open("w", encoding="utf-8") as f:
		json.dump(
			{
				"results": [
					{
						"puzzle": p,
						"energies": e,
						# states are large arrays; we skip storing by default
						"meta": m,
					}
					for (p, e, _s, m) in all_results
				]
			},
			f,
			indent=2,
		)
	print(f"Saved raw results to {raw_path}")

	save_summary_csv(summary, run_dir / "summary.csv")
	plot_violins(agg, run_dir / "energies_violin.png", title="Sudoku Ising energies")


def plot_energy_results(csv_path: Path, out_png: Path):
	import csv

	# Read CSV
	rows: list[dict] = []
	with Path(csv_path).open('r', encoding='utf-8') as f:
		reader = csv.DictReader(f)
		for r in reader:
			rows.append(r)
	if not rows:
		print(f"No rows found in {csv_path}")
		return

	# Collect ordered puzzles and solvers as they appear
	puzzles_order: list[str] = []
	solvers_order: list[str] = []
	for r in rows:
		p = r['puzzle']
		s = r['solver']
		if p not in puzzles_order:
			puzzles_order.append(p)
		if s not in solvers_order:
			solvers_order.append(s)

	# Map stats: stats[solver][puzzle] = (min, avg, max)
	stats: dict[str, dict[str, tuple[float, float, float]]] = {s: {} for s in solvers_order}
	for r in rows:
		p = r['puzzle']
		s = r['solver']
		try:
			emin = float(r['energy_min']) if r['energy_min'] != '' else float('nan')
			eavg = float(r['energy_avg']) if r['energy_avg'] != '' else float('nan')
			emax = float(r['energy_max']) if r['energy_max'] != '' else float('nan')
		except Exception:
			emin = eavg = emax = float('nan')
		stats[s][p] = (emin, eavg, emax)

	# Plot: single figure, different colors per solver, avg with error bars to min/max
	fig, ax = plt.subplots(figsize=(16, 6))
	x_base = np.arange(len(puzzles_order))
	ns = len(solvers_order)
	width = 0.15 if ns > 1 else 0.0

	for idx, solver in enumerate(solvers_order):
		# Position offset to avoid overlap between solvers
		offset = (idx - (ns - 1) / 2.0) * (width if ns > 1 else 0.0)
		x = x_base + offset
		y_avg = []
		yerr = [[], []]  # [lower, upper]
		for p in puzzles_order:
			emin, eavg, emax = stats[solver].get(p, (np.nan, np.nan, np.nan))
			y_avg.append(eavg)
			low = (eavg - emin) if (not np.isnan(eavg) and not np.isnan(emin)) else np.nan
			high = (emax - eavg) if (not np.isnan(eavg) and not np.isnan(emax)) else np.nan
			yerr[0].append(low)
			yerr[1].append(high)

		# Convert to numpy arrays; mask nan in yerr by setting to 0 and plotting only where y is finite
		y_avg = np.array(y_avg, dtype=float)
		low = np.array(yerr[0], dtype=float)
		high = np.array(yerr[1], dtype=float)

		ax.errorbar(
			x,
			y_avg,
			yerr=[low, high],
			fmt='o-',
			capsize=4,
			label=solver,
			alpha=0.9,
		)

	# Reference line at energy = -81
	ax.axhline(y=-81, color='purple', linestyle='--', linewidth=1.5, label='reference: -81')

	# Aesthetics
	ax.set_title('Sudoku energies across puzzles')
	ax.set_xticks(x_base)
	ax.set_xticklabels(puzzles_order, rotation=45, ha='right')
	ax.set_xlabel('Puzzle')
	ax.set_ylabel('Energy')
	ax.grid(True, linestyle='--', alpha=0.3)
	ax.legend(loc='best', ncols=max(1, len(solvers_order)))

	out_png.parent.mkdir(parents=True, exist_ok=True)
	fig.tight_layout()
	fig.savefig(out_png, dpi=600, bbox_inches='tight')
	plt.close(fig)
	print(f"Saved combined energy plot to {out_png}")


if __name__ == "__main__":
	main()
	# plot_energy_results(
	# 	csv_path=Path("ising/outputs/Sudoku/experiments/run_20251021_005701/summary.csv"),
	# 	out_png=Path("ising/outputs/Sudoku/experiments/run_20251021_005701/combined_energy_plot.png"),
	# )
