#!/usr/bin/env python3
"""
Plot per-benchmark violins for energy and time from a clamping experiment results.json.

Usage:
  python scripts/sudoku/exp/plot_clamping_results.py --results results/sudoku/clamping_experiments/run_YYYYMMDD_HHMMSS/results.json \
    --outdir results/sudoku/clamping_experiments/run_YYYYMMDD_HHMMSS
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_results(path: Path) -> list[dict]:
	with path.open("r", encoding="utf-8") as f:
		data = json.load(f)
	return data.get("results", [])


def plot_energy(results: list[dict], out_png: Path) -> None:
	if not results:
		print("No results to plot.")
		return
	# energies[puzzle][mode] -> list of energies (across solvers)
	energies: dict[str, dict[str, list[float]]] = {}
	for r in results:
		puzzle = r["puzzle"]
		mode = r["mode"]
		for solver_vals in r["energies"].values():
			energies.setdefault(puzzle, {}).setdefault(mode, []).extend([float(v) for v in solver_vals])

	puzzles = sorted(energies.keys())
	modes = sorted({m for mset in energies.values() for m in mset})

	fig, ax = plt.subplots(figsize=(16, 6))
	width = 0.25
	mode_colors = {"iterative": "#1f77b4", "single": "#d62728"}
	base_x = np.arange(len(puzzles))

	labels_used = set()
	for mi, mode in enumerate(modes):
		offset = (mi - (len(modes) - 1) / 2) * width
		positions = []
		data = []
		for pi, p in enumerate(puzzles):
			vals = energies.get(p, {}).get(mode, [])
			if vals:
				positions.append(base_x[pi] + offset)
				data.append(vals)
		if not data:
			continue
		parts = ax.violinplot(data, positions=positions, showmeans=False, showextrema=False, showmedians=False, widths=width*0.9)
		for pc in parts["bodies"]:
			pc.set_facecolor(mode_colors.get(mode, "#2ca02c"))
			pc.set_edgecolor("black")
			pc.set_alpha(0.5)
		meds = [np.median(v) for v in data]
		ax.scatter(
			positions,
			meds,
			marker="o",
			color=mode_colors.get(mode, "#2ca02c"),
			s=20,
			label=mode if mode not in labels_used else None,
		)
		labels_used.add(mode)

	ax.axhline(y=-81, color="purple", linestyle="--", linewidth=1.0, label="ideal -81")
	ax.set_title("Energy per benchmark (iterative vs single)")
	ax.set_ylabel("Energy")
	ax.set_xticks(base_x)
	ax.set_xticklabels(puzzles, rotation=45, ha="right")
	ax.grid(True, linestyle="--", alpha=0.3)
	ax.legend(loc="best")

	fig.tight_layout()
	out_png.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_png, dpi=200, bbox_inches="tight")
	plt.close(fig)
	print(f"Saved energy plot to {out_png}")


def plot_time(results: list[dict], out_png: Path) -> None:
	if not results:
		print("No results to plot.")
		return
	# times[puzzle][mode] -> list of wall times (secs)
	wall_times: dict[str, dict[str, list[float]]] = {}
	# comp_times[puzzle][mode] -> list of solver computation totals per run (secs)
	comp_times: dict[str, dict[str, list[float]]] = {}
	for r in results:
		puzzle = r["puzzle"]
		mode = r["mode"]
		wall_times.setdefault(puzzle, {}).setdefault(mode, []).append(float(r["timing"]["wall_time_incl_preprocess_s"]))
		# Mean solver computation time across all solver runs (all solvers) for this experiment run
		ctimes = []
		for vals in r["meta"]["computation_time"].values():
			ctimes.extend([float(v) for v in vals])
		if ctimes:
			comp_times.setdefault(puzzle, {}).setdefault(mode, []).append(float(np.mean(ctimes)))
		else:
			comp_times.setdefault(puzzle, {}).setdefault(mode, []).append(0.0)

	puzzles = sorted(wall_times.keys())
	modes = sorted({m for mset in wall_times.values() for m in mset})

	def _make_plot(data_map: dict[str, dict[str, list[float]]], title: str, path: Path, color_iter="#1f77b4", color_single="#d62728"):
		if not puzzles:
			print(f"No data for {title}")
			return
		fig, ax = plt.subplots(figsize=(16, 6))
		width = 0.35
		base_x = np.arange(len(puzzles))
		labels_used = set()
		for mi, mode in enumerate(modes):
			offset = (mi - (len(modes) - 1) / 2) * width
			heights = []
			positions = []
			for pi, p in enumerate(puzzles):
				vals = data_map.get(p, {}).get(mode, [])
				if vals:
					positions.append(base_x[pi] + offset)
					heights.append(float(np.mean(vals)))
			if not positions:
				continue
			ax.bar(
				positions,
				heights,
				width=width * 0.9,
				color=color_iter if mode == "iterative" else color_single,
				alpha=0.7,
				label=mode if mode not in labels_used else None,
			)
			labels_used.add(mode)
		ax.set_title(f"{title} (mean across runs)")
		ax.set_ylabel("Seconds")
		ax.set_xticks(base_x)
		ax.set_xticklabels(puzzles, rotation=45, ha="right")
		ax.grid(True, linestyle="--", alpha=0.3)
		ax.legend(loc="best")
		fig.tight_layout()
		path.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(path, dpi=200, bbox_inches="tight")
		plt.close(fig)
		print(f"Saved {title.lower()} plot to {path}")

	# Computation time (solver) plot - mean solver time per run, averaged across runs if multiple
	comp_path = out_png.with_name(out_png.stem.replace("time", "computation_time") + out_png.suffix)
	_make_plot(comp_times, "Solver computation time per benchmark (mean per run)", comp_path)
	# Wall time plot - includes preprocessing
	_make_plot(wall_times, "Wall-clock time per benchmark (mean per run)", out_png)


def main():
	parser = argparse.ArgumentParser(description="Plot violin charts from clamping experiment results.json")
	parser.add_argument("--results", type=str, required=True, help="Path to results.json from clamping experiment")
	parser.add_argument(
		"--outdir",
		type=str,
		default=None,
		help="Directory to save plots (default: alongside results.json)",
	)
	args = parser.parse_args()

	results_path = Path(args.results)
	results = load_results(results_path)
	outdir = Path(args.outdir) if args.outdir else results_path.parent
	outdir.mkdir(parents=True, exist_ok=True)

	plot_energy(results, outdir / "energy_per_benchmark.png")
	plot_time(results, outdir / "time_per_benchmark.png")


if __name__ == "__main__":
	main()
