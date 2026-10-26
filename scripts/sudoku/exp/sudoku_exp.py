#!/usr/bin/env python3
"""
Run Sudoku experiments on multiple benchmark puzzles, comparing 3 configurations:
  1. EC      = exact-cover mapping  + iterative clamping
  2. ORIG_IC = original pairwise   + iterative clamping
  3. ORIG_NC = original pairwise   + no iterative clamping (single-clue clamping)

For each (puzzle, config) we run nb_runs trials and aggregate energy statistics.
The output is a violin plot with 3 violins per puzzle (one per config), plus
internal results in JSON/CSV for later inspection.

Usage:
  python scripts/sudoku/exp/sudoku_exp.py \\
    --config ising/inputs/config/config_sudoku.yaml \\
    --benchmarks p1.txt p2.txt ... p10.txt \\
    --outdir results/sudoku/experiments

Smoke test:
  python scripts/sudoku/exp/sudoku_exp.py --smoke   # uses 1 puzzle, 2 runs per config
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from ising import api


# ── 4 configurations to compare ──────────────────────────────────────────────
CONFIGS = [
    # (label,  sudoku_exact_cover, sudoku_iterative_clamping_enabled)
    ("EC",      True,  True),
    ("EC_NC",   True,  False),
    ("ORIG_IC", False, True),
    ("ORIG_NC", False, False),
]
CONFIG_COLORS = {
    "EC":      "#1565c0",   # blue
    "EC_NC":   "#26a69a",   # teal
    "ORIG_IC": "#d32f2f",   # red
    "ORIG_NC": "#f9a825",   # amber
}
CONFIG_LABELS = {
    "EC":      "EC + iter-clamping",
    "EC_NC":   "EC (no iter-clamping)",
    "ORIG_IC": "Original + iter-clamping",
    "ORIG_NC": "Original (no iter-clamping)",
}


def load_yaml(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f)


def run_one(base_cfg_path: Path, puzzle_path: str, label: str,
            sudoku_exact_cover: bool, iterative_clamping: bool,
            nb_runs_override: int | None = None,
            solver_override: str | None = None,
            iter_override: int | None = None,
            multiprocessing_override: bool | None = None,
            nb_cores_override: int | None = None) -> dict:
    """Run the API once for (puzzle, config), return per-solver results."""
    cfg = copy.deepcopy(load_yaml(base_cfg_path))
    cfg["benchmark"] = puzzle_path
    cfg["sudoku_exact_cover"] = sudoku_exact_cover
    cfg["sudoku_iterative_clamping_enabled"] = iterative_clamping
    if nb_runs_override is not None:
        cfg["nb_runs"] = nb_runs_override
    if solver_override is not None:
        cfg["solvers"] = [solver_override]
    if iter_override is not None:
        cfg["iter_list"] = iter_override
    if multiprocessing_override is not None:
        cfg["use_multiprocessing"] = bool(multiprocessing_override)
    if nb_cores_override is not None:
        cfg["nb_cores"] = int(nb_cores_override)

    tmp_dir = Path("results/sudoku/tmp_configs")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    solver_tag = solver_override if solver_override else "default"
    tmp_cfg = tmp_dir / f"cfg_{Path(puzzle_path).stem}_{label}_{solver_tag}.yaml"
    save_yaml(cfg, tmp_cfg)

    # wall-clock the entire pipeline so we can separate preprocessing
    # (clamping + QUBO build + Ising conversion) from solver-only time
    t0_wall = time.perf_counter()
    try:
        ans, _ = api.get_hamiltonian_energy(
            problem_type="Sudoku",
            config_path=str(tmp_cfg),
            logging_level=logging.WARNING,
        )
    except ValueError as e:
        # Clamping (typically iterative) determined every variable before any
        # solver call. The unique fixed point of constraint propagation IS the
        # valid Sudoku solution, so we record it as solved with optimum
        # energy and zero solver time. (The generator's check raises a
        # ValueError starting with "All variables are clamped"; any other
        # ValueError is genuine and we re-raise.)
        if not str(e).startswith("All variables are clamped"):
            raise
        elapsed = float(time.perf_counter() - t0_wall)
        n_target = int(cfg.get("nb_runs", 1)) or 1
        solver_list = list(cfg.get("solvers", ["bSB"]))
        s0 = solver_list[0]
        return {
            "energies":         {s0: [-81.0] * n_target},
            "computation_time": {s0: [0.0]    * n_target},
            "preprocess_time":  elapsed,
            "per_trial_wall":   {s0: [elapsed / n_target] * n_target},
            "total_wall_time":  elapsed,
            "operation_count":  {s0: 0},
            "solvers":          solver_list,
            "fully_clamped":    True,
        }

    total_wall = float(time.perf_counter() - t0_wall)

    solver_trial_times = {s: list(map(float, ans.computation_time[s])) for s in ans.config.solvers}
    # preprocess_time = full pipeline time minus sum of all solver-trial times
    solver_total = sum(sum(v) for v in solver_trial_times.values())
    preprocess_time = max(0.0, total_wall - solver_total)

    # per-trial wall-clock (with preprocessing amortised across the trials
    # that actually ran -- early stopping can reduce this number)
    n_trials = max((len(v) for v in solver_trial_times.values()), default=1) or 1
    per_trial_wall = {
        s: [t + preprocess_time / n_trials for t in solver_trial_times[s]]
        for s in solver_trial_times
    }

    return {
        "energies": {s: list(map(float, ans.energies[s])) for s in ans.config.solvers},
        "computation_time": solver_trial_times,
        "preprocess_time": preprocess_time,
        "per_trial_wall": per_trial_wall,
        "total_wall_time": total_wall,
        "operation_count": {s: ans.operation_count[s] for s in ans.config.solvers},
        "solvers": list(ans.config.solvers),
        "fully_clamped": False,
    }


def plot_violins_3way(results: list[dict], out_png: Path, title: str = "Sudoku energies"):
    """
    `results` is a list with one entry per puzzle. Each entry:
      {"puzzle": str, "by_label": {label: {"energies": {solver: [floats]}, ...}}}

    For each solver, draw one subplot. x-axis = puzzles. At each x-tick we plot
    3 violins (one per CONFIG label) side by side, coloured by config.
    """
    if not results:
        print("No results to plot")
        return
    # discover solvers and present configs from whatever is actually in the pkl
    solvers: list[str] = []
    for r in results:
        for data in r["by_label"].values():
            if data.get("solvers"):
                solvers = data["solvers"]; break
        if solvers: break
    if not solvers:
        print("No solvers found in results, skipping plot"); return
    n_solvers = len(solvers)
    present = {l for r in results for l in r["by_label"]}
    configs_present = [c for c in CONFIGS if c[0] in present]
    fig, axes = plt.subplots(n_solvers, 1, figsize=(max(14, 1.4*len(results)), 4*n_solvers), squeeze=False)

    n_cfg = max(len(configs_present), 1)
    width = 0.8 / n_cfg

    for si, solver in enumerate(solvers):
        ax = axes[si, 0]
        puzzle_names = [r["puzzle"] for r in results]
        x_base = np.arange(len(puzzle_names))

        # collect per-config energy lists, indexed by puzzle
        for ci, (label, _, _) in enumerate(configs_present):
            offset = (ci - (n_cfg - 1) / 2.0) * width
            xs = x_base + offset
            energy_lists = [r["by_label"].get(label, {}).get("energies", {}).get(solver, []) for r in results]

            # filter empty lists for violinplot (it errors on empty)
            valid_xs, valid_data = [], []
            for x, e in zip(xs, energy_lists):
                if len(e) > 0:
                    valid_xs.append(x); valid_data.append(e)
            if valid_data:
                parts = ax.violinplot(valid_data, positions=valid_xs, widths=width*0.9,
                                       showmeans=False, showextrema=False, showmedians=False)
                for pc in parts["bodies"]:
                    pc.set_facecolor(CONFIG_COLORS[label])
                    pc.set_edgecolor("black")
                    pc.set_alpha(0.55)
                    pc.set_linewidth(0.6)

            # min/avg/max overlays
            mins = [np.min(e) if len(e) else np.nan for e in energy_lists]
            avgs = [np.mean(e) if len(e) else np.nan for e in energy_lists]
            maxs = [np.max(e) if len(e) else np.nan for e in energy_lists]
            ax.scatter(xs, mins, marker="_", color=CONFIG_COLORS[label], s=180, lw=2)
            ax.scatter(xs, avgs, marker="o", color=CONFIG_COLORS[label],
                       s=22, edgecolors="black", linewidths=0.5, zorder=4,
                       label=CONFIG_LABELS[label] if si == 0 else None)
            ax.scatter(xs, maxs, marker="_", color=CONFIG_COLORS[label], s=180, lw=2)

        ax.axhline(-81, color="purple", ls="--", lw=1.0, alpha=0.7,
                   label="optimum = -81" if si == 0 else None)
        ax.set_title(f"{title} — {solver}")
        ax.set_xticks(x_base)
        ax.set_xticklabels(puzzle_names, rotation=45, ha="right")
        ax.set_ylabel("Energy")
        ax.grid(True, ls="--", alpha=0.3)
        if si == 0:
            ax.legend(loc="best", ncol=2, fontsize=9)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved violin plot → {out_png}")


def plot_walltime_violins(results: list[dict], out_png: Path,
                          title: str = "Sudoku per-trial wall-clock time"):
    """
    Per-trial wall-clock time (preprocessing amortised across trials).
    Same layout as plot_violins_3way but pulls `per_trial_wall` instead of
    `energies`, and uses a log y-axis since times span 1-2 orders of magnitude.
    """
    if not results:
        print("No results to plot"); return
    solvers: list[str] = []
    for r in results:
        for data in r["by_label"].values():
            if data.get("solvers"):
                solvers = data["solvers"]; break
        if solvers: break
    if not solvers:
        print("No solvers found in results, skipping plot"); return
    n_solvers = len(solvers)
    present = {l for r in results for l in r["by_label"]}
    configs_present = [c for c in CONFIGS if c[0] in present]
    n_cfg = max(len(configs_present), 1)
    width = 0.8 / n_cfg

    fig, axes = plt.subplots(n_solvers, 1, figsize=(max(14, 1.4*len(results)), 4*n_solvers), squeeze=False)
    for si, solver in enumerate(solvers):
        ax = axes[si, 0]
        puzzle_names = [r["puzzle"] for r in results]
        x_base = np.arange(len(puzzle_names))

        for ci, (label, _, _) in enumerate(configs_present):
            offset = (ci - (n_cfg - 1) / 2.0) * width
            xs = x_base + offset
            time_lists = [r["by_label"].get(label, {}).get("per_trial_wall", {}).get(solver, []) for r in results]

            valid_xs, valid_data = [], []
            for x, t in zip(xs, time_lists):
                if len(t) > 0:
                    valid_xs.append(x); valid_data.append(t)
            if valid_data:
                parts = ax.violinplot(valid_data, positions=valid_xs, widths=width*0.9,
                                       showmeans=False, showextrema=False, showmedians=False)
                for pc in parts["bodies"]:
                    pc.set_facecolor(CONFIG_COLORS[label])
                    pc.set_edgecolor("black"); pc.set_alpha(0.55); pc.set_linewidth(0.6)

            mins = [np.min(t) if len(t) else np.nan for t in time_lists]
            avgs = [np.mean(t) if len(t) else np.nan for t in time_lists]
            maxs = [np.max(t) if len(t) else np.nan for t in time_lists]
            ax.scatter(xs, mins, marker="_", color=CONFIG_COLORS[label], s=180, lw=2)
            ax.scatter(xs, avgs, marker="o", color=CONFIG_COLORS[label],
                       s=22, edgecolors="black", linewidths=0.5, zorder=4,
                       label=CONFIG_LABELS[label] if si == 0 else None)
            ax.scatter(xs, maxs, marker="_", color=CONFIG_COLORS[label], s=180, lw=2)

        ax.set_yscale("log")
        ax.set_title(f"{title} — {solver}")
        ax.set_xticks(x_base)
        ax.set_xticklabels(puzzle_names, rotation=45, ha="right")
        ax.set_ylabel("Per-trial wall-clock time (s, log scale)\n[solver time + preprocess/n_trials]")
        ax.grid(True, ls="--", alpha=0.3, which="both")
        if si == 0:
            ax.legend(loc="best", ncol=2, fontsize=9)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved wall-clock violin plot → {out_png}")


def save_summary_csv(results: list[dict], out_csv: Path):
    import csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        for label, _, _ in CONFIGS:
            if label not in r["by_label"]:
                continue
            data = r["by_label"][label]
            for solver in data["solvers"]:
                e = data["energies"][solver]
                wall = data.get("per_trial_wall", {}).get(solver, [])
                rows.append({
                    "puzzle": r["puzzle"],
                    "config": label,
                    "solver": solver,
                    "n_runs": len(e),
                    "energy_min": float(np.min(e)) if e else np.nan,
                    "energy_max": float(np.max(e)) if e else np.nan,
                    "energy_avg": float(np.mean(e)) if e else np.nan,
                    "mean_compute_time": float(np.mean(data["computation_time"][solver])) if data["computation_time"][solver] else np.nan,
                    "preprocess_time": float(data.get("preprocess_time", float("nan"))),
                    "total_wall_time": float(data.get("total_wall_time", float("nan"))),
                    "mean_per_trial_wall": float(np.mean(wall)) if wall else np.nan,
                    "ops": data["operation_count"].get(solver, 0),
                })
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames); w.writeheader()
        for r in rows: w.writerow(r)
    print(f"Saved CSV summary → {out_csv}")


def save_raw_pickle(results: list[dict], out_pkl: Path):
    """Save full per-trial energies/times for later analysis (no states to keep size small)."""
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with out_pkl.open("wb") as f:
        pickle.dump(results, f)
    print(f"Saved raw pickle → {out_pkl}")


def save_raw_json(results: list[dict], out_json: Path):
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved raw JSON → {out_json}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="ising/inputs/config/config_sudoku.yaml")
    parser.add_argument("--benchmarks", type=str, nargs="+")
    parser.add_argument("--outdir", type=str, default="results/sudoku/experiments")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: 1 puzzle, 2 runs per config (fast sanity check)")
    parser.add_argument("--nb_runs", type=int, default=None,
                        help="Override config nb_runs (e.g. for smoke tests)")
    parser.add_argument("--solver", type=str, default=None,
                        help="Override config solvers list (e.g. SA, bSB)")
    parser.add_argument("--iter", type=int, default=None,
                        help="Override config iter_list (e.g. for SA which may need fewer)")
    parser.add_argument("--configs", type=str, default=None,
                        help="Comma-separated subset of config labels to run "
                             "(e.g. 'EC_NC' to run only the EC + single-clamp config)")
    parser.add_argument("--multiprocessing", action="store_true",
                        help="Enable use_multiprocessing in the config "
                             "(parallelises trials across cores)")
    parser.add_argument("--nb_cores", type=int, default=None,
                        help="Override config nb_cores (used only with --multiprocessing)")
    args = parser.parse_args()

    base_cfg = Path(args.config)

    if args.smoke:
        args.benchmarks = args.benchmarks or [
            "./ising/benchmarks/Sudoku/nikoli_100/nhk1905h_diff-hard.txt"
        ]
        args.nb_runs = 2
        print(">>> SMOKE TEST MODE: 1 puzzle, 2 runs per config")

    if not args.benchmarks:
        print("ERROR: provide --benchmarks p1.txt p2.txt ..."); sys.exit(2)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.outdir) / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {run_dir}")

    # optionally restrict to a subset of configs
    if args.configs:
        wanted = set(s.strip() for s in args.configs.split(","))
        configs_to_run = [c for c in CONFIGS if c[0] in wanted]
        missing = wanted - {c[0] for c in CONFIGS}
        if missing:
            print(f"WARNING: unknown config labels: {sorted(missing)}")
        print(f"Restricting to configs: {[c[0] for c in configs_to_run]}")
    else:
        configs_to_run = CONFIGS

    results: list[dict] = []
    total_jobs = len(args.benchmarks) * len(configs_to_run)
    job_id = 0
    t_start = dt.datetime.now()

    for puzzle in args.benchmarks:
        puzzle_name = Path(puzzle).stem
        entry = {"puzzle": puzzle_name, "puzzle_path": puzzle, "by_label": {}}
        for label, ec, ic in configs_to_run:
            job_id += 1
            t0 = dt.datetime.now()
            print(f"\n[{job_id}/{total_jobs}] puzzle={puzzle_name}  config={label}  "
                  f"(exact_cover={ec}, iter_clamp={ic})")
            data = run_one(base_cfg, puzzle, label,
                           sudoku_exact_cover=ec, iterative_clamping=ic,
                           nb_runs_override=args.nb_runs,
                           solver_override=args.solver,
                           iter_override=args.iter,
                           multiprocessing_override=(True if args.multiprocessing else None),
                           nb_cores_override=args.nb_cores)
            elapsed = (dt.datetime.now() - t0).total_seconds()
            entry["by_label"][label] = data
            mins = {s: min(e) for s, e in data["energies"].items() if e}
            print(f"   done in {elapsed:.1f}s   min energies: {mins}")
        results.append(entry)

        # save partial results so we don't lose progress on long runs
        save_raw_pickle(results, run_dir / "results.pkl")
        save_summary_csv(results, run_dir / "summary.csv")

    save_raw_pickle(results, run_dir / "results.pkl")
    save_raw_json(results,   run_dir / "results.json")
    save_summary_csv(results, run_dir / "summary.csv")
    plot_violins_3way(results, run_dir / "energies_violin.png",
                      title="Sudoku energies")
    plot_walltime_violins(results, run_dir / "walltime_violin.png",
                          title="Sudoku per-trial wall-clock time")

    total = (dt.datetime.now() - t_start).total_seconds()
    print(f"\n=== ALL DONE in {total/60:.1f} min ===")
    print(f"   results in: {run_dir}")


if __name__ == "__main__":
    main()
