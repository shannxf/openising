#!/usr/bin/env python3
"""
Visualize Sudoku solutions produced by the ising pipeline.
- Runs the API for problem_type="Sudoku" with the provided config (defaults to the sample config)
- Picks the best energy solution per solver
- Decodes to a 9x9 grid and saves a PNG under ising/outputs/Sudoku/
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from ising import api
from ising.stages.sudoku_parser_stage import SudokuParserStage
from ising.postprocessing.sudoku_plot import decode_sudoku_state, complete_solution_state, save_sudoku_plot


def main():
    parser = argparse.ArgumentParser(description="Run Sudoku through Ising and visualize solutions")
    parser.add_argument(
        "--config",
        type=str,
        default="ising/inputs/config/config_sudoku.yaml",
        help="Path to Sudoku config yaml",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="ising/outputs/Sudoku",
        help="Directory to save solution plots",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ans, _ = api.get_hamiltonian_energy(problem_type="Sudoku", config_path=args.config)

    # For each solver, pick the best energy state and visualize
    for solver in ans.config.solvers:
        energies = np.array(ans.energies[solver])
        best_idx = int(np.argmin(energies))
        best_state = ans.states[solver][best_idx]
        if best_state is None:
            print(f"No solution found by solver {solver}, skipping visualization.")
            continue
        if ans.config.sudoku_clamp:
            complete_state = complete_solution_state(
                lam=ans.config.sudoku_lam,
                reward=ans.config.sudoku_reward,
                solver_solution_state=np.array(best_state),
                clues=SudokuParserStage._parse_sudoku_file(Path(ans.config.benchmark)),
                iterative_clamping_enabled=getattr(ans.config, "sudoku_iterative_clamping_enabled", True),
            )
        else:
            complete_state = best_state
        grid = decode_sudoku_state(complete_state)

        title = f"Sudoku ({ans.benchmark}) - {solver} best E={energies[best_idx]:.2f}"
        outfile = outdir / f"{ans.benchmark}_{solver}_best.png"
        save_sudoku_plot(grid, outfile=str(outfile), title=title)


if __name__ == "__main__":
    main()
