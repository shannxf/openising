import logging
import sys
from pathlib import Path
import os

os.environ["MKL_NUM_THREADS"] = str(4)
os.environ["NUMEXPR_NUM_THREADS"] = str(4)
os.environ["OMP_NUM_THREADS"] = str(4)
os.environ["OPENBLAS_NUM_THREADS"] = str(4)

import numpy as np
from ising import api


# Initialize the logger
logging_level = logging.INFO
logging_format = "%(asctime)s - %(filename)s - %(funcName)s +%(lineno)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging_level, format=logging_format, stream=sys.stdout)

# Input file directory
# problem_type = "LDPC"  # Specify the problem type [Maxcut, TSP, ATSP, MIMO, Sudoku, LDPC]
# config_path = "ising/inputs/config/config_ldpc.yaml"

problem_type = "Sudoku"
config_path = "ising/inputs/config/config_sudoku.yaml"

# Run the Ising model simulation
ans, debug_info = api.get_hamiltonian_energy(
    problem_type=problem_type,
    config_path=config_path,
    logging_level=logging_level,
)

# Output summary file
output_file = Path(f"./simulation_summary_{ans.benchmark}.pkl")
solvers = ans.config.solvers
mean_computation_time = {solver: np.mean(ans.computation_time[solver]) for solver in solvers}
comp_str = " ".join([f"{mean_computation_time[solver]:.4f}s" for solver in solvers])
solver_str = " ".join(solvers)
operation_str = " ".join([f"{ans.operation_count[solver]}" for solver in solvers])
if problem_type == "MIMO":
    logging.info("BER: %s", ans.BER)
    BER_str = " ".join([str(ans.BER[solver]) for solver in solvers])
    with Path.open(output_file, "a") as f:
        f.write("\n")
        f.write("=====================\n")
        f.write(f"results of running {ans.benchmark} with {config_path.split('/')[-1]}:\n")
        f.write(f"logfile discriminator: {ans.config.logfile_discrimination}\n")
        f.write("=====================\n")
        f.write("MIMO results:\n")
        f.write(f"SNR|BER  {solver_str}\n")
        f.write(f"{ans.SNR}|     {BER_str}\n")
        f.write("\n")
        f.write("=====================\n")
        f.write("Simulation results:\n")
        f.write(f"solver| {solver_str}\n")
        f.write(f"computation time| {comp_str}\n")
        f.write(f"operation count| {operation_str}\n")
elif problem_type == "LDPC":
    # LDPC: write BER per solver if available
    try:
        logging.info("LDPC BER: %s", ans.BER)
        BER_str = " ".join([f"{ans.BER[solver]:.6f}" for solver in solvers])
    except Exception:
        BER_str = ""

    with Path.open(output_file, "a") as f:
        f.write("\n")
        f.write("=====================\n")
        f.write(f"results of running {ans.benchmark} with {config_path.split('/')[-1]}:\n")
        f.write(f"logfile discriminator: {ans.config.logfile_discrimination}\n")
        f.write("=====================\n")
        f.write("LDPC results:\n")
        # include SNR if present in config
        snr = getattr(ans.config, 'ldpc_snr_db', None)
        if snr is not None:
            f.write(f"SNR|BER  {solver_str}\n")
            f.write(f"{snr}|     {BER_str}\n")
        else:
            f.write(f"BER  {solver_str}\n")
            f.write(f"{BER_str}\n")
        f.write("\n")
        f.write("=====================\n")
        f.write("Simulation results:\n")
        f.write(f"solver| {solver_str}\n")
        f.write(f"computation time| {comp_str}\n")
        f.write(f"operation count| {operation_str}\n")
        f.write("\n")

else:
    benchmark = ans.benchmark
    energies = ans.energies
    best_found = ans.best_found
    energy_max = {solver: np.max(energies[solver]) for solver in solvers}
    max_en_str = " ".join([f"{energy_max[solver]:.4f}" for solver in solvers])
    energy_min = {solver: np.min(energies[solver]) for solver in solvers}
    min_en_str = " ".join([f"{energy_min[solver]:.4f}" for solver in solvers])
    energy_avg = {solver: np.mean(energies[solver]) for solver in solvers}
    avg_en_str = " ".join([f"{energy_avg[solver]:.4f}" for solver in solvers])

    with Path.open(output_file, "a") as f:
        f.write("\n")
        f.write("=====================\n")
        f.write(f"results of running {ans.benchmark} with {config_path.split('/')[-1]}:\n")
        f.write(f"logfile discriminator: {ans.config.logfile_discrimination}\n")
        if np.isfinite(best_found):
            f.write(f"reference energy {best_found}\n")
        f.write("=====================\n")
        f.write("Simulation results:\n")
        f.write(f"solver| {solver_str}\n")
        f.write(f"energy max| {max_en_str}\n")
        f.write(f"energy min| {min_en_str}\n")
        f.write(f"energy avg| {avg_en_str}\n")
        f.write(f"computation time| {comp_str}\n")
        # Only print TTT and relative error if a finite reference is known
        if np.isfinite(best_found):
            relative_error = {
                solver: np.abs(np.array(energies[solver]) - best_found) / np.abs(best_found) for solver in solvers
            }
            tts = {
                solver: mean_computation_time[solver]
                * np.log(1 - 0.99)
                / np.log(
                    1 - np.sum(relative_error[solver] <= 0.1) / ans.config.nb_runs
                    if (((np.max(relative_error[solver]) > 0.1)
                    and (np.min(relative_error[solver]) <= 0.1))
                    or np.min(relative_error[solver] > 0.1))
                    else 1- 0.99
                )
                for solver in solvers
            }
            approximation = {
                solver: 100 * np.abs(energy_avg[solver] - best_found) / np.abs(best_found) for solver in solvers
            }
            approx_str = " ".join([f"{approximation[solver]:.2f}%" for solver in solvers])
            tts_str = " ".join([f"{tts[solver]:.4f}s" for solver in solvers])
            f.write(f"TTT 0.9| {tts_str}\n")
            f.write(f"relative error| {approx_str}\n")
        f.write(f"operation count| {operation_str}\n")
        f.write("\n")

    logging.info(
        "benchmark: %s, energy max: %s, min: %s, avg: %s",
        benchmark,
        energy_max,
        energy_min,
        energy_avg,
    )
