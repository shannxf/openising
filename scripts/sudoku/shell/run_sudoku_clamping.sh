#!/usr/bin/env bash
# Run the Sudoku clamping comparison experiment across a list of benchmarks.
# Update the BENCHMARKS array to add/remove puzzles.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
CONFIG_PATH="${PROJECT_ROOT}/ising/inputs/config/config_sudoku.yaml"
OUTPUT_DIR="${PROJECT_ROOT}/results/sudoku/clamping_experiments"

BENCHMARKS=(
    "${PROJECT_ROOT}/ising/benchmarks/Sudoku/nikoli_100/nhk1810h_diff-hard.txt"
    "${PROJECT_ROOT}/ising/benchmarks/Sudoku/nikoli_100/nhk1902h-2_diff-unknown.txt"
    "${PROJECT_ROOT}/ising/benchmarks/Sudoku/nikoli_100/nhk1905h_diff-hard.txt"
    "${PROJECT_ROOT}/ising/benchmarks/Sudoku/nikoli_100/nhk1909h_diff-hard.txt"
    "${PROJECT_ROOT}/ising/benchmarks/Sudoku/nikoli_100/nhk2009h2_diff-hard.txt"
    "${PROJECT_ROOT}/ising/benchmarks/Sudoku/nikoli_100/nhk2103h2_diff-hard.txt"
    "${PROJECT_ROOT}/ising/benchmarks/Sudoku/nikoli_100/nhk2201h2_diff-hard.txt"
    "${PROJECT_ROOT}/ising/benchmarks/Sudoku/nikoli_100/nhk2208h1_diff-hard.txt"
    "${PROJECT_ROOT}/ising/benchmarks/Sudoku/nikoli_100/nhk2209h2_diff-hard.txt"
    "${PROJECT_ROOT}/ising/benchmarks/Sudoku/nikoli_100/nhk2306h2_diff-hard.txt"
)

python "${PROJECT_ROOT}/scripts/sudoku/exp/sudoku_clamping_exp.py" \
    --config "${CONFIG_PATH}" \
    --benchmarks "${BENCHMARKS[@]}" \
    --outdir "${OUTPUT_DIR}" \
    --modes iterative single
