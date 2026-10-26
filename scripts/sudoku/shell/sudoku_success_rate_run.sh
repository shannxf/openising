# Run all 4 configurations once each on every puzzle in nikoli_100,
# to measure per-config solve rate stratified by puzzle difficulty.
#
# Total: 100 puzzles x 4 configs x 1 trial. Wall-clock estimate ~7-11h.
# Incremental saves: results.pkl + summary.csv after every puzzle, so
# partial progress is preserved if the run is interrupted.

export TOP=$(git rev-parse --show-toplevel)
cd "$TOP"
export PYTHONPATH="$TOP"

CONDA_AUTO_ACTIVATE_BASE=false
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ising

python scripts/sudoku/exp/sudoku_exp.py \
  --nb_runs 1 \
  --config ising/inputs/config/config_sudoku.yaml \
  --outdir results/sudoku/success_rate \
  --benchmarks $(ls ising/benchmarks/Sudoku/nikoli_100/*.txt | sort)
