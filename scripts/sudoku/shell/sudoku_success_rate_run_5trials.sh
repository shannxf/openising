# Like sudoku_success_rate_run.sh, but with 5 trials per (puzzle, config)
# and trial-level multiprocessing so the 5 trials run in parallel and the
# wall-clock is comparable to a 1-trial sequential run.
#
# Total: 100 puzzles x 4 configs x 5 trials, parallel across nb_cores.
# Estimate ~15-20 hours. Incremental saves after every puzzle.

export TOP=$(git rev-parse --show-toplevel)
cd "$TOP"
export PYTHONPATH="$TOP"

CONDA_AUTO_ACTIVATE_BASE=false
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ising

python scripts/sudoku/exp/sudoku_exp.py \
  --nb_runs 5 \
  --multiprocessing \
  --nb_cores 16 \
  --config ising/inputs/config/config_sudoku.yaml \
  --outdir results/sudoku/success_rate \
  --benchmarks $(ls ising/benchmarks/Sudoku/nikoli_100/*.txt | sort)
