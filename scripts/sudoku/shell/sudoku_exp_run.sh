# Pointer to repo-top
export TOP=$(git rev-parse --show-toplevel)
cd "$TOP"

# Make sure to include 
export PYTHONPATH="$TOP"

# If a python virtual env is present, activate it
CONDA_AUTO_ACTIVATE_BASE=false
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ising

python scripts/sudoku/exp/sudoku_exp.py \
  --config ising/inputs/config/config_sudoku.yaml \
  --benchmarks \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1810h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1902h-2_diff-unknown.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1905h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1909h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2009h2_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2103h2_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2201h2_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2208h1_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2209h2_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2306h2_diff-hard.txt \
  --outdir results/sudoku/experiments