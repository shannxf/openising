# Pointer to repo-top
export TOP=$(git rev-parse --show-toplevel)

# Make sure to include 
export PYTHONPATH="$TOP"

# If a python virtual env is present, activate it
CONDA_AUTO_ACTIVATE_BASE=false
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ising

python sudoku_exp.py \
  --config ising/inputs/config/config_sudoku.yaml \
  --benchmarks \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1810h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1902h-2_diff-unknown.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1903h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1905h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1907h1_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1907h2_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1908h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1909h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1910h1_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1911h2_diff-hard.txt \
  --outdir ising/outputs/Sudoku/experiments