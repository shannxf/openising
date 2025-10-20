# Pointer to repo-top
export TOP=$(git rev-parse --show-toplevel)

# Make sure to include 
export PYTHONPATH="$TOP"

# If a python virtual env is present, activate it
CONDA_AUTO_ACTIVATE_BASE=false
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ising

python sudoku_benchmark_exp.py \
  --config ising/inputs/config/config_sudoku.yaml \
  --benchmarks \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2203e_diff-easy.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2202m_diff-medium.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1810h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2204e_diff-easy.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2110m_diff-medium.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2110h2_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1912e_diff-easy.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1908m_diff-medium.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2208h1_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2209m_diff-medium.txt \
  --outdir ising/outputs/Sudoku/experiments