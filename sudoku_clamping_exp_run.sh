# Pointer to repo-top
export TOP=$(git rev-parse --show-toplevel)

# Make sure to include
export PYTHONPATH="$TOP"

# If a python virtual env is present, activate it
CONDA_AUTO_ACTIVATE_BASE=false
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ising

python sudoku_clamping_exp.py \
  --config ising/inputs/config/config_sudoku.yaml \
  --modes iterative single \
  --outdir ising/outputs/Sudoku/clamping_experiments \
  --benchmarks \
  ./ising/benchmarks/Sudoku/nikoli_100/170714_sd_easy_diff-unknown.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk170929sd_diff-super_difficult.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1908m_diff-medium.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1810h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1902h-2_diff-unknown.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1912e_diff-easy.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1903h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1905h_diff-hard.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk2105m_diff-medium.txt \
  ./ising/benchmarks/Sudoku/nikoli_100/nhk1907h1_diff-hard.txt \
