#!/usr/bin/env bash
# Launch the wide-SNR (-5..25 dB step 5) random-pool comparison runs for
# n = 32, 64, 128 in parallel. Throttled to 2 threads per process so it
# coexists with the already-running bphard runs on a 20-core machine.
#
# Usage:
#   bash scripts/ldpc/shell/launch_mega_random_wide.sh

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-/home/r1017052/miniforge3/envs/ising/bin/python}"
SCRIPT="${REPO}/scripts/ldpc/exp/run_ber_comparison_wide.py"

cd "${REPO}"
mkdir -p results/ldpc/ber_compare

# 2 threads per process. With 3 random-wide + 3 bphard (4 threads each) we
# use ~18 threads on a 20-core machine — comfortable headroom.
export MKL_NUM_THREADS=2
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

START_EPOCH=$(date +%s)
START_HUMAN=$(date '+%Y-%m-%d %H:%M:%S %Z')
echo "Launching at ${START_HUMAN}"
echo

for N in 32 64 128; do
    LOG="results/ldpc/ber_compare/ber_mega_random_wide_n${N}.log"
    nohup "${PYTHON}" "${SCRIPT}" --n "${N}" --pool random \
        > "${LOG}" 2>&1 &
    PID=$!
    echo "  n=${N} random-wide  →  pid=${PID}  log=${LOG}"
done

echo
echo "Approximate completion (allowing some contention with bphard):"
ETA32=$((START_EPOCH + 30 * 3600))
ETA64=$((START_EPOCH + 40 * 3600))
ETA128=$((START_EPOCH + 65 * 3600))
echo "  n=32   ~30 h  →  $(date -d "@${ETA32}" '+%Y-%m-%d %H:%M %Z')"
echo "  n=64   ~40 h  →  $(date -d "@${ETA64}" '+%Y-%m-%d %H:%M %Z')"
echo "  n=128  ~65 h  →  $(date -d "@${ETA128}" '+%Y-%m-%d %H:%M %Z')"
echo
echo "Monitor:"
echo "  tail -f ${REPO}/results/ldpc/ber_compare/ber_mega_random_wide_n32.log"
echo
echo "Status snapshot for all 3 random-wide runs:"
echo "  for N in 32 64 128; do echo \"=== n=\$N ===\"; grep -oE '[0-9]+/[0-9]+' ${REPO}/results/ldpc/ber_compare/ber_mega_random_wide_n\${N}.log | tail -1; done"
echo
echo "Outputs (when each finishes):"
echo "  ${REPO}/results/ldpc/ber_compare/ber_compare_mega_random_wide_n{32,64,128}.npz"
echo "  ${REPO}/results/ldpc/ber_compare/ber_compare_mega_random_wide_n{32,64,128}.png"
echo "  ${REPO}/results/ldpc/ber_compare/tts_compare_mega_random_wide_n{32,64,128}.png"
