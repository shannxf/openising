#!/usr/bin/env bash
# Launch the BP-hard mega comparison runs for n = 32, 64, 128 in parallel.
# Each run writes its own log and resumes from its .npz checkpoint on restart.
#
# Usage:
#   bash scripts/ldpc/shell/launch_mega_bphard.sh
#   # or, after chmod +x:
#   ./scripts/ldpc/shell/launch_mega_bphard.sh

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-/home/r1017052/miniforge3/envs/ising/bin/python}"
SCRIPT="${REPO}/scripts/ldpc/exp/run_ber_comparison.py"

cd "${REPO}"
mkdir -p results/ldpc/ber_compare

START_EPOCH=$(date +%s)
START_HUMAN=$(date '+%Y-%m-%d %H:%M:%S %Z')
echo "Launching at ${START_HUMAN}"
echo

for N in 32 64 128; do
    LOG="results/ldpc/ber_compare/ber_mega_bphard_n${N}.log"
    nohup "${PYTHON}" "${SCRIPT}" --n "${N}" --pool bphard \
        > "${LOG}" 2>&1 &
    PID=$!
    echo "  n=${N} bphard  →  pid=${PID}  log=${LOG}"
done

echo
echo "Approximate completion times (assuming nothing else competes for cores):"
ETA32=$((START_EPOCH + 25 * 3600))
ETA64=$((START_EPOCH + 45 * 3600))
ETA128=$((START_EPOCH + 93 * 3600))
echo "  n=32   ~25 h  →  $(date -d "@${ETA32}" '+%Y-%m-%d %H:%M %Z')"
echo "  n=64   ~45 h  →  $(date -d "@${ETA64}" '+%Y-%m-%d %H:%M %Z')"
echo "  n=128  ~93 h  →  $(date -d "@${ETA128}" '+%Y-%m-%d %H:%M %Z')"
echo
echo "Monitor live progress with:"
echo "  tail -f ${REPO}/results/ldpc/ber_compare/ber_mega_bphard_n32.log"
echo
echo "Quick status snapshot of all three:"
echo "  for N in 32 64 128; do echo \"=== n=\$N ===\"; grep -oE '[0-9]+/[0-9]+' ${REPO}/results/ldpc/ber_compare/ber_mega_bphard_n\${N}.log | tail -1; done"
echo
echo "Outputs (when each finishes):"
echo "  ${REPO}/results/ldpc/ber_compare/ber_compare_mega_bphard_n{32,64,128}.npz"
echo "  ${REPO}/results/ldpc/ber_compare/ber_compare_mega_bphard_n{32,64,128}.png"
echo "  ${REPO}/results/ldpc/ber_compare/tts_compare_mega_bphard_n{32,64,128}.png"
