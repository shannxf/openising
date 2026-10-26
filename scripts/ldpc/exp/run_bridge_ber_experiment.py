"""
BER vs SNR experiment: Qu4Fec bSB decoder with and without bridge variables.

For each SNR point, generates n_experiments LDPC instances with fixed seeds so
the exact same instances and noise realisations are used for both conditions.
Plots the resulting BER curves on a shared figure.
"""

import os, sys
os.environ["TOP"] = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))  # repo root
sys.path.insert(0, os.environ["TOP"])
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from ising.generators.LDPC import LDPCGenerator_Qu4Fec
from ising.solvers.SB import ballisticSB

try:
    from pyldpc import make_ldpc, encode
except ImportError:
    raise ImportError("pyldpc is required: pip install pyldpc")


# ─────────────────────────────────────────────
#  Experiment hyperparameters
# ─────────────────────────────────────────────
N_CODE      = 32          # code length
DV          = 4           # variable-node degree
DC          = 8           # check-node degree

SNR_LIST    = [0, 1, 2, 3, 4]   # SNR in dB
N_EXP       = 5           # independent instances per SNR point

NB_RUNS     = 10          # bSB restarts per instance (best-of is reported)
NUM_ITERS   = 50_000      # bSB steps per restart
DT_SB       = 0.01
A0          = 1.0
C0          = 0.0         # 0.0 → auto-computed via return_c0(model)

LAMBDA_BRIDGE         = 0.3
BRIDGE_PAIRS_PER_CHECK = 4

INIT_SEED   = 42          # base seed for bSB initial states


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def make_instance(snr_db: float, seed: int):
    """
    Generate a fully reproducible LDPC instance.
    - seed controls both the H/G matrix (via np.random.seed) and the message
      (via numpy default_rng).
    - The same (snr_db, seed) pair always produces the same H, G, codeword,
      and noise realisation, regardless of global random state.
    """
    np.random.seed(seed)
    H, G = make_ldpc(n_code=N_CODE, d_v=DV, d_c=DC, systematic=True, sparse=False)
    M    = G.shape[1]
    m    = np.random.default_rng(seed).integers(0, 2, size=M, dtype=int)
    r    = encode(G, m, snr_db)
    codeword = (G.astype(int) @ m.astype(int)) % 2
    return H.astype(int), r, codeword


def run_bsb_best(model, nb_runs: int, num_iterations: int, base_seed: int):
    """
    Run bSB nb_runs times with different random initialisations.
    Returns the spin state and energy of the best (lowest-energy) trial.

    Note: bSB uses `initial_state` as its starting x position (see SB.py fix),
    so each trial starts from a different basin and finds a different minimum.
    """
    solver      = ballisticSB()
    best_energy = np.inf
    best_state  = None

    for trial in range(nb_runs):
        np.random.seed(base_seed + trial)
        initial_state = np.random.uniform(-1, 1, model.num_variables)
        sample, energy, *_ = solver.solve(
            model, initial_state,
            num_iterations=num_iterations,
            c0=C0, dtSB=DT_SB, a0=A0,
        )
        if energy < best_energy:
            best_energy = energy
            best_state  = sample

    return best_state, best_energy


def compute_ber(spin_state: np.ndarray, codeword: np.ndarray) -> float:
    """
    Decode code bits from spin state and compute BER.
    Only the first len(codeword) spins are code bits; the rest are ancillary/bridge.
    """
    n = len(codeword)
    decoded_bits = ((1 - np.where(spin_state[:n] >= 0, 1, -1)) // 2).astype(int)
    return float(np.mean(decoded_bits != codeword))


# ─────────────────────────────────────────────
#  Main experiment loop
# ─────────────────────────────────────────────
ber_bridge    = np.zeros((len(SNR_LIST), N_EXP))
ber_no_bridge = np.zeros((len(SNR_LIST), N_EXP))

total_runs = len(SNR_LIST) * N_EXP
pbar = tqdm(total=total_runs, desc="Experiments", unit="instance")

for si, snr_db in enumerate(SNR_LIST):
    for exp in range(N_EXP):
        instance_seed = exp + 1          # seeds 1 … N_EXP

        H, r, codeword = make_instance(snr_db, seed=instance_seed)

        # ── With bridge variables ──────────────────────────────────────
        model_bridge = LDPCGenerator_Qu4Fec(
            H, r,
            Hamming_encoding=True,
            bridge_vars=True,
            lambda_bridge=LAMBDA_BRIDGE,
            bridge_pairs_per_check=BRIDGE_PAIRS_PER_CHECK,
            name="Qu4Fec+bridge",
        )
        state_b, energy_b = run_bsb_best(
            model_bridge, NB_RUNS, NUM_ITERS, base_seed=INIT_SEED,
        )
        ber_bridge[si, exp] = compute_ber(state_b, codeword)

        # ── Without bridge variables (same instance, same r) ──────────
        model_plain = LDPCGenerator_Qu4Fec(
            H, r,
            Hamming_encoding=True,
            bridge_vars=False,
            name="Qu4Fec",
        )
        state_nb, energy_nb = run_bsb_best(
            model_plain, NB_RUNS, NUM_ITERS, base_seed=INIT_SEED,
        )
        ber_no_bridge[si, exp] = compute_ber(state_nb, codeword)

        pbar.set_postfix({
            "SNR": snr_db,
            "exp": exp + 1,
            f"BER(bridge)": f"{ber_bridge[si,exp]:.4f}",
            f"BER(plain)":  f"{ber_no_bridge[si,exp]:.4f}",
        })
        pbar.update(1)

pbar.close()

# ─────────────────────────────────────────────
#  Aggregate and print
# ─────────────────────────────────────────────
ber_bridge_mean    = ber_bridge.mean(axis=1)
ber_no_bridge_mean = ber_no_bridge.mean(axis=1)

print("\n── Results ─────────────────────────────────────")
print(f"{'SNR':>6}  {'BER (bridge)':>14}  {'BER (no bridge)':>16}")
for si, snr_db in enumerate(SNR_LIST):
    print(f"{snr_db:>6.1f}  {ber_bridge_mean[si]:>14.5f}  {ber_no_bridge_mean[si]:>16.5f}")

# ─────────────────────────────────────────────
#  Plot
# ─────────────────────────────────────────────
# BER=0 would be −∞ on log scale; clip to a floor just below the resolution
# of the experiment (1 bit error out of n_code × n_exp total bits decoded).
floor = 1.0 / (N_CODE * N_EXP * 2)

fig, ax = plt.subplots(figsize=(8, 5))

ax.semilogy(
    SNR_LIST, np.maximum(ber_bridge_mean, floor),
    "b-o", linewidth=2, markersize=7, label="With bridge variables",
)
ax.semilogy(
    SNR_LIST, np.maximum(ber_no_bridge_mean, floor),
    "r-s", linewidth=2, markersize=7, label="Without bridge variables",
)

# Mark exact zeros with a downward triangle at the floor level
for si, snr_db in enumerate(SNR_LIST):
    if ber_bridge_mean[si] == 0.0:
        ax.plot(snr_db, floor * 2, "bv", markersize=10, alpha=0.6)
    if ber_no_bridge_mean[si] == 0.0:
        ax.plot(snr_db, floor * 2, "rv", markersize=10, alpha=0.6)

ax.set_xlabel("SNR (dB)", fontsize=13)
ax.set_ylabel("BER", fontsize=13)
ax.set_title(
    f"Qu4Fec LDPC BER — bSB decoder\n"
    f"n={N_CODE}, dv={DV}, dc={DC}, "
    f"{N_EXP} instances × {NB_RUNS} restarts per point",
    fontsize=11,
)
ax.legend(fontsize=11)
ax.grid(True, which="both", alpha=0.4)
ax.set_xlim(SNR_LIST[0] - 0.2, SNR_LIST[-1] + 0.2)

plt.tight_layout()
out_path = "results/ldpc/bridge/ber_bridge_comparison_bsb.png"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=150)
print(f"\nFigure saved → {out_path}")
plt.show()
