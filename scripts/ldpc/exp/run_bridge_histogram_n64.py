"""
Histogram experiment (option 2): per-trial BER distribution at the
bridge-variable sweet spot, with and without bridge variables.

Setup
-----
- n=64 LDPC code (dv=4, dc=8), Qu4Fec encoding, bSB decoder
- Single SNR (sweet-spot), many instances, many INDEPENDENT trials per instance
- For every trial we record the *per-trial* BER — NOT best-of-N — because
  bridge variables affect each individual bSB trajectory. Best-of-N would
  let the no-bridge case "win the lottery" on one good random init and hide
  the effect.
- bSB uses random initial_state as its starting x position (see SB.py fix);
  trials with different seeds therefore start in different basins.

Outputs
-------
- per_trial_ber_n64.npz : raw arrays (ber_bridge, ber_plain), shape (N_INSTANCES, N_TRIALS)
- bridge_histogram_n64.png : two-panel figure (hist + CDF) of per-trial BER
"""

import os, sys, time
os.environ["TOP"] = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))  # repo root
sys.path.insert(0, os.environ["TOP"])
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from pyldpc import make_ldpc, encode

from ising.generators.LDPC import LDPCGenerator_Qu4Fec
from ising.solvers.SB import ballisticSB


# ─────────────────────────────────────────────
#  Hyperparameters
# ─────────────────────────────────────────────
N_CODE      = 64
DV          = 4
DC          = 8
SNR_DB      = 2.5         # sweet-spot SNR

N_INSTANCES = 50          # independent LDPC instances
N_TRIALS    = 50          # bSB trials per instance (different random init)

NUM_ITERS   = 50_000
DT_SB       = 0.01
A0          = 1.0
C0          = 0.0         # auto

LAMBDA_BRIDGE          = 0.3
BRIDGE_PAIRS_PER_CHECK = 4

INIT_SEED   = 42          # base seed for bSB initial states
OUT_DIR     = "results/ldpc/bridge"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_NPZ     = f"{OUT_DIR}/per_trial_ber_n64.npz"
OUT_PNG     = f"{OUT_DIR}/bridge_histogram_n64.png"


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def make_instance(snr_db: float, seed: int):
    np.random.seed(seed)
    H, G = make_ldpc(n_code=N_CODE, d_v=DV, d_c=DC, systematic=True, sparse=False)
    M    = G.shape[1]
    m    = np.random.default_rng(seed).integers(0, 2, size=M, dtype=int)
    r    = encode(G, m, snr_db)
    codeword = (G.astype(int) @ m.astype(int)) % 2
    return H.astype(int), r, codeword


def per_trial_bers(model, n_trials: int, num_iterations: int,
                   base_seed: int, codeword: np.ndarray) -> np.ndarray:
    """Run n_trials independent bSB trials, return per-trial BER vector."""
    solver = ballisticSB()
    n      = len(codeword)
    bers   = np.empty(n_trials)

    for trial in range(n_trials):
        np.random.seed(base_seed + trial)
        initial_state = np.random.uniform(-1, 1, model.num_variables)
        sample, _, *_ = solver.solve(
            model, initial_state, num_iterations=num_iterations,
            c0=C0, dtSB=DT_SB, a0=A0,
        )
        decoded = ((1 - np.where(sample[:n] >= 0, 1, -1)) // 2).astype(int)
        bers[trial] = float(np.mean(decoded != codeword))
    return bers


# ─────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────
ber_bridge = np.zeros((N_INSTANCES, N_TRIALS))
ber_plain  = np.zeros((N_INSTANCES, N_TRIALS))

t_start = time.time()
pbar = tqdm(total=N_INSTANCES, desc="Instances", unit="inst")

for i in range(N_INSTANCES):
    instance_seed = i + 1
    H, r, codeword = make_instance(SNR_DB, seed=instance_seed)

    model_bridge = LDPCGenerator_Qu4Fec(
        H, r, Hamming_encoding=True, bridge_vars=True,
        lambda_bridge=LAMBDA_BRIDGE,
        bridge_pairs_per_check=BRIDGE_PAIRS_PER_CHECK,
        name="Qu4Fec+bridge",
    )
    ber_bridge[i] = per_trial_bers(
        model_bridge, N_TRIALS, NUM_ITERS, INIT_SEED, codeword,
    )

    model_plain = LDPCGenerator_Qu4Fec(
        H, r, Hamming_encoding=True, bridge_vars=False, name="Qu4Fec",
    )
    ber_plain[i] = per_trial_bers(
        model_plain, N_TRIALS, NUM_ITERS, INIT_SEED, codeword,
    )

    pbar.set_postfix({
        "P(BER=0) bridge": f"{(ber_bridge[:i+1] == 0).mean():.3f}",
        "P(BER=0) plain":  f"{(ber_plain[:i+1]  == 0).mean():.3f}",
    })
    pbar.update(1)

    # Checkpoint every instance — long runs shouldn't lose data on crash.
    np.savez(OUT_NPZ,
             ber_bridge=ber_bridge, ber_plain=ber_plain,
             snr_db=SNR_DB, n_instances=N_INSTANCES, n_trials=N_TRIALS,
             completed_instances=i + 1)

pbar.close()
t_total = time.time() - t_start
print(f"\nTotal wall time: {t_total/3600:.2f} h")


# ─────────────────────────────────────────────
#  Summary
# ─────────────────────────────────────────────
flat_b = ber_bridge.ravel()
flat_p = ber_plain.ravel()

print("\n── Per-trial BER summary ─────────────────────────────────────")
print(f"{'':>20} {'bridge':>10} {'plain':>10}")
print(f"{'mean':>20} {flat_b.mean():>10.4f} {flat_p.mean():>10.4f}")
print(f"{'median':>20} {np.median(flat_b):>10.4f} {np.median(flat_p):>10.4f}")
print(f"{'P(BER=0)':>20} {(flat_b==0).mean():>10.4f} {(flat_p==0).mean():>10.4f}")
print(f"{'P(BER<=1/n_code)':>20} {(flat_b<=1/N_CODE).mean():>10.4f} {(flat_p<=1/N_CODE).mean():>10.4f}")


# ─────────────────────────────────────────────
#  Plot
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# (a) histogram
bins = np.linspace(0, max(flat_b.max(), flat_p.max()) + 1e-6, 25)
axes[0].hist(flat_p, bins=bins, alpha=0.55, color="red",
             label=f"plain  (mean={flat_p.mean():.3f})", edgecolor="darkred")
axes[0].hist(flat_b, bins=bins, alpha=0.55, color="blue",
             label=f"bridge (mean={flat_b.mean():.3f})", edgecolor="darkblue")
axes[0].axvline(flat_p.mean(), color="red",  linestyle="--", linewidth=1.5)
axes[0].axvline(flat_b.mean(), color="blue", linestyle="--", linewidth=1.5)
axes[0].set_xlabel("Per-trial BER", fontsize=12)
axes[0].set_ylabel("Number of trials", fontsize=12)
axes[0].set_title(f"Per-trial BER histogram, SNR={SNR_DB} dB", fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(alpha=0.3)

# (b) empirical CDF
sorted_b = np.sort(flat_b)
sorted_p = np.sort(flat_p)
cdf      = np.arange(1, len(flat_b) + 1) / len(flat_b)
axes[1].plot(sorted_p, cdf, "r-", linewidth=2, label="plain")
axes[1].plot(sorted_b, cdf, "b-", linewidth=2, label="bridge")
axes[1].set_xlabel("Per-trial BER", fontsize=12)
axes[1].set_ylabel("Empirical CDF", fontsize=12)
axes[1].set_title("CDF — left/up = better", fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(alpha=0.3)

fig.suptitle(
    f"Qu4Fec n={N_CODE}, dv={DV}, dc={DC}, "
    f"{N_INSTANCES} instances × {N_TRIALS} trials, bSB {NUM_ITERS} steps",
    fontsize=11,
)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
print(f"\nFigure saved → {OUT_PNG}")
print(f"Raw data saved → {OUT_NPZ}")
