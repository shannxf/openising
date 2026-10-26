"""
λ_bridge sweep at the SNR sweet spot, with bridge_pairs_per_check=1 and
NUM_ITERS=200_000.

Goal
----
Map out how bridge variables affect per-trial bSB performance as a function
of bridge penalty strength λ_bridge. The wiring tests show λ ∈ [0.01, 3.0]
all preserve the codeword as the global ground state; the question is which
λ (if any) actually helps bSB find it.

Setup
-----
- n=64 LDPC, dv=4, dc=8, single SNR = 2.5 dB
- bridge_pairs_per_check = 1 (down from 4) → only the most ambiguous pair per
  check gets a relay. Smaller landscape = less pollution from extra minima.
- NUM_ITERS = 200,000 (up from 50K) → bSB has more time to traverse the larger
  bridge landscape.
- Per-trial BER recorded (not best-of-N).
- Same instance/trial seed pairs across all λ values AND for the plain baseline,
  so every λ-vs-plain comparison is on identical noise realisations.

Outputs
-------
- lambda_sweep_n64.npz: ber_lambda (n_λ × N_INST × N_TRIALS), ber_plain (N_INST × N_TRIALS)
- bridge_lambda_sweep_n64.png: 2-panel figure (mean BER + P(BER=0) vs λ)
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
SNR_DB      = 2.5

LAMBDA_LIST = [0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 4.0]
BRIDGE_PAIRS_PER_CHECK = 1                 # ↓ from 4

N_INSTANCES = 25
N_TRIALS    = 25

NUM_ITERS   = 200_000                      # ↑ from 50K
DT_SB       = 0.01
A0          = 1.0
C0          = 0.0

INIT_SEED   = 42
OUT_DIR     = "results/ldpc/bridge"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_NPZ     = f"{OUT_DIR}/lambda_sweep_n64.npz"
OUT_PNG     = f"{OUT_DIR}/bridge_lambda_sweep_n64.png"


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
    solver = ballisticSB()
    n      = len(codeword)
    bers   = np.empty(n_trials)
    for trial in range(n_trials):
        np.random.seed(base_seed + trial)
        init = np.random.uniform(-1, 1, model.num_variables)
        s, _, *_ = solver.solve(model, init, num_iterations=num_iterations,
                                c0=C0, dtSB=DT_SB, a0=A0)
        decoded = ((1 - np.where(s[:n] >= 0, 1, -1)) // 2).astype(int)
        bers[trial] = float(np.mean(decoded != codeword))
    return bers


# ─────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────
ber_lambda = np.zeros((len(LAMBDA_LIST), N_INSTANCES, N_TRIALS))
ber_plain  = np.zeros((N_INSTANCES, N_TRIALS))

# total work units:  N_INSTANCES baseline + len(LAMBDA_LIST)*N_INSTANCES bridge
total_units = N_INSTANCES * (1 + len(LAMBDA_LIST))
pbar = tqdm(total=total_units, desc="(λ, instance)", unit="run")
t_start = time.time()

# Plain baseline first (one pass, doesn't depend on λ).
for i in range(N_INSTANCES):
    H, r, cw = make_instance(SNR_DB, seed=i + 1)
    model = LDPCGenerator_Qu4Fec(H, r, Hamming_encoding=True, bridge_vars=False, name="plain")
    ber_plain[i] = per_trial_bers(model, N_TRIALS, NUM_ITERS, INIT_SEED, cw)
    pbar.set_postfix({"phase": "plain", "P(0) plain": f"{(ber_plain[:i+1] == 0).mean():.3f}"})
    pbar.update(1)

# Then sweep λ.
for li, lam in enumerate(LAMBDA_LIST):
    for i in range(N_INSTANCES):
        H, r, cw = make_instance(SNR_DB, seed=i + 1)   # same instance seeds → paired with plain
        model = LDPCGenerator_Qu4Fec(
            H, r, Hamming_encoding=True, bridge_vars=True,
            lambda_bridge=lam, bridge_pairs_per_check=BRIDGE_PAIRS_PER_CHECK,
            name=f"bridge λ={lam}",
        )
        ber_lambda[li, i] = per_trial_bers(model, N_TRIALS, NUM_ITERS, INIT_SEED, cw)
        pbar.set_postfix({
            "λ":     f"{lam}",
            "mean":  f"{ber_lambda[li, :i+1].mean():.3f}",
            "P(0)":  f"{(ber_lambda[li, :i+1] == 0).mean():.3f}",
        })
        pbar.update(1)

    # Checkpoint every λ row.
    np.savez(OUT_NPZ,
             ber_lambda=ber_lambda, ber_plain=ber_plain,
             lambda_list=np.array(LAMBDA_LIST),
             snr_db=SNR_DB, n_instances=N_INSTANCES, n_trials=N_TRIALS,
             num_iters=NUM_ITERS, bridge_pairs_per_check=BRIDGE_PAIRS_PER_CHECK,
             completed_lambda=li + 1)

pbar.close()
print(f"\nTotal wall time: {(time.time() - t_start)/3600:.2f} h")


# ─────────────────────────────────────────────
#  Aggregate
# ─────────────────────────────────────────────
def stats(arr):
    """Return (mean BER, P(BER=0), binomial-style stderr on P) over flattened trials."""
    flat = arr.reshape(-1)
    n    = flat.size
    mean = flat.mean()
    p0   = (flat == 0).mean()
    se0  = np.sqrt(p0 * (1 - p0) / n)
    return mean, p0, se0

mean_p, p0_p, se0_p = stats(ber_plain)
print("\n── Lambda sweep results ──────────────────────────────────────")
print(f"{'condition':>16}  {'mean BER':>10}  {'P(BER=0)':>16}")
print(f"{'plain':>16}  {mean_p:>10.4f}  {p0_p:.3f} ± {se0_p:.3f}")
for li, lam in enumerate(LAMBDA_LIST):
    m, p, s = stats(ber_lambda[li])
    print(f"{f'bridge λ={lam}':>16}  {m:>10.4f}  {p:.3f} ± {s:.3f}")


# ─────────────────────────────────────────────
#  Plot
# ─────────────────────────────────────────────
mean_lambda = np.array([ber_lambda[li].mean()                   for li in range(len(LAMBDA_LIST))])
p0_lambda   = np.array([(ber_lambda[li] == 0).mean()             for li in range(len(LAMBDA_LIST))])
se0_lambda  = np.sqrt(p0_lambda * (1 - p0_lambda) / ber_lambda[0].size)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# (a) Mean per-trial BER vs λ
axes[0].plot(LAMBDA_LIST, mean_lambda, "b-o", linewidth=2, markersize=7,
             label="bridge (per-trial mean)")
axes[0].axhline(mean_p, color="red", linestyle="--", linewidth=1.5,
                label=f"plain mean = {mean_p:.3f}")
axes[0].set_xscale("log")
axes[0].set_xlabel("λ_bridge", fontsize=12)
axes[0].set_ylabel("Mean per-trial BER", fontsize=12)
axes[0].set_title(f"Mean per-trial BER vs λ (lower = better)", fontsize=12)
axes[0].legend(fontsize=10, loc="best")
axes[0].grid(alpha=0.3, which="both")

# (b) P(BER=0) vs λ
axes[1].errorbar(LAMBDA_LIST, p0_lambda, yerr=se0_lambda, fmt="b-o",
                 linewidth=2, markersize=7, capsize=3, label="bridge")
axes[1].axhline(p0_p, color="red", linestyle="--", linewidth=1.5,
                label=f"plain P(0) = {p0_p:.3f}")
axes[1].fill_between(LAMBDA_LIST, p0_p - se0_p, p0_p + se0_p, color="red", alpha=0.15)
axes[1].set_xscale("log")
axes[1].set_xlabel("λ_bridge", fontsize=12)
axes[1].set_ylabel("P(per-trial BER = 0)", fontsize=12)
axes[1].set_title("Per-trial success probability vs λ (higher = better)", fontsize=12)
axes[1].legend(fontsize=10, loc="best")
axes[1].grid(alpha=0.3, which="both")

fig.suptitle(
    f"λ_bridge sweep — Qu4Fec bSB n={N_CODE}, dv={DV}, dc={DC}, SNR={SNR_DB} dB\n"
    f"bridge_pairs_per_check={BRIDGE_PAIRS_PER_CHECK}, "
    f"{N_INSTANCES} instances × {N_TRIALS} trials, {NUM_ITERS} bSB steps",
    fontsize=11,
)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
print(f"\nFigure saved → {OUT_PNG}")
print(f"Raw data saved → {OUT_NPZ}")
