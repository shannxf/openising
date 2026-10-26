"""
Success-probability experiment (option 3): per-trial probability of finding
the global minimum (BER=0) as a function of SNR, with and without bridge
variables.

Setup
-----
- n=64 LDPC code (dv=4, dc=8), Qu4Fec encoding, bSB decoder
- SNR sweep with fine spacing in the regime where bridge vars should matter
- For every (SNR, instance, trial) we record whether the bSB trial reached
  BER=0. Per-trial success probability is the metric — best-of-N would
  obscure the per-trajectory effect of bridge relay paths.
- Same instance/trial seed pairs used for bridge=True and bridge=False
  (paired comparison — every comparison is on identical noise realisation).

Outputs
-------
- success_prob_n64.npz : success_bridge, success_plain ∈ {0,1}^(SNR × INST × TRIAL)
- bridge_success_prob_n64.png : success-prob vs SNR (binomial err bars)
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

SNR_LIST    = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
N_INSTANCES = 25
N_TRIALS    = 25

NUM_ITERS   = 50_000
DT_SB       = 0.01
A0          = 1.0
C0          = 0.0

LAMBDA_BRIDGE          = 0.3
BRIDGE_PAIRS_PER_CHECK = 4

INIT_SEED   = 42
OUT_DIR     = "results/ldpc/bridge"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_NPZ     = f"{OUT_DIR}/success_prob_n64.npz"
OUT_PNG     = f"{OUT_DIR}/bridge_success_prob_n64.png"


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


def per_trial_success(model, n_trials: int, num_iterations: int,
                      base_seed: int, codeword: np.ndarray) -> np.ndarray:
    solver = ballisticSB()
    n      = len(codeword)
    succ   = np.zeros(n_trials, dtype=np.int8)
    for trial in range(n_trials):
        np.random.seed(base_seed + trial)
        initial_state = np.random.uniform(-1, 1, model.num_variables)
        sample, _, *_ = solver.solve(
            model, initial_state, num_iterations=num_iterations,
            c0=C0, dtSB=DT_SB, a0=A0,
        )
        decoded = ((1 - np.where(sample[:n] >= 0, 1, -1)) // 2).astype(int)
        succ[trial] = int(np.all(decoded == codeword))
    return succ


# ─────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────
shape = (len(SNR_LIST), N_INSTANCES, N_TRIALS)
success_bridge = np.zeros(shape, dtype=np.int8)
success_plain  = np.zeros(shape, dtype=np.int8)

t_start = time.time()
total = len(SNR_LIST) * N_INSTANCES
pbar  = tqdm(total=total, desc="(SNR, instance)", unit="pair")

for si, snr_db in enumerate(SNR_LIST):
    for i in range(N_INSTANCES):
        instance_seed = i + 1                # paired across SNRs
        H, r, codeword = make_instance(snr_db, seed=instance_seed)

        model_bridge = LDPCGenerator_Qu4Fec(
            H, r, Hamming_encoding=True, bridge_vars=True,
            lambda_bridge=LAMBDA_BRIDGE,
            bridge_pairs_per_check=BRIDGE_PAIRS_PER_CHECK,
            name="Qu4Fec+bridge",
        )
        success_bridge[si, i] = per_trial_success(
            model_bridge, N_TRIALS, NUM_ITERS, INIT_SEED, codeword,
        )

        model_plain = LDPCGenerator_Qu4Fec(
            H, r, Hamming_encoding=True, bridge_vars=False, name="Qu4Fec",
        )
        success_plain[si, i] = per_trial_success(
            model_plain, N_TRIALS, NUM_ITERS, INIT_SEED, codeword,
        )

        pbar.set_postfix({
            "SNR": snr_db,
            "p(b)": f"{success_bridge[si, :i+1].mean():.2f}",
            "p(p)": f"{success_plain[si,  :i+1].mean():.2f}",
        })
        pbar.update(1)

    # Checkpoint per SNR row.
    np.savez(OUT_NPZ,
             success_bridge=success_bridge, success_plain=success_plain,
             snr_list=np.array(SNR_LIST),
             n_instances=N_INSTANCES, n_trials=N_TRIALS,
             completed_snr=si + 1)

pbar.close()
t_total = time.time() - t_start
print(f"\nTotal wall time: {t_total/3600:.2f} h")


# ─────────────────────────────────────────────
#  Aggregate
# ─────────────────────────────────────────────
def agg(arr):
    """Per-SNR success probability and binomial standard error."""
    n   = arr.shape[1] * arr.shape[2]   # trials per SNR
    p   = arr.mean(axis=(1, 2))
    se  = np.sqrt(p * (1.0 - p) / n)
    return p, se

p_b, se_b = agg(success_bridge)
p_p, se_p = agg(success_plain)

print("\n── P(trial finds global min) per SNR ─────────────────────────")
print(f"{'SNR':>6}  {'bridge':>14}  {'plain':>14}")
for si, snr_db in enumerate(SNR_LIST):
    print(f"{snr_db:>6.2f}  {p_b[si]:.3f} ± {se_b[si]:.3f}    {p_p[si]:.3f} ± {se_p[si]:.3f}")


# ─────────────────────────────────────────────
#  Plot
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.errorbar(SNR_LIST, p_b, yerr=se_b, fmt="b-o", linewidth=2, markersize=7,
            capsize=3, label="With bridge variables")
ax.errorbar(SNR_LIST, p_p, yerr=se_p, fmt="r-s", linewidth=2, markersize=7,
            capsize=3, label="Without bridge variables")
ax.set_xlabel("SNR (dB)", fontsize=13)
ax.set_ylabel("P(per-trial BER = 0)", fontsize=13)
ax.set_title(
    f"Per-trial success probability — Qu4Fec bSB\n"
    f"n={N_CODE}, dv={DV}, dc={DC}, "
    f"{N_INSTANCES} instances × {N_TRIALS} trials per point",
    fontsize=11,
)
ax.set_ylim(-0.02, 1.05)
ax.legend(fontsize=11, loc="lower right")
ax.grid(alpha=0.4)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
print(f"\nFigure saved → {OUT_PNG}")
print(f"Raw data saved → {OUT_NPZ}")
