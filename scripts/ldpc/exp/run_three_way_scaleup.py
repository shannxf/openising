"""
Three-way scale-up: nothing / bridge / parity-cluster moves.

Compares three setups on the same LDPC instances and trial seeds (paired):
  (1) "nothing": plain Qu4Fec, single-spin SA
  (2) "bridge":  Qu4Fec + bridge variables (λ_bridge=0.1, pairs/check=1), single-spin SA
  (3) "cluster": plain Qu4Fec, SA with parity-cluster moves (prob=0.3)

All three use SAClusterSolver with incremental local-field updates (the
"nothing" and "bridge" conditions just pass cluster_move_prob=0). This makes
the comparison apples-to-apples: every condition pays the same per-step
cost, and any difference is attributable to its formulation/move-set,
not to solver overhead.

Outputs
-------
- three_way_n{N}.npz: ber_nothing / ber_bridge / ber_cluster of shape
    (len(SNR_LIST), N_INSTANCES, N_TRIALS), plus a `done` boolean array
    used for resume-on-restart.
- three_way_n{N}.png: 2-panel figure (mean BER and P(BER=0) vs SNR).

Resume
------
On startup, if the .npz exists with matching SNR list and shape, completed
(SNR, instance) pairs are skipped. Checkpoint is written after every
(SNR, instance) pair.

Usage
-----
    python scripts/ldpc/exp/run_three_way_scaleup.py --n 32
    python scripts/ldpc/exp/run_three_way_scaleup.py --n 64
"""

import os, sys, time, argparse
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
from ising.solvers.SACluster import SAClusterSolver


# ─────────────────────────────────────────────
#  Hyperparameters (CLI-selected size + fixed-by-size sample sizes)
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, required=True, choices=[32, 64],
                    help="LDPC code length")
args = parser.parse_args()

N_CODE = args.n
DV, DC = 4, 8

if N_CODE == 32:
    SNR_LIST    = [1.0, 1.5, 2.0, 2.5, 3.0]
    N_INSTANCES = 50
    N_TRIALS    = 25
else:  # N_CODE == 64
    SNR_LIST    = [1.5, 2.0, 2.5, 3.0, 3.5]
    N_INSTANCES = 30
    N_TRIALS    = 25

NUM_ITERS    = 200_000
T_INIT       = 5.0
T_FINAL      = 0.05
COOLING_RATE = (T_FINAL / T_INIT) ** (1.0 / NUM_ITERS)

# Bridge variables
LAMBDA_BRIDGE          = 0.1     # best small-λ from sweep
BRIDGE_PAIRS_PER_CHECK = 1
# Parity-cluster moves
CLUSTER_MOVE_PROB      = 0.3
INIT_SEED              = 42

CONDITIONS = ["nothing", "bridge", "cluster"]
OUT_DIR = "results/ldpc/three_way"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_NPZ = f"{OUT_DIR}/three_way_n{N_CODE}.npz"
OUT_PNG = f"{OUT_DIR}/three_way_n{N_CODE}.png"


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def parity_check_pairs(H: np.ndarray) -> np.ndarray:
    out = []
    for row in H:
        bits = np.where(row != 0)[0]
        for i in range(len(bits)):
            for k in range(i + 1, len(bits)):
                out.append((int(bits[i]), int(bits[k])))
    return np.array(out, dtype=np.int64)


def make_instance(snr_db: float, seed: int):
    np.random.seed(seed)
    H, G = make_ldpc(n_code=N_CODE, d_v=DV, d_c=DC, systematic=True, sparse=False)
    M = G.shape[1]
    m = np.random.default_rng(seed).integers(0, 2, size=M, dtype=int)
    r = encode(G, m, snr_db)
    cw = (G.astype(int) @ m.astype(int)) % 2
    return H.astype(int), r, cw


def compute_ber(state: np.ndarray, codeword: np.ndarray) -> float:
    n = len(codeword)
    decoded = ((1 - np.where(state[:n] >= 0, 1, -1)) // 2).astype(int)
    return float(np.mean(decoded != codeword))


def run_condition(condition: str, model, codeword, pairs, n_trials: int, base_seed: int):
    bers = np.zeros(n_trials)
    solver = SAClusterSolver()
    for t in range(n_trials):
        np.random.seed(base_seed + t)
        init = np.random.uniform(-1, 1, model.num_variables)
        if condition == "cluster":
            s, _, _, _ = solver.solve(
                model, init, num_iterations=NUM_ITERS,
                initial_temp=T_INIT, cooling_rate=COOLING_RATE,
                cluster_pairs=pairs, cluster_move_prob=CLUSTER_MOVE_PROB,
                seed=base_seed + t,
            )
        else:
            s, _, _, _ = solver.solve(
                model, init, num_iterations=NUM_ITERS,
                initial_temp=T_INIT, cooling_rate=COOLING_RATE,
                cluster_pairs=None, cluster_move_prob=0.0,
                seed=base_seed + t,
            )
        bers[t] = compute_ber(s, codeword)
    return bers


# ─────────────────────────────────────────────
#  Resume / initialise
# ─────────────────────────────────────────────
shape = (len(SNR_LIST), N_INSTANCES, N_TRIALS)
ber  = {c: np.full(shape, np.nan) for c in CONDITIONS}
done = np.zeros((len(SNR_LIST), N_INSTANCES), dtype=bool)

if os.path.exists(OUT_NPZ):
    print(f"Found checkpoint {OUT_NPZ}; trying to resume.")
    try:
        d = np.load(OUT_NPZ)
        if (
            len(d["snr_list"]) == len(SNR_LIST)
            and np.allclose(d["snr_list"], SNR_LIST)
            and int(d["n_instances"]) == N_INSTANCES
            and int(d["n_trials"]) == N_TRIALS
        ):
            for c in CONDITIONS:
                ber[c] = d[f"ber_{c}"]
            done = d["done"]
            print(f"  Resumed: {int(done.sum())}/{done.size} (SNR, instance) pairs already complete.")
        else:
            print(f"  Shape/SNR mismatch — restarting fresh.")
    except (KeyError, ValueError) as e:
        print(f"  Could not parse checkpoint ({e}); restarting fresh.")


def save_checkpoint():
    np.savez(
        OUT_NPZ,
        snr_list=np.array(SNR_LIST, dtype=np.float64),
        n_instances=N_INSTANCES,
        n_trials=N_TRIALS,
        n_code=N_CODE,
        num_iters=NUM_ITERS,
        lambda_bridge=LAMBDA_BRIDGE,
        bridge_pairs_per_check=BRIDGE_PAIRS_PER_CHECK,
        cluster_move_prob=CLUSTER_MOVE_PROB,
        done=done,
        **{f"ber_{c}": ber[c] for c in CONDITIONS},
    )


# ─────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────
total_pairs = len(SNR_LIST) * N_INSTANCES
print(f"n={N_CODE}: {len(SNR_LIST)} SNRs × {N_INSTANCES} instances × {N_TRIALS} trials × 3 conditions")
print(f"  SNR_LIST = {SNR_LIST}")
print(f"  Tasks: {total_pairs} (SNR, instance) pairs; remaining: {total_pairs - int(done.sum())}")

t_start = time.time()
pbar = tqdm(total=total_pairs, initial=int(done.sum()),
            desc=f"n={N_CODE}", unit="pair")

for si, snr in enumerate(SNR_LIST):
    for i in range(N_INSTANCES):
        if done[si, i]:
            continue

        instance_seed = i + 1
        H, r, cw = make_instance(snr, seed=instance_seed)
        pairs = parity_check_pairs(H)

        model_plain = LDPCGenerator_Qu4Fec(
            H, r, Hamming_encoding=True, bridge_vars=False,
        )
        model_bridge = LDPCGenerator_Qu4Fec(
            H, r, Hamming_encoding=True, bridge_vars=True,
            lambda_bridge=LAMBDA_BRIDGE,
            bridge_pairs_per_check=BRIDGE_PAIRS_PER_CHECK,
        )

        ber["nothing"][si, i] = run_condition(
            "nothing", model_plain, cw, pairs, N_TRIALS, INIT_SEED,
        )
        ber["bridge"][si, i] = run_condition(
            "bridge", model_bridge, cw, pairs, N_TRIALS, INIT_SEED,
        )
        ber["cluster"][si, i] = run_condition(
            "cluster", model_plain, cw, pairs, N_TRIALS, INIT_SEED,
        )

        done[si, i] = True
        save_checkpoint()

        pbar.set_postfix({
            "SNR": snr,
            "P(0) n/b/c": (
                f"{(ber['nothing'][:si+1, :i+1] == 0).mean():.2f}/"
                f"{(ber['bridge' ][:si+1, :i+1] == 0).mean():.2f}/"
                f"{(ber['cluster'][:si+1, :i+1] == 0).mean():.2f}"
            ),
        })
        pbar.update(1)

pbar.close()
print(f"\nTotal wall time: {(time.time() - t_start) / 3600:.2f} h")


# ─────────────────────────────────────────────
#  Aggregate and plot
# ─────────────────────────────────────────────
mean_ber = {c: ber[c].mean(axis=(1, 2)) for c in CONDITIONS}
p0       = {c: (ber[c] == 0).mean(axis=(1, 2)) for c in CONDITIONS}

print("\n── Aggregate results ──────────────────────────────")
header = f"{'SNR':>6}" + "".join(f"  {c+' BER':>14}" for c in CONDITIONS) + \
                          "".join(f"  {c+' P(0)':>14}" for c in CONDITIONS)
print(header)
for si, snr in enumerate(SNR_LIST):
    row = f"{snr:>6.2f}"
    row += "".join(f"  {mean_ber[c][si]:>14.5f}" for c in CONDITIONS)
    row += "".join(f"  {p0[c][si]:>14.4f}"      for c in CONDITIONS)
    print(row)

styles = {
    "nothing": ("k-o", "Plain Qu4Fec"),
    "bridge":  ("r-s", f"+ bridge variables (λ={LAMBDA_BRIDGE}, pairs/check={BRIDGE_PAIRS_PER_CHECK})"),
    "cluster": ("b-^", f"+ parity-cluster moves (p={CLUSTER_MOVE_PROB})"),
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
floor = 1.0 / (N_CODE * N_INSTANCES * N_TRIALS * 2)

for c in CONDITIONS:
    fmt, label = styles[c]
    axes[0].semilogy(SNR_LIST, np.maximum(mean_ber[c], floor), fmt,
                     linewidth=2, markersize=8, label=label)
axes[0].set_xlabel("SNR (dB)", fontsize=12)
axes[0].set_ylabel("Mean BER (per trial)", fontsize=12)
axes[0].set_title(f"BER vs SNR — n={N_CODE} LDPC", fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True, which="both", alpha=0.3)

for c in CONDITIONS:
    fmt, label = styles[c]
    axes[1].plot(SNR_LIST, p0[c], fmt,
                 linewidth=2, markersize=8, label=label)
axes[1].set_xlabel("SNR (dB)", fontsize=12)
axes[1].set_ylabel("P(per-trial BER = 0)", fontsize=12)
axes[1].set_title("Per-trial success probability", fontsize=12)
axes[1].set_ylim(-0.02, 1.05)
axes[1].legend(fontsize=10)
axes[1].grid(alpha=0.3)

fig.suptitle(
    f"Three-way scale-up: n={N_CODE}, dv={DV}, dc={DC}, "
    f"{N_INSTANCES} instances × {N_TRIALS} trials × {NUM_ITERS // 1000}K SA steps",
    fontsize=11,
)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
print(f"\nFigure saved → {OUT_PNG}")
print(f"Raw data saved → {OUT_NPZ}")
