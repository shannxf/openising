"""
Time-to-Solution (TTS) scale-up: nothing / bridge / parity-cluster moves.

Standard TTS (Rønnow et al. 2014):
    TTS(p_s, t) = t · log(1 − p_target) / log(1 − p_s)
where p_target = 0.99 (probability of finding the codeword across multiple
independent restarts). For each (instance, condition) we sweep over
NUM_ITERS_LIST, measure (p_s, t_avg) at each, and report the *optimal*
TTS — the minimum over NUM_ITERS. This captures the best annealing-time
choice per instance, which is the standard TTS-comparison metric.

Conditions (paired across same instances and trial seeds):
  (1) "nothing": plain Qu4Fec, single-spin SA
  (2) "bridge":  Qu4Fec + bridge variables (λ_bridge=0.1, pairs/check=1)
  (3) "cluster": plain Qu4Fec, SA with parity-cluster moves (prob=0.3)

Outputs
-------
- tts_n{N}.npz: success and wall_time arrays of shape
    (len(CONDITIONS), len(NUM_ITERS_LIST), len(SNR_LIST), N_INSTANCES, N_TRIALS)
  plus the `done` boolean array used for resume-on-restart.
- tts_n{N}.png: 2-panel figure
    (a) median optimal TTS vs SNR (log y) with IQR band, three curves
    (b) P(BER=0) vs SNR at the longest NUM_ITERS, three curves

Resume: existing .npz with matching shape is loaded; completed (SNR, instance)
pairs are skipped. Checkpoint written after every (SNR, instance) pair.

Usage
-----
    python scripts/ldpc/exp/run_tts_scaleup.py --n 64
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
from ising.solvers.SAClusterFast import SAClusterFastSolver as SAClusterSolver


# ─────────────────────────────────────────────
#  Hyperparameters
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=64, choices=[32, 64, 128],
                    help="LDPC code length")
args = parser.parse_args()

N_CODE = args.n
DV, DC = 4, 8
# Extended SNR range — pushes deeper into the hard regime where cluster moves
# showed promise at n=64.
SNR_LIST        = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
NUM_ITERS_LIST  = [50_000, 200_000, 1_000_000]
# Bigger samples to narrow IQR bands.
N_INSTANCES     = 50
N_TRIALS        = 30

T_INIT       = 5.0
T_FINAL      = 0.05

LAMBDA_BRIDGE          = 0.1
BRIDGE_PAIRS_PER_CHECK = 1
CLUSTER_MOVE_PROB      = 0.3
INIT_SEED              = 42
P_TARGET               = 0.99

CONDITIONS = ["nothing", "bridge", "cluster"]
OUT_DIR = "results/ldpc/tts_scaleup"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_NPZ = f"{OUT_DIR}/tts_wide_n{N_CODE}.npz"
OUT_PNG = f"{OUT_DIR}/tts_wide_n{N_CODE}.png"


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


def make_instance(snr_db, seed):
    np.random.seed(seed)
    H, G = make_ldpc(n_code=N_CODE, d_v=DV, d_c=DC, systematic=True, sparse=False)
    M = G.shape[1]
    m = np.random.default_rng(seed).integers(0, 2, size=M, dtype=int)
    r = encode(G, m, snr_db)
    cw = (G.astype(int) @ m.astype(int)) % 2
    return H.astype(int), r, cw


def compute_ber(state, codeword):
    n = len(codeword)
    decoded = ((1 - np.where(state[:n] >= 0, 1, -1)) // 2).astype(int)
    return float(np.mean(decoded != codeword))


def run_trials(condition, model, codeword, pairs, num_iters, n_trials, base_seed):
    """Run n_trials at given num_iters, return arrays (success, wall_time)."""
    cooling_rate = (T_FINAL / T_INIT) ** (1.0 / num_iters)
    successes = np.zeros(n_trials, dtype=np.int8)
    wts       = np.zeros(n_trials, dtype=np.float32)
    solver = SAClusterSolver()
    for t in range(n_trials):
        np.random.seed(base_seed + t)
        init = np.random.uniform(-1, 1, model.num_variables)
        if condition == "cluster":
            cluster_pairs = pairs
            prob = CLUSTER_MOVE_PROB
        else:
            cluster_pairs = None
            prob = 0.0
        t0 = time.time()
        s, _, _, _ = solver.solve(
            model, init, num_iterations=num_iters,
            initial_temp=T_INIT, cooling_rate=cooling_rate,
            cluster_pairs=cluster_pairs, cluster_move_prob=prob,
            seed=base_seed + t,
        )
        wts[t] = time.time() - t0
        ber = compute_ber(s, codeword)
        successes[t] = 1 if ber == 0.0 else 0
    return successes, wts


def compute_tts(p_s: float, t_avg: float, p_target: float = P_TARGET) -> float:
    """Standard Rønnow TTS formula. Returns inf if p_s is too small to estimate."""
    if p_s <= 0.0:
        return float("inf")
    if p_s >= 1.0:
        return float(t_avg)         # one trial suffices
    return float(t_avg * np.log(1.0 - p_target) / np.log(1.0 - p_s))


# ─────────────────────────────────────────────
#  Resume / initialise
# ─────────────────────────────────────────────
shape = (len(CONDITIONS), len(NUM_ITERS_LIST), len(SNR_LIST),
         N_INSTANCES, N_TRIALS)
success   = np.zeros(shape, dtype=np.int8)
wall_time = np.zeros(shape, dtype=np.float32)
done = np.zeros((len(SNR_LIST), N_INSTANCES), dtype=bool)

if os.path.exists(OUT_NPZ):
    print(f"Found checkpoint {OUT_NPZ}; trying to resume.")
    try:
        d = np.load(OUT_NPZ)
        if (
            len(d["snr_list"]) == len(SNR_LIST)
            and np.allclose(d["snr_list"], SNR_LIST)
            and len(d["num_iters_list"]) == len(NUM_ITERS_LIST)
            and np.array_equal(d["num_iters_list"], NUM_ITERS_LIST)
            and int(d["n_instances"]) == N_INSTANCES
            and int(d["n_trials"]) == N_TRIALS
        ):
            success   = d["success"]
            wall_time = d["wall_time"]
            done      = d["done"]
            print(f"  Resumed: {int(done.sum())}/{done.size} pairs already done.")
        else:
            print("  Shape/SNR/iters mismatch — restarting fresh.")
    except (KeyError, ValueError) as e:
        print(f"  Could not parse checkpoint ({e}); restarting fresh.")


def save_checkpoint():
    np.savez(
        OUT_NPZ,
        snr_list=np.array(SNR_LIST, dtype=np.float64),
        num_iters_list=np.array(NUM_ITERS_LIST, dtype=np.int64),
        conditions=np.array(CONDITIONS),
        n_instances=N_INSTANCES,
        n_trials=N_TRIALS,
        n_code=N_CODE,
        lambda_bridge=LAMBDA_BRIDGE,
        bridge_pairs_per_check=BRIDGE_PAIRS_PER_CHECK,
        cluster_move_prob=CLUSTER_MOVE_PROB,
        p_target=P_TARGET,
        done=done,
        success=success,
        wall_time=wall_time,
    )


# ─────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────
total_pairs = len(SNR_LIST) * N_INSTANCES
print(f"n={N_CODE}: {len(SNR_LIST)} SNRs × {N_INSTANCES} instances × {N_TRIALS} trials × "
      f"{len(NUM_ITERS_LIST)} NUM_ITERS × 3 conditions")
print(f"  SNR_LIST = {SNR_LIST}")
print(f"  NUM_ITERS_LIST = {NUM_ITERS_LIST}")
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

        for ci, cond in enumerate(CONDITIONS):
            model = model_bridge if cond == "bridge" else model_plain
            for ti, num_iters in enumerate(NUM_ITERS_LIST):
                succ, wts = run_trials(
                    cond, model, cw, pairs, num_iters, N_TRIALS, INIT_SEED,
                )
                success  [ci, ti, si, i] = succ
                wall_time[ci, ti, si, i] = wts

        done[si, i] = True
        save_checkpoint()

        # Postfix: median optimal TTS so far per condition (only over completed
        # pairs), plus running success-rate at longest NUM_ITERS.
        post = {"SNR": snr}
        for ci, cond in enumerate(CONDITIONS):
            p0 = success[ci, -1, :si+1, :i+1].mean()
            post[f"P0_{cond[0]}"] = f"{p0:.2f}"
        pbar.set_postfix(post)
        pbar.update(1)

pbar.close()
print(f"\nTotal wall time: {(time.time() - t_start) / 3600:.2f} h")


# ─────────────────────────────────────────────
#  Aggregate: optimal TTS per instance, then median over instances
# ─────────────────────────────────────────────
def aggregate_tts():
    """Returns dict[condition] -> (median_tts, q25, q75) arrays of shape (n_snrs,).
    Plus dict[condition] -> tts_per_instance of shape (n_snrs, n_instances)."""
    out_med, out_q25, out_q75, out_per_inst = {}, {}, {}, {}
    for ci, cond in enumerate(CONDITIONS):
        # p_s and avg wall_time at every (NUM_ITERS, SNR, instance)
        p_s   = success  [ci].mean(axis=-1)        # (T, S, I)
        t_avg = wall_time[ci].mean(axis=-1)        # (T, S, I)

        # TTS at every (NUM_ITERS, SNR, instance)
        tts = np.full(p_s.shape, np.inf, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            mask_mid = (p_s > 0.0) & (p_s < 1.0)
            tts_mid  = t_avg * np.log(1.0 - P_TARGET) / np.log(1.0 - p_s)
            tts = np.where(mask_mid, tts_mid, tts)
            tts = np.where(p_s >= 1.0, t_avg, tts)
        # Optimal TTS per (SNR, instance) = min over NUM_ITERS
        tts_opt = tts.min(axis=0)                  # (S, I)
        out_per_inst[cond] = tts_opt
        # Median / quartiles over instances; ignore inf-only rows by reporting inf.
        finite_mask = np.isfinite(tts_opt)
        med = np.full(len(SNR_LIST), np.inf)
        q25 = np.full(len(SNR_LIST), np.inf)
        q75 = np.full(len(SNR_LIST), np.inf)
        for si in range(len(SNR_LIST)):
            vals = tts_opt[si][finite_mask[si]]
            if vals.size == 0:
                continue
            med[si] = np.median(vals)
            q25[si] = np.percentile(vals, 25)
            q75[si] = np.percentile(vals, 75)
        out_med[cond] = med
        out_q25[cond] = q25
        out_q75[cond] = q75
    return out_med, out_q25, out_q75, out_per_inst


tts_med, tts_q25, tts_q75, tts_per_inst = aggregate_tts()
p0_at_longest = {
    cond: success[ci, -1].mean(axis=(1, 2))
    for ci, cond in enumerate(CONDITIONS)
}

print("\n── Aggregate TTS ──────────────────────────────────────")
for cond in CONDITIONS:
    print(f"  {cond}:")
    for si, snr in enumerate(SNR_LIST):
        med = tts_med[cond][si]
        q25 = tts_q25[cond][si]
        q75 = tts_q75[cond][si]
        n_finite = int(np.isfinite(tts_per_inst[cond][si]).sum())
        med_s   = f"{med:.3f}s"   if np.isfinite(med) else "∞"
        q25_s   = f"{q25:.3f}s"   if np.isfinite(q25) else "∞"
        q75_s   = f"{q75:.3f}s"   if np.isfinite(q75) else "∞"
        print(f"    SNR={snr:.2f}  TTS_med={med_s}  IQR=[{q25_s}, {q75_s}]"
              f"  ({n_finite}/{N_INSTANCES} solvable)")


# ─────────────────────────────────────────────
#  Plot
# ─────────────────────────────────────────────
styles = {
    "nothing": ("k", "o", "Plain Qu4Fec"),
    "bridge":  ("r", "s", f"+ bridge variables (λ={LAMBDA_BRIDGE}, pairs/check={BRIDGE_PAIRS_PER_CHECK})"),
    "cluster": ("b", "^", f"+ parity-cluster moves (p={CLUSTER_MOVE_PROB})"),
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# (a) Median optimal TTS vs SNR with IQR band
for cond in CONDITIONS:
    color, marker, label = styles[cond]
    med = tts_med[cond]
    q25 = tts_q25[cond]
    q75 = tts_q75[cond]
    finite = np.isfinite(med)
    axes[0].plot(np.array(SNR_LIST)[finite], med[finite],
                 color=color, marker=marker, linewidth=2, markersize=8, label=label)
    band_finite = np.isfinite(q25) & np.isfinite(q75)
    axes[0].fill_between(np.array(SNR_LIST)[band_finite],
                         q25[band_finite], q75[band_finite],
                         color=color, alpha=0.15)
axes[0].set_yscale("log")
axes[0].set_xlabel("SNR (dB)", fontsize=12)
axes[0].set_ylabel("Optimal TTS (s, p_target=99%)", fontsize=12)
axes[0].set_title(f"Median optimal TTS vs SNR — n={N_CODE}", fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True, which="both", alpha=0.3)

# (b) P(BER=0) at longest NUM_ITERS
for cond in CONDITIONS:
    color, marker, label = styles[cond]
    axes[1].plot(SNR_LIST, p0_at_longest[cond],
                 color=color, marker=marker, linewidth=2, markersize=8, label=label)
axes[1].set_xlabel("SNR (dB)", fontsize=12)
axes[1].set_ylabel(f"P(per-trial BER = 0) at NUM_ITERS = {NUM_ITERS_LIST[-1]:,}", fontsize=12)
axes[1].set_title("Per-trial success probability (longest schedule)", fontsize=12)
axes[1].set_ylim(-0.02, 1.05)
axes[1].legend(fontsize=10)
axes[1].grid(alpha=0.3)

fig.suptitle(
    f"TTS scale-up: n={N_CODE}, dv={DV}, dc={DC}, "
    f"{N_INSTANCES} instances × {N_TRIALS} trials × "
    f"NUM_ITERS ∈ {NUM_ITERS_LIST}",
    fontsize=11,
)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
print(f"\nFigure saved → {OUT_PNG}")
print(f"Raw data saved → {OUT_NPZ}")
