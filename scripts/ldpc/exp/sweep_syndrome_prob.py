"""
Quick sweep of syndrome_fix_prob (with cluster_prob fixed at 0.2) at the
hard-regime SNR. Picks a value for the scale-up experiment.

We measure TTS over 15 instances × 25 trials at NUM_ITERS ∈ {200K, 1M}.
~10 minutes total.
"""

import os, sys, time
os.environ["TOP"] = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))  # repo root
sys.path.insert(0, os.environ["TOP"])
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import numpy as np
from pyldpc import make_ldpc, encode

from ising.generators.LDPC          import LDPCGenerator_Qu4Fec
from ising.solvers.SAClusterSyndrome import SAClusterSyndromeSolver


N_CODE       = 64
DV, DC       = 4, 8
SNR          = 1.5
N_INSTANCES  = 15
N_TRIALS     = 25
NUM_ITERS_LIST = [200_000, 1_000_000]
T_INIT, T_FINAL = 5.0, 0.05
P_TARGET = 0.99

CLUSTER_PROB_FIXED = 0.2
SYNDROME_PROB_LIST = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]


def parity_check_pairs(H):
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
    m = np.random.default_rng(seed).integers(0, 2, size=G.shape[1], dtype=int)
    r = encode(G, m, snr_db)
    cw = (G.astype(int) @ m.astype(int)) % 2
    return H.astype(int), r, cw


def compute_ber(state, codeword):
    n = len(codeword)
    decoded = ((1 - np.where(state[:n] >= 0, 1, -1)) // 2).astype(int)
    return float(np.mean(decoded != codeword))


def compute_tts(p_s, t, p_target=P_TARGET):
    if p_s <= 0.0:
        return float("inf")
    if p_s >= 1.0:
        return float(t)
    return float(t * np.log(1.0 - p_target) / np.log(1.0 - p_s))


# Warm up JIT
print("Warming up JIT…")
np.random.seed(99)
H_w, _ = make_ldpc(n_code=N_CODE, d_v=DV, d_c=DC, systematic=True, sparse=False)
r_w = np.zeros(N_CODE)
m_w = LDPCGenerator_Qu4Fec(H_w.astype(int), r_w, Hamming_encoding=True, bridge_vars=False)
SAClusterSyndromeSolver().solve(
    m_w, np.random.uniform(-1, 1, m_w.num_variables),
    num_iterations=1000, initial_temp=5.0, cooling_rate=0.999,
    H=H_w.astype(int), n_code_bits=N_CODE,
    cluster_pairs=parity_check_pairs(H_w),
    cluster_move_prob=0.2, syndrome_fix_prob=0.2, seed=0,
)


print(f"\n  n={N_CODE}, SNR={SNR}, {N_INSTANCES} instances × {N_TRIALS} trials")
print(f"  cluster_prob = {CLUSTER_PROB_FIXED} (fixed)")
print(f"  sweeping syndrome_fix_prob ∈ {SYNDROME_PROB_LIST}\n")

# Precompute all instances upfront
instances = [make_instance(SNR, seed=i + 1) for i in range(N_INSTANCES)]
pairs_list = [parity_check_pairs(H) for H, _, _ in instances]
models_list = [
    LDPCGenerator_Qu4Fec(H, r, Hamming_encoding=True, bridge_vars=False)
    for H, r, _ in instances
]

print(f"  {'syndrome_prob':>14s}  {'median TTS':>12s}  {'P(BER=0) @1M':>14s}  "
      f"{'s/trial @1M':>12s}  {'syn_acc':>9s}")

t_start = time.time()

for sprob in SYNDROME_PROB_LIST:
    tts_per_inst = np.full(N_INSTANCES, np.inf)
    p_s_max = 0.0
    wall_max = 0.0
    syn_acc_avg = 0.0

    for i in range(N_INSTANCES):
        H, r, cw = instances[i]
        pairs = pairs_list[i]
        model = models_list[i]
        best_tts = float("inf")
        for ni in NUM_ITERS_LIST:
            cooling = (T_FINAL / T_INIT) ** (1.0 / ni)
            succ = 0
            wt_sum = 0.0
            syn_sum = 0.0
            solver = SAClusterSyndromeSolver()
            for t in range(N_TRIALS):
                np.random.seed(42 + t)
                init = np.random.uniform(-1, 1, model.num_variables)
                t0 = time.time()
                s, _, _, _ = solver.solve(
                    model, init, num_iterations=ni,
                    initial_temp=T_INIT, cooling_rate=cooling,
                    H=H, n_code_bits=N_CODE,
                    cluster_pairs=pairs,
                    cluster_move_prob=CLUSTER_PROB_FIXED,
                    syndrome_fix_prob=sprob,
                    seed=42 + t,
                )
                wt_sum += time.time() - t0
                if compute_ber(s, cw) == 0.0:
                    succ += 1
                syn_sum += solver.last_syn_accept_rate
            p_s = succ / N_TRIALS
            t_avg = wt_sum / N_TRIALS
            tts = compute_tts(p_s, t_avg)
            if tts < best_tts:
                best_tts = tts
            if ni == NUM_ITERS_LIST[-1]:
                p_s_max     += p_s   / N_INSTANCES
                wall_max    += t_avg / N_INSTANCES
                syn_acc_avg += (syn_sum / N_TRIALS) / N_INSTANCES
        tts_per_inst[i] = best_tts

    finite = tts_per_inst[np.isfinite(tts_per_inst)]
    med = float(np.median(finite)) if finite.size > 0 else float("inf")
    print(f"  {sprob:>14.2f}  {med:>10.4f}s   "
          f"{p_s_max:>13.3f}   {wall_max*1000:>10.1f}ms   "
          f"{syn_acc_avg:>8.3f}")

print(f"\nTotal sweep time: {(time.time() - t_start)/60:.1f} min")
