"""
Scale-up comparison on BP-failure instances: 6 methods on LDPC codes
that classical belief propagation fails on.

Identical to run_compare_random.py *except* the instance pool is pre-
filtered. For each SNR we generate random seeds until N_INSTANCES yield
BP failures (BP returns a non-codeword within BP_MAXITER iterations).
All SA-based methods are then run on those BP-failed instances.

The purpose is to characterise how the SA-based methods perform on
exactly the regime where classical BP doesn't work. BP itself is
included with TTS = ∞ on these instances by construction.

Resume: same checkpoint format as run_compare_random.py but the
selected instance seeds are also recorded (so resuming uses the same
BP-hard set even if regeneration happens).

Usage:
    python scripts/ldpc/exp/run_compare_bphard.py --n 64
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
from pyldpc import make_ldpc, encode, decode

from ising.generators.LDPC          import LDPCGenerator_Qu4Fec
from ising.solvers.SAClusterFast     import SAClusterFastSolver
from ising.solvers.SAClusterSyndrome import SAClusterSyndromeSolver


# ─────────────────────────────────────────────
#  Hyperparameters
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=64, choices=[32, 64, 128])
args = parser.parse_args()

N_CODE = args.n
DV, DC = 4, 8
SNR_LIST       = [1.0, 1.5, 2.0, 2.5, 3.0]
N_INSTANCES    = 50         # number of BP-FAILED instances per SNR
N_TRIALS       = 30
NUM_ITERS_LIST = [50_000, 200_000, 1_000_000]
T_INIT, T_FINAL = 5.0, 0.05
P_TARGET = 0.99

LAMBDA_BRIDGE          = 0.1
BRIDGE_PAIRS_PER_CHECK = 1
CLUSTER_PROB_ALONE     = 0.3
SYNDROME_PROB_ALONE    = 0.3
CLUSTER_PROB_COMB      = 0.2
SYNDROME_PROB_COMB     = 0.15
BP_MAXITER             = 100
INIT_SEED              = 42
MAX_SEED_SEARCH        = 2000  # max seeds to try while searching for BP failures per SNR

METHODS = ["plain", "bridge", "cluster", "syndrome", "combined", "bp"]
SA_METHODS = ["plain", "bridge", "cluster", "syndrome", "combined"]

OUT_DIR = "results/ldpc/tts_compare"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_NPZ = f"{OUT_DIR}/tts_compare_bphard_n{N_CODE}.npz"
OUT_PNG = f"{OUT_DIR}/tts_compare_bphard_n{N_CODE}.png"


# ─────────────────────────────────────────────
#  Helpers (same as random)
# ─────────────────────────────────────────────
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


def run_sa(method, model, H, codeword, pairs, num_iters, n_trials, base_seed):
    cooling = (T_FINAL / T_INIT) ** (1.0 / num_iters)
    succ = np.zeros(n_trials, dtype=np.int8)
    wts  = np.zeros(n_trials, dtype=np.float32)

    if method == "plain" or method == "bridge":
        solver_factory = lambda: SAClusterFastSolver()
        use_syndrome = False
        cprob, sprob = 0.0, 0.0
    elif method == "cluster":
        solver_factory = lambda: SAClusterSyndromeSolver()
        use_syndrome = True
        cprob, sprob = CLUSTER_PROB_ALONE, 0.0
    elif method == "syndrome":
        solver_factory = lambda: SAClusterSyndromeSolver()
        use_syndrome = True
        cprob, sprob = 0.0, SYNDROME_PROB_ALONE
    elif method == "combined":
        solver_factory = lambda: SAClusterSyndromeSolver()
        use_syndrome = True
        cprob, sprob = CLUSTER_PROB_COMB, SYNDROME_PROB_COMB
    else:
        raise ValueError(method)

    for t in range(n_trials):
        np.random.seed(base_seed + t)
        init = np.random.uniform(-1, 1, model.num_variables)
        solver = solver_factory()
        t0 = time.time()
        if use_syndrome:
            s, _, _, _ = solver.solve(
                model, init, num_iterations=num_iters,
                initial_temp=T_INIT, cooling_rate=cooling,
                H=H, n_code_bits=N_CODE,
                cluster_pairs=pairs, cluster_move_prob=cprob,
                syndrome_fix_prob=sprob,
                seed=base_seed + t,
            )
        else:
            s, _, _, _ = solver.solve(
                model, init, num_iterations=num_iters,
                initial_temp=T_INIT, cooling_rate=cooling,
                cluster_pairs=None, cluster_move_prob=0.0,
                seed=base_seed + t,
            )
        wts[t]  = time.time() - t0
        succ[t] = 1 if compute_ber(s, codeword) == 0.0 else 0
    return succ, wts


def run_bp(H, r, codeword, snr_db, maxiter=BP_MAXITER):
    t0 = time.time()
    try:
        decoded = decode(H, r, snr_db, maxiter=maxiter)
    except Exception:
        return 0, time.time() - t0
    runtime = time.time() - t0
    success = int(np.array_equal(decoded[: len(codeword)].astype(int), codeword.astype(int)))
    return success, runtime


# ─────────────────────────────────────────────
#  Find BP-failure instances per SNR
# ─────────────────────────────────────────────
def find_bp_failures_for_snr(snr, n_instances, max_seed_search,
                             bp_runtimes_dict, instance_seeds_dict):
    """Search through random seeds, keeping only those where BP fails.
    Populates instance_seeds_dict[snr] and bp_runtimes_dict[snr].
    """
    instance_seeds_dict[snr] = []
    bp_runtimes_dict[snr] = []
    for seed in range(1, max_seed_search + 1):
        H, r, cw = make_instance(snr, seed=seed)
        success, runtime = run_bp(H, r, cw, snr_db=snr)
        if success == 0:
            instance_seeds_dict[snr].append(seed)
            bp_runtimes_dict[snr].append(runtime)
            if len(instance_seeds_dict[snr]) >= n_instances:
                break
    return len(instance_seeds_dict[snr])


# ─────────────────────────────────────────────
#  Storage + resume
# ─────────────────────────────────────────────
sa_shape = (len(SA_METHODS), len(NUM_ITERS_LIST), len(SNR_LIST),
            N_INSTANCES, N_TRIALS)
bp_shape = (len(SNR_LIST), N_INSTANCES)
sa_success    = np.zeros(sa_shape, dtype=np.int8)
sa_wall_time  = np.zeros(sa_shape, dtype=np.float32)
bp_runtime    = np.zeros(bp_shape, dtype=np.float32)
instance_seeds = -np.ones(bp_shape, dtype=np.int32)
done = np.zeros(bp_shape, dtype=bool)
search_done = np.zeros(len(SNR_LIST), dtype=bool)

if os.path.exists(OUT_NPZ):
    print(f"Found checkpoint {OUT_NPZ}; trying to resume.")
    try:
        d = np.load(OUT_NPZ)
        ok = (
            len(d["snr_list"]) == len(SNR_LIST)
            and np.allclose(d["snr_list"], SNR_LIST)
            and len(d["num_iters_list"]) == len(NUM_ITERS_LIST)
            and np.array_equal(d["num_iters_list"], NUM_ITERS_LIST)
            and int(d["n_instances"]) == N_INSTANCES
            and int(d["n_trials"]) == N_TRIALS
        )
        if ok:
            sa_success     = d["sa_success"]
            sa_wall_time   = d["sa_wall_time"]
            bp_runtime     = d["bp_runtime"]
            instance_seeds = d["instance_seeds"]
            done           = d["done"]
            search_done    = d["search_done"]
            print(f"  Resumed: {int(done.sum())}/{done.size} pairs already done.")
        else:
            print("  Shape mismatch — restarting fresh.")
    except (KeyError, ValueError) as e:
        print(f"  Could not parse checkpoint ({e}); restarting fresh.")


def save_checkpoint():
    np.savez(
        OUT_NPZ,
        snr_list=np.array(SNR_LIST, dtype=np.float64),
        num_iters_list=np.array(NUM_ITERS_LIST, dtype=np.int64),
        methods=np.array(METHODS),
        sa_methods=np.array(SA_METHODS),
        n_instances=N_INSTANCES,
        n_trials=N_TRIALS,
        n_code=N_CODE,
        done=done,
        search_done=search_done,
        sa_success=sa_success,
        sa_wall_time=sa_wall_time,
        bp_runtime=bp_runtime,
        instance_seeds=instance_seeds,
    )


# ─────────────────────────────────────────────
#  Phase 1: find BP-failure instances per SNR
# ─────────────────────────────────────────────
print(f"Phase 1: finding {N_INSTANCES} BP-failure instances per SNR "
      f"(max search = {MAX_SEED_SEARCH} seeds/SNR)…")
for si, snr in enumerate(SNR_LIST):
    if search_done[si]:
        print(f"  SNR={snr:.2f}: previously found "
              f"{(instance_seeds[si] >= 0).sum()} instances")
        continue
    seeds_for_snr = []
    runtimes_for_snr = []
    n_failures = 0
    for seed in range(1, MAX_SEED_SEARCH + 1):
        H, r, cw = make_instance(snr, seed=seed)
        success, runtime = run_bp(H, r, cw, snr_db=snr)
        if success == 0:
            seeds_for_snr.append(seed)
            runtimes_for_snr.append(runtime)
            n_failures += 1
            if n_failures >= N_INSTANCES:
                break
    found = len(seeds_for_snr)
    print(f"  SNR={snr:.2f}: searched {seed} seeds, kept {found} BP failures")
    if found < N_INSTANCES:
        print(f"  ⚠ only found {found}/{N_INSTANCES} at SNR={snr}; padding with -1")
    for i in range(found):
        instance_seeds[si, i] = seeds_for_snr[i]
        bp_runtime[si, i]     = runtimes_for_snr[i]
    search_done[si] = True
    save_checkpoint()


# ─────────────────────────────────────────────
#  Phase 2: warm up JITs, then run SA methods on BP-failure pool
# ─────────────────────────────────────────────
print("\nWarming up JIT…")
H_w, _ = make_ldpc(n_code=N_CODE, d_v=DV, d_c=DC, systematic=True, sparse=False)
m_w = LDPCGenerator_Qu4Fec(H_w.astype(int), np.zeros(N_CODE),
                            Hamming_encoding=True, bridge_vars=False)
SAClusterFastSolver().solve(m_w, np.random.uniform(-1, 1, m_w.num_variables),
                             1000, 5.0, 0.999, seed=0)
SAClusterSyndromeSolver().solve(
    m_w, np.random.uniform(-1, 1, m_w.num_variables),
    1000, 5.0, 0.999, H=H_w.astype(int), n_code_bits=N_CODE,
    cluster_pairs=parity_check_pairs(H_w),
    cluster_move_prob=0.2, syndrome_fix_prob=0.2, seed=0,
)


total_pairs = len(SNR_LIST) * N_INSTANCES
print(f"\nn={N_CODE}: {len(SNR_LIST)} SNRs × {N_INSTANCES} BP-failure instances × "
      f"{N_TRIALS} trials × {len(NUM_ITERS_LIST)} NUM_ITERS × {len(SA_METHODS)} SA methods")
print(f"  Tasks: {total_pairs} (SNR, instance) pairs; remaining: {total_pairs - int(done.sum())}")

t_start = time.time()
pbar = tqdm(total=total_pairs, initial=int(done.sum()),
            desc=f"bphard n={N_CODE}", unit="pair")

for si, snr in enumerate(SNR_LIST):
    for i in range(N_INSTANCES):
        if done[si, i]:
            continue
        seed_used = int(instance_seeds[si, i])
        if seed_used < 0:
            # Padding — couldn't find enough BP-failures at this SNR.
            done[si, i] = True
            pbar.update(1)
            continue

        H, r, cw = make_instance(snr, seed=seed_used)
        pairs = parity_check_pairs(H)

        model_plain  = LDPCGenerator_Qu4Fec(
            H, r, Hamming_encoding=True, bridge_vars=False,
        )
        model_bridge = LDPCGenerator_Qu4Fec(
            H, r, Hamming_encoding=True, bridge_vars=True,
            lambda_bridge=LAMBDA_BRIDGE,
            bridge_pairs_per_check=BRIDGE_PAIRS_PER_CHECK,
        )

        for mi, method in enumerate(SA_METHODS):
            model = model_bridge if method == "bridge" else model_plain
            for ti, ni in enumerate(NUM_ITERS_LIST):
                succ, wts = run_sa(method, model, H, cw, pairs, ni, N_TRIALS, INIT_SEED)
                sa_success  [mi, ti, si, i] = succ
                sa_wall_time[mi, ti, si, i] = wts

        done[si, i] = True
        save_checkpoint()

        post = {"SNR": snr}
        for mi, m in enumerate(SA_METHODS):
            p = sa_success[mi, -1, si, :i+1].mean()
            post[f"P0_{m[0]}"] = f"{p:.2f}"
        pbar.set_postfix(post)
        pbar.update(1)

pbar.close()
print(f"\nTotal wall time: {(time.time() - t_start) / 3600:.2f} h")


# ─────────────────────────────────────────────
#  Aggregate + plot
# ─────────────────────────────────────────────
def sa_optimal_tts(mi):
    p_s   = sa_success[mi].mean(axis=-1)
    t_avg = sa_wall_time[mi].mean(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tts = np.where(
            (p_s > 0.0) & (p_s < 1.0),
            t_avg * np.log(1.0 - P_TARGET) / np.log(1.0 - p_s),
            np.where(p_s >= 1.0, t_avg, np.inf),
        )
    return tts.min(axis=0)


def median_iqr(per_inst):
    n_snrs = per_inst.shape[0]
    med = np.full(n_snrs, np.inf)
    q25 = np.full(n_snrs, np.inf)
    q75 = np.full(n_snrs, np.inf)
    for si in range(n_snrs):
        vals = per_inst[si][np.isfinite(per_inst[si])]
        if vals.size > 0:
            med[si] = np.median(vals)
            q25[si] = np.percentile(vals, 25)
            q75[si] = np.percentile(vals, 75)
    return med, q25, q75


styles = {
    "plain":    ("k",          "o", "Plain Qu4Fec"),
    "bridge":   ("tab:red",    "s", "+ bridge vars"),
    "cluster":  ("tab:blue",   "^", "+ cluster moves"),
    "syndrome": ("tab:green",  "v", "+ syndrome-fix"),
    "combined": ("tab:purple", "D", "+ cluster + syndrome (combined)"),
}

print("\n── Median optimal TTS on BP-failure instances ────────────────")
print(f"{'method':>10s}", end="")
for snr in SNR_LIST:
    print(f"  SNR={snr:>3.1f}", end="")
print()
for method in SA_METHODS:
    print(f"{method:>10s}", end="")
    mi = SA_METHODS.index(method)
    meds, _, _ = median_iqr(sa_optimal_tts(mi))
    for v in meds:
        s = f"{v:.3f}s" if np.isfinite(v) else "  ∞"
        print(f"  {s:>9s}", end="")
    print()
print(f"{'bp':>10s}", end="")
for _ in SNR_LIST:
    print(f"  {'∞':>9s}", end="")
print("  (by construction: BP fails on every instance)")

fig, ax = plt.subplots(figsize=(10, 6))
for method in SA_METHODS:
    color, marker, label = styles[method]
    mi = SA_METHODS.index(method)
    meds, q25, q75 = median_iqr(sa_optimal_tts(mi))
    finite = np.isfinite(meds)
    ax.plot(np.array(SNR_LIST)[finite], meds[finite],
            color=color, marker=marker, linewidth=2, markersize=8, label=label)
    band = np.isfinite(q25) & np.isfinite(q75)
    ax.fill_between(np.array(SNR_LIST)[band], q25[band], q75[band],
                    color=color, alpha=0.10)
ax.set_yscale("log")
ax.set_xlabel("SNR (dB)", fontsize=13)
ax.set_ylabel(f"Median optimal TTS (s, p_target={int(P_TARGET*100)}%)", fontsize=13)
ax.set_title(f"BP-failure instances, n={N_CODE}, dv={DV}, dc={DC}, "
             f"{N_INSTANCES} instances × {N_TRIALS} trials", fontsize=11)
ax.legend(fontsize=10, loc="best")
ax.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
print(f"\nFigure saved → {OUT_PNG}")
print(f"Raw data → {OUT_NPZ}")
