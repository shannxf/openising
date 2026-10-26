"""
BER comparison: 6 methods on random LDPC or BP-failure LDPC.

Methods: plain / bridge / cluster / syndrome / combined / BP — same as
run_compare_*.py, but here we record full per-trial BER (not just the
binary "BER = 0?") so we can plot mean BER vs SNR and best-of-N BER vs SNR.

Standard practice in LDPC literature reports BER (or FER) at fixed
compute budget, not TTS. This script complements the TTS comparison.

For SA methods: NUM_ITERS = 200,000 (fixed moderate budget). For each
(SNR, instance) we run N_TRIALS independent trials and store the
per-trial BER.

For BP: single deterministic run per instance, BER of the decoded output
(which is nonzero on BP failures by construction).

Resume on restart: per-(SNR, instance) checkpoint.

Usage:
    python scripts/ldpc/exp/run_ber_comparison.py --pool random
    python scripts/ldpc/exp/run_ber_comparison.py --pool bphard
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
parser.add_argument("--pool", type=str, required=True, choices=["random", "bphard"],
                    help="instance pool: random LDPC or BP-failure LDPC")
args = parser.parse_args()

N_CODE     = args.n
POOL       = args.pool
DV, DC     = 4, 8
# Wide SNR sweep (-5 to 25 dB, step 5) — spans noise-dominated through saturation.
SNR_LIST       = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
N_INSTANCES    = 10_000
N_TRIALS       = 20
NUM_ITERS      = 200_000          # fixed moderate budget for all SA methods
T_INIT, T_FINAL = 5.0, 0.05
COOLING_RATE   = (T_FINAL / T_INIT) ** (1.0 / NUM_ITERS)

LAMBDA_BRIDGE          = 0.1
BRIDGE_PAIRS_PER_CHECK = 1
CLUSTER_PROB_ALONE     = 0.3
SYNDROME_PROB_ALONE    = 0.3
CLUSTER_PROB_COMB      = 0.2
SYNDROME_PROB_COMB     = 0.15
BP_MAXITER             = 100
INIT_SEED              = 42
# At high SNR, BP rarely fails; cap the seed search so we don't spend forever
# trying to fill the BP-hard pool. If fewer than N_INSTANCES failures are found
# within this many seeds, we use whatever we got (rows beyond stay as inf/NaN).
MAX_SEED_SEARCH        = 1_000_000

METHODS     = ["plain", "bridge", "cluster", "syndrome", "combined", "bp"]
SA_METHODS  = ["plain", "bridge", "cluster", "syndrome", "combined"]

OUT_DIR     = "results/ldpc/ber_compare"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_NPZ     = f"{OUT_DIR}/ber_compare_mega_{POOL}_wide_n{N_CODE}.npz"
OUT_PNG     = f"{OUT_DIR}/ber_compare_mega_{POOL}_wide_n{N_CODE}.png"
OUT_TTS_PNG = f"{OUT_DIR}/tts_compare_mega_{POOL}_wide_n{N_CODE}.png"
P_TARGET    = 0.99   # for TTS calculation


# ─────────────────────────────────────────────
#  Helpers (same as compare_*)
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


def run_sa(method, model, H, codeword, pairs, base_seed):
    """Returns (bers, wall_times) arrays of length N_TRIALS."""
    bers = np.zeros(N_TRIALS, dtype=np.float32)
    wts  = np.zeros(N_TRIALS, dtype=np.float32)
    if method == "plain" or method == "bridge":
        use_syndrome = False
        cprob, sprob = 0.0, 0.0
    elif method == "cluster":
        use_syndrome = True
        cprob, sprob = CLUSTER_PROB_ALONE, 0.0
    elif method == "syndrome":
        use_syndrome = True
        cprob, sprob = 0.0, SYNDROME_PROB_ALONE
    elif method == "combined":
        use_syndrome = True
        cprob, sprob = CLUSTER_PROB_COMB, SYNDROME_PROB_COMB
    else:
        raise ValueError(method)

    for t in range(N_TRIALS):
        np.random.seed(base_seed + t)
        init = np.random.uniform(-1, 1, model.num_variables)
        t0 = time.time()
        if use_syndrome:
            solver = SAClusterSyndromeSolver()
            s, _, _, _ = solver.solve(
                model, init, num_iterations=NUM_ITERS,
                initial_temp=T_INIT, cooling_rate=COOLING_RATE,
                H=H, n_code_bits=N_CODE,
                cluster_pairs=pairs, cluster_move_prob=cprob,
                syndrome_fix_prob=sprob,
                seed=base_seed + t,
            )
        else:
            solver = SAClusterFastSolver()
            s, _, _, _ = solver.solve(
                model, init, num_iterations=NUM_ITERS,
                initial_temp=T_INIT, cooling_rate=COOLING_RATE,
                cluster_pairs=None, cluster_move_prob=0.0,
                seed=base_seed + t,
            )
        wts[t]  = time.time() - t0
        bers[t] = compute_ber(s, codeword)
    return bers, wts


def run_bp(H, r, codeword, snr_db, maxiter=BP_MAXITER):
    """Returns (ber, wall_time)."""
    t0 = time.time()
    try:
        decoded = decode(H, r, snr_db, maxiter=maxiter)
    except Exception:
        return 1.0, time.time() - t0
    runtime = time.time() - t0
    ber = float(np.mean(decoded[: len(codeword)].astype(int) != codeword.astype(int)))
    return ber, runtime


def compute_tts(p_s, t, p_target=P_TARGET):
    """Rønnow TTS: t * ln(1 - p_target) / ln(1 - p_s). inf if p_s ≤ 0."""
    if p_s <= 0.0:
        return float("inf")
    if p_s >= 1.0:
        return float(t)
    return float(t * np.log(1.0 - p_target) / np.log(1.0 - p_s))


# ─────────────────────────────────────────────
#  Storage + resume
# ─────────────────────────────────────────────
sa_shape = (len(SA_METHODS), len(SNR_LIST), N_INSTANCES, N_TRIALS)
bp_shape = (len(SNR_LIST), N_INSTANCES)
sa_ber       = np.full(sa_shape, np.nan, dtype=np.float32)
sa_wall_time = np.full(sa_shape, np.nan, dtype=np.float32)
bp_ber       = np.full(bp_shape, np.nan, dtype=np.float32)
bp_wall_time = np.full(bp_shape, np.nan, dtype=np.float32)
instance_seeds = -np.ones(bp_shape, dtype=np.int32)
done           = np.zeros(bp_shape, dtype=bool)
search_done    = np.zeros(len(SNR_LIST), dtype=bool)

if os.path.exists(OUT_NPZ):
    print(f"Found checkpoint {OUT_NPZ}; trying to resume.")
    try:
        d = np.load(OUT_NPZ)
        ok = (
            len(d["snr_list"]) == len(SNR_LIST)
            and np.allclose(d["snr_list"], SNR_LIST)
            and int(d["n_instances"]) == N_INSTANCES
            and int(d["n_trials"]) == N_TRIALS
            and int(d["num_iters"]) == NUM_ITERS
        )
        if ok:
            sa_ber         = d["sa_ber"]
            bp_ber         = d["bp_ber"]
            # Backward-compat: older checkpoints may lack wall_time arrays.
            if "sa_wall_time" in d.files:
                sa_wall_time = d["sa_wall_time"]
            if "bp_wall_time" in d.files:
                bp_wall_time = d["bp_wall_time"]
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
        num_iters=NUM_ITERS,
        methods=np.array(METHODS),
        sa_methods=np.array(SA_METHODS),
        pool=POOL,
        n_instances=N_INSTANCES,
        n_trials=N_TRIALS,
        n_code=N_CODE,
        p_target=P_TARGET,
        done=done,
        search_done=search_done,
        sa_ber=sa_ber,
        sa_wall_time=sa_wall_time,
        bp_ber=bp_ber,
        bp_wall_time=bp_wall_time,
        instance_seeds=instance_seeds,
    )


# ─────────────────────────────────────────────
#  Phase 0: build instance pool
# ─────────────────────────────────────────────
if POOL == "random":
    # Just use seeds 1..N_INSTANCES, deterministically.
    for si in range(len(SNR_LIST)):
        if not search_done[si]:
            for i in range(N_INSTANCES):
                instance_seeds[si, i] = i + 1
            search_done[si] = True
    save_checkpoint()
else:
    # BP-hard: search for BP failures per SNR.
    print(f"Phase 0: finding up to {N_INSTANCES} BP-failure instances per SNR "
          f"(max {MAX_SEED_SEARCH:,} seeds/SNR)…")
    for si, snr in enumerate(SNR_LIST):
        if search_done[si]:
            print(f"  SNR={snr:.2f}: already searched "
                  f"({(instance_seeds[si] >= 0).sum()} failures kept)")
            continue
        found = 0
        t_search = time.time()
        for seed in range(1, MAX_SEED_SEARCH + 1):
            H, r, cw = make_instance(snr, seed=seed)
            ber_bp, rt_bp = run_bp(H, r, cw, snr_db=snr)
            if ber_bp > 0.0:        # BP failure
                instance_seeds[si, found] = seed
                bp_ber[si, found]         = ber_bp
                bp_wall_time[si, found]   = rt_bp
                found += 1
                if found >= N_INSTANCES:
                    break
            # Progress prints + intermediate checkpoint
            if seed % 50_000 == 0:
                rate = found / seed
                elapsed = time.time() - t_search
                print(f"    [SNR={snr:.1f}] searched {seed:,}, found "
                      f"{found}/{N_INSTANCES} ({rate*100:.2f}% fail rate), "
                      f"elapsed {elapsed/60:.1f} min")
                save_checkpoint()
        elapsed = time.time() - t_search
        print(f"  SNR={snr:.2f}: kept {found} BP failures from "
              f"{seed:,} seeds searched ({elapsed/60:.1f} min)")
        search_done[si] = True
        save_checkpoint()


# ─────────────────────────────────────────────
#  Warm up JITs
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


# ─────────────────────────────────────────────
#  Phase 1: run all methods on each instance
# ─────────────────────────────────────────────
total_pairs = len(SNR_LIST) * N_INSTANCES
print(f"\nn={N_CODE}, pool={POOL}: {len(SNR_LIST)} SNRs × {N_INSTANCES} instances × "
      f"{N_TRIALS} trials × {len(SA_METHODS)} SA methods + BP, NUM_ITERS={NUM_ITERS:,}")
print(f"  Tasks: {total_pairs} (SNR, instance) pairs; remaining: {total_pairs - int(done.sum())}")

t_start = time.time()
pbar = tqdm(total=total_pairs, initial=int(done.sum()),
            desc=f"{POOL} n={N_CODE}", unit="pair")

for si, snr in enumerate(SNR_LIST):
    for i in range(N_INSTANCES):
        if done[si, i]:
            continue
        seed_used = int(instance_seeds[si, i])
        if seed_used < 0:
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
            bers, wts = run_sa(method, model, H, cw, pairs, INIT_SEED)
            sa_ber      [mi, si, i] = bers
            sa_wall_time[mi, si, i] = wts

        # BP (always recompute for random pool; bphard pool stores from phase 0)
        if POOL == "random":
            ber_bp, rt_bp = run_bp(H, r, cw, snr_db=snr)
            bp_ber      [si, i] = ber_bp
            bp_wall_time[si, i] = rt_bp

        done[si, i] = True
        save_checkpoint()

        post = {"SNR": snr,
                "BP_BER": f"{np.nanmean(bp_ber[si, :i+1]):.4f}"}
        for mi, m in enumerate(SA_METHODS):
            post[f"BER_{m[0]}"] = f"{np.nanmean(sa_ber[mi, si, :i+1]):.4f}"
        pbar.set_postfix(post)
        pbar.update(1)

pbar.close()
print(f"\nTotal wall time: {(time.time() - t_start) / 3600:.2f} h")


# ─────────────────────────────────────────────
#  Aggregate + plot
# ─────────────────────────────────────────────
# Two views:
#  (a) mean per-trial BER per (SNR, method): the BER you get on one random run
#  (b) median min-BER per instance per (SNR, method): best-of-N BER

mean_ber  = {}
min_ber_med = {}
with np.errstate(invalid="ignore", all="ignore"):
    for mi, method in enumerate(SA_METHODS):
        arr = sa_ber[mi]                            # (S, I, T)
        mean_ber[method] = np.nanmean(arr.reshape(arr.shape[0], -1), axis=1)
        min_per_inst = np.nanmin(arr, axis=2)       # (S, I)
        min_ber_med[method] = np.nanmedian(min_per_inst, axis=1)
    mean_ber["bp"]    = np.nanmean(bp_ber, axis=1)
    min_ber_med["bp"] = np.nanmedian(bp_ber, axis=1)

print("\n── Mean per-trial BER ────────────────────────────────────────")
print(f"{'method':>10s}", end="")
for snr in SNR_LIST:
    print(f"  SNR={snr:>3.1f}", end="")
print()
for method in METHODS:
    print(f"{method:>10s}", end="")
    for v in mean_ber[method]:
        print(f"  {v:>7.4f}", end="")
    print()

print("\n── Median best-of-N BER (min over trials per instance) ───────")
print(f"{'method':>10s}", end="")
for snr in SNR_LIST:
    print(f"  SNR={snr:>3.1f}", end="")
print()
for method in METHODS:
    print(f"{method:>10s}", end="")
    for v in min_ber_med[method]:
        print(f"  {v:>7.4f}", end="")
    print()

styles = {
    "plain":    ("k",          "o", "Plain Qu4Fec"),
    "bridge":   ("tab:red",    "s", "+ bridge vars"),
    "cluster":  ("tab:blue",   "^", "+ cluster moves"),
    "syndrome": ("tab:green",  "v", "+ syndrome-fix"),
    "combined": ("tab:purple", "D", "+ cluster + syndrome (combined)"),
    "bp":       ("tab:orange", "x", "Classical BP"),
}

floor = 1e-4
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

for method in METHODS:
    color, marker, label = styles[method]
    axes[0].semilogy(SNR_LIST, np.maximum(mean_ber[method], floor),
                     color=color, marker=marker, linewidth=2,
                     markersize=8, label=label)
axes[0].set_xlabel("SNR (dB)", fontsize=13)
axes[0].set_ylabel("Mean per-trial BER", fontsize=13)
axes[0].set_title(f"Mean BER (per trial) — pool = {POOL}", fontsize=12)
axes[0].legend(fontsize=9, loc="best")
axes[0].grid(True, which="both", alpha=0.3)

for method in METHODS:
    color, marker, label = styles[method]
    axes[1].semilogy(SNR_LIST, np.maximum(min_ber_med[method], floor),
                     color=color, marker=marker, linewidth=2,
                     markersize=8, label=label)
axes[1].set_xlabel("SNR (dB)", fontsize=13)
axes[1].set_ylabel(f"Median best-of-{N_TRIALS} BER", fontsize=13)
axes[1].set_title(f"Best-of-{N_TRIALS} BER (median over instances)", fontsize=12)
axes[1].legend(fontsize=9, loc="best")
axes[1].grid(True, which="both", alpha=0.3)

fig.suptitle(
    f"BER comparison — pool = {POOL}, n={N_CODE}, dv={DV}, dc={DC}, "
    f"{N_INSTANCES} instances × {N_TRIALS} trials, NUM_ITERS={NUM_ITERS//1000}K",
    fontsize=11,
)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
print(f"\nFigure saved → {OUT_PNG}")


# ─────────────────────────────────────────────
#  TTS plot — single panel
# ─────────────────────────────────────────────
# For SA methods: per-instance p_s = mean over trials of (BER == 0), t_avg = mean wall_time.
#                TTS_per_inst = t_avg * ln(1 − p_target) / ln(1 − p_s); inf if p_s = 0.
# For BP:        per-instance TTS = wall_time if BER == 0 else inf.
# Aggregate: median over instances (ignoring inf).
def median_tts(per_inst):
    out = np.full(len(SNR_LIST), np.inf)
    for si in range(len(SNR_LIST)):
        vals = per_inst[si][np.isfinite(per_inst[si])]
        if vals.size > 0:
            out[si] = float(np.median(vals))
    return out


tts_per_inst_by_method = {}
with np.errstate(invalid="ignore", divide="ignore", all="ignore"):
    for mi, method in enumerate(SA_METHODS):
        # arrays of shape (S, I, T)
        succ_T = (sa_ber[mi] == 0.0).astype(np.float64)   # 1 where BER=0
        p_s    = np.nanmean(succ_T, axis=-1)              # (S, I)
        t_avg  = np.nanmean(sa_wall_time[mi], axis=-1)    # (S, I)
        tts = np.where(
            (p_s > 0.0) & (p_s < 1.0),
            t_avg * np.log(1.0 - P_TARGET) / np.log(1.0 - p_s),
            np.where(p_s >= 1.0, t_avg, np.inf),
        )
        # Mark instances we never ran (all NaN BER) as inf so they don't bias.
        all_nan = np.all(np.isnan(sa_ber[mi]), axis=-1)
        tts[all_nan] = np.inf
        tts_per_inst_by_method[method] = tts

    # BP: success ⇔ BER == 0
    bp_succ = (bp_ber == 0.0)
    bp_tts = np.where(bp_succ, bp_wall_time, np.inf)
    bp_tts[np.isnan(bp_ber)] = np.inf
    tts_per_inst_by_method["bp"] = bp_tts


tts_median = {m: median_tts(tts_per_inst_by_method[m]) for m in METHODS}

print("\n── Median TTS (p_target = {0:.2f}) ───────────────────────────".format(P_TARGET))
print(f"{'method':>10s}", end="")
for snr in SNR_LIST:
    print(f"  SNR={snr:>5.1f}", end="")
print()
for method in METHODS:
    print(f"{method:>10s}", end="")
    for v in tts_median[method]:
        s = f"{v:.3f}s" if np.isfinite(v) else "∞"
        print(f"  {s:>9s}", end="")
    print()


fig2, ax2 = plt.subplots(figsize=(9, 5.5))
for method in METHODS:
    color, marker, label = styles[method]
    vals = tts_median[method]
    finite = np.isfinite(vals)
    ax2.plot(np.array(SNR_LIST)[finite], vals[finite],
             color=color, marker=marker, linewidth=2, markersize=8, label=label)
ax2.set_yscale("log")
ax2.set_xlabel("SNR (dB)", fontsize=13)
ax2.set_ylabel(f"Median TTS (s, p_target={int(P_TARGET*100)}%)", fontsize=13)
ax2.set_title(
    f"TTS comparison — pool = {POOL}, n={N_CODE}, dv={DV}, dc={DC}, "
    f"{N_INSTANCES} instances × {N_TRIALS} trials, NUM_ITERS={NUM_ITERS//1000}K",
    fontsize=11,
)
ax2.legend(fontsize=10, loc="best")
ax2.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_TTS_PNG, dpi=150)
print(f"Figure saved → {OUT_TTS_PNG}")
print(f"Raw data → {OUT_NPZ}")
