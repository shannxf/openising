"""SA with parity-cluster moves + syndrome-fix moves.

Two kinds of LDPC-aware moves are added to single-spin Metropolis:

1. **Cluster moves** (even-cardinality, parity-preserving): flip both bits
   of a pair that shares a parity check.  Same as SAClusterMulti with
   cluster_size = 1.  Preserves every check's parity, so navigates within
   a fixed syndrome class.

2. **Syndrome-fix moves** (single-bit, parity-changing): pick a *violated*
   parity check (syndrome = 1) and flip one of its code bits.  Changes the
   syndrome of that check (and of the other checks containing the flipped
   bit).  Designed to escape wrong-syndrome basins.

Three move probabilities are tunable:
  * ``cluster_move_prob``  → cluster move proposal probability per step
  * ``syndrome_fix_prob``  → syndrome-fix proposal probability per step
  * remainder            → standard single-spin uniform Metropolis

Detailed balance: the syndrome-fix move's proposal probability depends on
the current syndrome (number of violated checks), so it is *not*
symmetric.  We apply the Metropolis-Hastings correction
  α = min(1, exp(−ΔE/T) · N_viol(σ) / N_viol(σ')).

Syndromes are maintained incrementally so each flip costs O(dv) for the
syndrome update.
"""

import time
import pathlib
import numpy as np
from numba import njit

from ising.solvers.base import SolverBase
from ising.stages.model.ising import IsingModel
from ising.utils.numpy import triu_to_symm


def build_check_bit_tables(H: np.ndarray):
    """Return (check_to_bits, bit_to_checks) index tables.

    check_to_bits[j] : indices of bits in parity check j  (length dc)
    bit_to_checks[i] : indices of checks containing bit i (length dv)
    """
    K, N = H.shape
    dcs = H.sum(axis=1).astype(int)
    dvs = H.sum(axis=0).astype(int)
    dc = int(dcs.max())
    dv = int(dvs.max())
    check_to_bits = -np.ones((K, dc), dtype=np.int64)
    bit_to_checks = -np.ones((N, dv), dtype=np.int64)
    for j in range(K):
        bits = np.where(H[j] != 0)[0]
        check_to_bits[j, : len(bits)] = bits
    for i in range(N):
        checks = np.where(H[:, i] != 0)[0]
        bit_to_checks[i, : len(checks)] = checks
    return check_to_bits, bit_to_checks, dc, dv


@njit(cache=True, fastmath=True)
def _sa_cluster_syndrome_kernel(
    s, local_field, energy_init,
    J_sym,
    check_to_bits, bit_to_checks,
    n_code_bits, dc_max, dv_max,
    num_iterations, initial_temp, cooling_rate,
    cluster_pairs, cluster_move_prob,
    syndrome_fix_prob,
    seed,
):
    np.random.seed(seed)
    N = s.shape[0]
    K = check_to_bits.shape[0]
    n_pairs = cluster_pairs.shape[0]
    use_cluster   = (n_pairs > 0) and (cluster_move_prob > 0.0)
    use_syndrome  = (syndrome_fix_prob > 0.0)

    energy = float(energy_init)
    best_energy = energy
    best_state = np.empty_like(s)
    for k in range(N):
        best_state[k] = s[k]

    # Initial syndrome: syndrome[j] = number of q_k=1 (= σ_k=-1) bits in check j, mod 2.
    syndrome = np.zeros(K, dtype=np.int8)
    n_violated = 0
    for j in range(K):
        c = 0
        for idx in range(dc_max):
            bit = check_to_bits[j, idx]
            if bit < 0:
                break
            if s[bit] < 0:
                c += 1
        syndrome[j] = c % 2
        if syndrome[j] == 1:
            n_violated += 1

    n_single_att   = 0
    n_single_acc   = 0
    n_cluster_att  = 0
    n_cluster_acc  = 0
    n_syn_att      = 0
    n_syn_acc      = 0
    n_syn_no_viol  = 0

    T = initial_temp
    for _ in range(num_iterations):
        u = np.random.random()

        do_cluster  = use_cluster   and u < cluster_move_prob
        do_syndrome = (not do_cluster) and use_syndrome \
                       and u < cluster_move_prob + syndrome_fix_prob

        if do_cluster:
            # ─── Cluster move (2-bit, parity-preserving) ───
            idx = np.random.randint(0, n_pairs)
            i = cluster_pairs[idx, 0]
            j = cluster_pairs[idx, 1]
            s_i = s[i]
            s_j = s[j]
            delta = (
                2.0 * s_i * local_field[i]
                + 2.0 * s_j * local_field[j]
                - 4.0 * s_i * s_j * J_sym[i, j]
            )
            n_cluster_att += 1
            if (delta < 0.0) or (np.random.random() < np.exp(-delta / T)):
                n_cluster_acc += 1
                s[i] = -s_i
                s[j] = -s_j
                energy += delta
                for k in range(N):
                    local_field[k] -= 2.0 * (s_i * J_sym[i, k] + s_j * J_sym[j, k])
                # Syndromes: since cluster move is parity-preserving on the
                # shared check, but other checks containing i or j (but not both)
                # do have their syndromes toggled. Update them.
                for idx2 in range(dv_max):
                    ci = bit_to_checks[i, idx2]
                    if ci < 0:
                        break
                    syndrome[ci] ^= 1
                    n_violated += -1 if syndrome[ci] == 0 else 1
                for idx2 in range(dv_max):
                    cj = bit_to_checks[j, idx2]
                    if cj < 0:
                        break
                    syndrome[cj] ^= 1
                    n_violated += -1 if syndrome[cj] == 0 else 1
                if energy < best_energy:
                    best_energy = energy
                    for k in range(N):
                        best_state[k] = s[k]

        elif do_syndrome:
            # ─── Syndrome-fix move (single bit in a violated check) ───
            n_syn_att += 1
            if n_violated == 0:
                n_syn_no_viol += 1
            else:
                # Pick a violated check uniformly (linear scan).
                pick = np.random.randint(0, n_violated)
                chosen_j = -1
                cnt = 0
                for j2 in range(K):
                    if syndrome[j2] == 1:
                        if cnt == pick:
                            chosen_j = j2
                            break
                        cnt += 1
                # Pick a bit in the chosen check (uniform within dc).
                # Need to handle short checks if dc < dc_max.
                dc_j = 0
                for idx2 in range(dc_max):
                    if check_to_bits[chosen_j, idx2] < 0:
                        break
                    dc_j += 1
                bit_pick = np.random.randint(0, dc_j)
                bit = check_to_bits[chosen_j, bit_pick]
                s_b = s[bit]
                delta = 2.0 * s_b * local_field[bit]
                # Compute n_violated AFTER the proposed flip (need to know how
                # many checks containing `bit` will flip).
                n_v_after = n_violated
                for idx2 in range(dv_max):
                    ci = bit_to_checks[bit, idx2]
                    if ci < 0:
                        break
                    if syndrome[ci] == 1:
                        n_v_after -= 1
                    else:
                        n_v_after += 1
                # Metropolis-Hastings: α = exp(−ΔE/T) · N_viol(σ) / N_viol(σ').
                # If n_v_after == 0, the proposal probability for the reverse move
                # is undefined (we'd never propose from a fully-satisfied state).
                # In that case fall back to accept whenever ΔE < 0 only — the chain
                # may not have detailed balance, but for optimization we just want
                # to land at the satisfied state.
                if n_v_after == 0:
                    accept = (delta < 0.0)
                else:
                    log_arg = -delta / T + np.log(float(n_violated)) - np.log(float(n_v_after))
                    accept = (log_arg >= 0.0) or (np.random.random() < np.exp(log_arg))
                if accept:
                    n_syn_acc += 1
                    s[bit] = -s_b
                    energy += delta
                    for k in range(N):
                        local_field[k] -= 2.0 * s_b * J_sym[bit, k]
                    # Update syndromes
                    for idx2 in range(dv_max):
                        ci = bit_to_checks[bit, idx2]
                        if ci < 0:
                            break
                        syndrome[ci] ^= 1
                    n_violated = n_v_after
                    if energy < best_energy:
                        best_energy = energy
                        for k in range(N):
                            best_state[k] = s[k]

        else:
            # ─── Plain single-spin Metropolis ───
            node = np.random.randint(0, N)
            s_i = s[node]
            delta = 2.0 * s_i * local_field[node]
            n_single_att += 1
            if (delta < 0.0) or (np.random.random() < np.exp(-delta / T)):
                n_single_acc += 1
                s[node] = -s_i
                energy += delta
                for k in range(N):
                    local_field[k] -= 2.0 * s_i * J_sym[node, k]
                # Update syndromes only for checks containing node.
                if node < n_code_bits:
                    for idx2 in range(dv_max):
                        ci = bit_to_checks[node, idx2]
                        if ci < 0:
                            break
                        syndrome[ci] ^= 1
                        n_violated += -1 if syndrome[ci] == 0 else 1
                if energy < best_energy:
                    best_energy = energy
                    for k in range(N):
                        best_state[k] = s[k]
        T *= cooling_rate

    return (
        best_state, best_energy,
        n_single_att, n_single_acc,
        n_cluster_att, n_cluster_acc,
        n_syn_att, n_syn_acc, n_syn_no_viol,
    )


class SAClusterSyndromeSolver(SolverBase):
    """SA with cluster moves + syndrome-fix moves + single-spin Metropolis.

    Caller must pass:
      - ``H``: the LDPC parity-check matrix (K × n_code), so we can build
        the check↔bit index tables and maintain syndromes.
      - ``n_code_bits``: number of code bits N_CODE (the leading section of
        the spin vector; ancillaries and bridge spins are not part of
        any parity check).
    """

    def __init__(self):
        self.name = "SAClusterSyndrome"

    def solve(
        self,
        model: IsingModel,
        initial_state: np.ndarray,
        num_iterations: int,
        initial_temp: float,
        cooling_rate: float,
        H: np.ndarray,
        n_code_bits: int,
        cluster_pairs: np.ndarray | None = None,
        cluster_move_prob: float = 0.0,
        syndrome_fix_prob: float = 0.0,
        seed: int | None = None,
        file: pathlib.Path | None = None,
    ) -> tuple[np.ndarray, float, float, int]:
        if seed is None:
            seed = int(time.time() * 1000)
        seed = int(seed) & 0x7FFFFFFF

        N = model.num_variables
        J_sym = np.ascontiguousarray(triu_to_symm(model.J).astype(np.float32))
        h_arr = model.h.astype(np.float32)
        c_const = float(model.c)

        s = np.sign(initial_state).astype(np.float32)
        s[s == 0] = 1.0
        s = np.ascontiguousarray(s)
        local_field = np.ascontiguousarray(
            (s @ J_sym + h_arr).astype(np.float32)
        )
        energy_init = float(-0.5 * s @ (J_sym @ s) - h_arr @ s + c_const)

        check_to_bits, bit_to_checks, dc, dv = build_check_bit_tables(H)

        if (
            cluster_pairs is None
            or len(cluster_pairs) == 0
            or cluster_move_prob <= 0.0
        ):
            cp = np.zeros((0, 2), dtype=np.int64)
            cprob = 0.0
        else:
            cp = np.ascontiguousarray(np.asarray(cluster_pairs, dtype=np.int64))
            cprob = float(cluster_move_prob)

        start_time = time.time()
        (
            best_state, best_energy,
            n_sa, n_sc,
            n_ca, n_cc,
            n_ya, n_yc, n_y_nv,
        ) = _sa_cluster_syndrome_kernel(
            s, local_field, energy_init,
            J_sym,
            check_to_bits, bit_to_checks,
            int(n_code_bits), int(dc), int(dv),
            int(num_iterations), float(initial_temp), float(cooling_rate),
            cp, cprob, float(syndrome_fix_prob),
            seed,
        )
        wall_time = time.time() - start_time

        nb_operations = num_iterations * (3 * N + 5)
        self.last_single_accept_rate  = (n_sc / n_sa) if n_sa > 0 else 0.0
        self.last_cluster_accept_rate = (n_cc / n_ca) if n_ca > 0 else 0.0
        self.last_syn_accept_rate     = (n_yc / n_ya) if n_ya > 0 else 0.0
        self.last_syn_no_violation    = (n_y_nv / n_ya) if n_ya > 0 else 0.0

        return best_state, best_energy, wall_time, nb_operations
