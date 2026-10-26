"""Multi-pair extension of SAClusterFast.

Same algorithm as :class:`SAClusterFastSolver` but each cluster move flips
``cluster_size`` pairs simultaneously (i.e., 2·cluster_size code bits per
move, modulo overlap). The aim is to cross deeper parity barriers in a
single move.

For ``cluster_size == 1`` the algorithm is identical to SAClusterFast.

Multi-flip ΔE on a unique site set S = {i₁, …, i_m}:

    ΔE = 2 Σ_{i ∈ S} σ_i f_i  −  4 Σ_{i<j ∈ S} σ_i σ_j M_ij

(derivation: σ' − σ = −2 Σ_{i ∈ S} σ_i e_i; the σᵀMσ change yields the
cross term, h ⋅ (σ' − σ) gives the linear term, both combined and signs
worked out using E = −½ σᵀ M σ − h^T σ + c. See `parallel_tempering_solver.md`
for the m = 1, 2 derivations.)

For the proposal, ``cluster_size`` pair indices are sampled with
replacement and the union of their sites is the flip set. If any pair
shares a bit with a previously-sampled pair we *skip* the proposal (count
as a no-op); this keeps the proposal symmetric without bookkeeping the
varying flip-set sizes.
"""

import time
import pathlib
import numpy as np
from numba import njit

from ising.solvers.base import SolverBase
from ising.stages.model.ising import IsingModel
from ising.utils.numpy import triu_to_symm


@njit(cache=True, fastmath=True)
def _sa_cluster_multi_kernel(
    s, local_field, energy_init,
    J_sym,
    num_iterations, initial_temp, cooling_rate,
    cluster_pairs, cluster_move_prob, cluster_size,
    seed,
):
    np.random.seed(seed)
    N = s.shape[0]
    n_pairs = cluster_pairs.shape[0]
    use_cluster = (n_pairs > 0) and (cluster_move_prob > 0.0) and (cluster_size >= 1)

    energy = float(energy_init)
    best_energy = energy
    best_state = np.empty_like(s)
    for k in range(N):
        best_state[k] = s[k]

    max_sites = 2 * cluster_size
    sites_buf = np.empty(max_sites, dtype=np.int64)
    sigma_buf = np.empty(max_sites, dtype=np.float32)

    n_single_att = 0
    n_single_acc = 0
    n_cluster_att = 0
    n_cluster_acc = 0
    n_cluster_skip = 0

    T = initial_temp
    for _ in range(num_iterations):
        if use_cluster and np.random.random() < cluster_move_prob:
            # Sample cluster_size pairs and collect unique sites.
            n_sites = 0
            duplicate = False
            for p in range(cluster_size):
                idx = np.random.randint(0, n_pairs)
                i = cluster_pairs[idx, 0]
                j = cluster_pairs[idx, 1]
                already_i = False
                already_j = False
                for q in range(n_sites):
                    if sites_buf[q] == i:
                        already_i = True
                    if sites_buf[q] == j:
                        already_j = True
                if already_i or already_j or (i == j):
                    duplicate = True
                    break
                sites_buf[n_sites] = i
                n_sites += 1
                sites_buf[n_sites] = j
                n_sites += 1

            n_cluster_att += 1
            if duplicate:
                n_cluster_skip += 1
            else:
                # Snapshot current sigma values on flip sites.
                for q in range(n_sites):
                    sigma_buf[q] = s[sites_buf[q]]

                # ΔE = 2 Σ σ_i f_i − 4 Σ_{i<j} σ_i σ_j M_ij
                delta = 0.0
                for q in range(n_sites):
                    delta += 2.0 * sigma_buf[q] * local_field[sites_buf[q]]
                for q in range(n_sites):
                    for r in range(q + 1, n_sites):
                        delta -= (4.0 * sigma_buf[q] * sigma_buf[r]
                                  * J_sym[sites_buf[q], sites_buf[r]])

                accept = (delta < 0.0) or (np.random.random() < np.exp(-delta / T))
                if accept:
                    n_cluster_acc += 1
                    # Flip all sites.
                    for q in range(n_sites):
                        s[sites_buf[q]] = -sigma_buf[q]
                    energy += delta
                    # f_k ← f_k − 2 Σ σ_i_pre J_sym[i, k]
                    for k in range(N):
                        upd = 0.0
                        for q in range(n_sites):
                            upd += sigma_buf[q] * J_sym[sites_buf[q], k]
                        local_field[k] -= 2.0 * upd
                    if energy < best_energy:
                        best_energy = energy
                        for k in range(N):
                            best_state[k] = s[k]
        else:
            # Single-spin flip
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
                if energy < best_energy:
                    best_energy = energy
                    for k in range(N):
                        best_state[k] = s[k]
        T *= cooling_rate

    return (best_state, best_energy,
            n_single_att, n_single_acc,
            n_cluster_att, n_cluster_acc, n_cluster_skip)


class SAClusterMultiSolver(SolverBase):
    """SA with multi-pair cluster moves (each move flips cluster_size pairs)."""

    def __init__(self):
        self.name = "SAClusterMulti"

    def solve(
        self,
        model: IsingModel,
        initial_state: np.ndarray,
        num_iterations: int,
        initial_temp: float,
        cooling_rate: float,
        cluster_pairs: np.ndarray | None = None,
        cluster_move_prob: float = 0.0,
        cluster_size: int = 1,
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

        if (
            cluster_pairs is None
            or len(cluster_pairs) == 0
            or cluster_move_prob <= 0.0
        ):
            cp = np.zeros((0, 2), dtype=np.int64)
            prob = 0.0
        else:
            cp = np.ascontiguousarray(np.asarray(cluster_pairs, dtype=np.int64))
            prob = float(cluster_move_prob)

        start_time = time.time()
        (
            best_state, best_energy,
            n_sa, n_sc, n_ca, n_cc, n_ck,
        ) = _sa_cluster_multi_kernel(
            s, local_field, energy_init,
            J_sym,
            int(num_iterations), float(initial_temp), float(cooling_rate),
            cp, prob, int(cluster_size),
            seed,
        )
        wall_time = time.time() - start_time

        nb_operations = num_iterations * (3 * N + 5)
        self.last_single_accept_rate = (n_sc / n_sa) if n_sa > 0 else 0.0
        self.last_cluster_accept_rate = (n_cc / n_ca) if n_ca > 0 else 0.0
        self.last_cluster_skip_rate = (n_ck / n_ca) if n_ca > 0 else 0.0
        self.last_cluster_size = int(cluster_size)

        return best_state, best_energy, wall_time, nb_operations
