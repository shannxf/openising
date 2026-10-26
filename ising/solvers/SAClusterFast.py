"""Numba-JIT version of :class:`SAClusterSolver`.

Identical algorithm, but the inner Metropolis loop runs in compiled code.
Wall-time speedup is typically 5–15× depending on N and num_iterations,
because Python interpreter overhead and numpy small-array allocation
dominated the per-step cost in the pure-Python implementation. The
compiled loop also cleanly auto-vectorises the local-field update over
the row J_sym[node].

The numerical algorithm — Metropolis acceptance, energy deltas
(ΔE = 2σ_i f_i for single flips, 2σ_i f_i + 2σ_j f_j − 4 σ_i σ_j M_ij
for cluster flips), incremental field updates, geometric cooling — is
identical to :class:`SAClusterSolver`. Note that the legacy
``np.random.seed`` RNG used inside numba is MT19937 (different stream
from numpy's modern ``default_rng``), so trial-by-trial outputs will not
be bit-identical to the pure-Python solver, but their statistics match.
"""

import time
import pathlib
import numpy as np
from numba import njit

from ising.solvers.base import SolverBase
from ising.stages.model.ising import IsingModel
from ising.utils.numpy import triu_to_symm


@njit(cache=True, fastmath=True)
def _sa_cluster_kernel(
    s: np.ndarray,
    local_field: np.ndarray,
    energy_init: float,
    J_sym: np.ndarray,
    num_iterations: int,
    initial_temp: float,
    cooling_rate: float,
    cluster_pairs: np.ndarray,
    cluster_move_prob: float,
    seed: int,
):
    np.random.seed(seed)
    N = s.shape[0]
    n_pairs = cluster_pairs.shape[0]
    use_cluster = (n_pairs > 0) and (cluster_move_prob > 0.0)

    energy = float(energy_init)
    best_energy = energy
    best_state = np.empty_like(s)
    for k in range(N):
        best_state[k] = s[k]

    n_single_att = 0
    n_single_acc = 0
    n_cluster_att = 0
    n_cluster_acc = 0

    T = initial_temp
    for _ in range(num_iterations):
        if use_cluster and np.random.random() < cluster_move_prob:
            # 2-bit cluster move on a pair sharing a parity check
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
            accept = (delta < 0.0) or (np.random.random() < np.exp(-delta / T))
            if accept:
                n_cluster_acc += 1
                s[i] = -s_i
                s[j] = -s_j
                energy += delta
                # f ← f − 2 σ_i J_sym[i] − 2 σ_j J_sym[j]
                for k in range(N):
                    local_field[k] -= 2.0 * (s_i * J_sym[i, k] + s_j * J_sym[j, k])
                if energy < best_energy:
                    best_energy = energy
                    for k in range(N):
                        best_state[k] = s[k]
        else:
            # Single-spin Metropolis flip
            node = np.random.randint(0, N)
            s_i = s[node]
            delta = 2.0 * s_i * local_field[node]
            n_single_att += 1
            accept = (delta < 0.0) or (np.random.random() < np.exp(-delta / T))
            if accept:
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

    return (
        best_state, best_energy,
        n_single_att, n_single_acc,
        n_cluster_att, n_cluster_acc,
    )


class SAClusterFastSolver(SolverBase):
    """Numba-accelerated SA with optional parity-cluster moves.

    Drop-in replacement for :class:`SAClusterSolver` with a much faster
    inner loop. The first call pays a one-time JIT-compilation cost
    (~1–2 s); subsequent calls in the same process reuse the compiled
    code, and ``cache=True`` persists it across processes.
    """

    def __init__(self):
        self.name = "SAClusterFast"

    def solve(
        self,
        model: IsingModel,
        initial_state: np.ndarray,
        num_iterations: int,
        initial_temp: float,
        cooling_rate: float,
        cluster_pairs: np.ndarray | None = None,
        cluster_move_prob: float = 0.0,
        seed: int | None = None,
        file: pathlib.Path | None = None,
    ) -> tuple[np.ndarray, float, float, int]:
        if seed is None:
            seed = int(time.time() * 1000)
        seed = int(seed) & 0x7FFFFFFF      # numba np.random.seed wants signed int32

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
            n_sa, n_sc, n_ca, n_cc,
        ) = _sa_cluster_kernel(
            s, local_field, energy_init,
            J_sym,
            int(num_iterations), float(initial_temp), float(cooling_rate),
            cp, prob,
            seed,
        )
        wall_time = time.time() - start_time

        nb_operations = num_iterations * (3 * N + 5)
        self.last_single_accept_rate = (n_sc / n_sa) if n_sa > 0 else 0.0
        self.last_cluster_accept_rate = (n_cc / n_ca) if n_ca > 0 else 0.0

        return best_state, best_energy, wall_time, nb_operations
