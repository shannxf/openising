import random
import time
import pathlib
import numpy as np

from ising.solvers.base import SolverBase
from ising.stages.model.ising import IsingModel
from ising.utils.numpy import triu_to_symm
from ising.utils.HDF5Logger import HDF5Logger


class ParallelTemperingSolver(SolverBase):
    """Parallel Tempering (Replica Exchange) classical Ising solver.

    Maintains `n_replicas` independent chains at temperatures geometrically
    spaced between T_min (coldest) and T_max (hottest). Each iteration:
      (1) every replica proposes one single-spin flip and accepts via Metropolis
          at its own temperature;
      (2) every `swap_interval` iterations, swaps between adjacent (in T)
          replicas are proposed via the standard PT acceptance rule.

    For efficiency we maintain incrementally-updated local fields
        f = J_sym σ + h
    so that ΔE for a single-spin flip at site i is just 2 σ_i f_i (O(1)
    per replica, O(N) field update on accept), instead of the O(N²) full
    energy recomputation `model.evaluate` would do.

    The lowest-energy configuration ever observed across all replicas is
    returned.
    """

    def __init__(self):
        self.name = "PT"

    def solve(
        self,
        model: IsingModel,
        initial_state: np.ndarray,
        num_iterations: int,
        T_min: float,
        T_max: float,
        n_replicas: int = 8,
        swap_interval: int = 100,
        cluster_pairs: np.ndarray | None = None,
        cluster_move_prob: float = 0.0,
        seed: int | None = None,
        file: pathlib.Path | None = None,
    ) -> tuple[np.ndarray, float, float, int]:
        """
        Args:
            model: IsingModel.
            initial_state: starting configuration (sign() applied, so any
                non-zero floats work).
            num_iterations: number of (single-flip-per-replica) sweeps.
            T_min, T_max: coldest and hottest temperatures of the ladder.
            n_replicas: number of replicas in the ladder.
            swap_interval: number of sweeps between swap attempt rounds.
            cluster_pairs: optional (P, 2) int array of code-bit pairs that
                share a parity check. When provided together with
                cluster_move_prob > 0, every step replaces single-spin
                proposals with 2-bit "cluster" flips with probability
                cluster_move_prob. ΔE for a (i,j) cluster flip is
                2σ_i f_i + 2σ_j f_j − 4 σ_i σ_j M_ij.
            cluster_move_prob: probability per step that *all* replicas
                propose cluster moves instead of single-spin moves.
            seed: RNG seed.
            file: HDF5 logging path (currently no per-step logging is recorded).

        Returns:
            (best_state, best_energy, wall_time, nb_operations)

        The solver also stores `last_swap_rate` and `last_cluster_accept_rate`
        on `self` for diagnostics.
        """
        if seed is None:
            seed = int(time.time() * 1000)
        rng = np.random.default_rng(seed)
        random.seed(seed + 1)

        if T_min <= 0 or T_max <= T_min:
            raise ValueError(f"Require 0 < T_min ({T_min}) < T_max ({T_max})")
        if n_replicas < 2:
            raise ValueError(f"n_replicas must be >= 2 (got {n_replicas})")

        N = model.num_variables
        J_sym = triu_to_symm(model.J).astype(np.float32)
        h_arr = model.h.astype(np.float32)
        c_const = float(model.c)

        T = np.geomspace(T_min, T_max, n_replicas).astype(np.float32)
        beta = (1.0 / T).astype(np.float32)

        # Initialize all replicas from the same starting state.
        s0 = np.sign(initial_state).astype(np.float32)
        s0[s0 == 0] = 1.0
        states = np.tile(s0, (n_replicas, 1))                # (K, N)
        local_fields = states @ J_sym + h_arr                # (K, N)
        energies = np.array(
            [-0.5 * states[k] @ (J_sym @ states[k]) - h_arr @ states[k] + c_const
             for k in range(n_replicas)],
            dtype=np.float32,
        )

        best_energy = float(energies.min())
        best_state  = states[int(np.argmin(energies))].copy()

        n_swap_attempts = 0
        n_swap_accepts  = 0
        n_cluster_attempts = 0
        n_cluster_accepts  = 0

        # Cluster-move sanity: ignore if disabled or no pairs supplied.
        use_cluster = (
            cluster_pairs is not None
            and len(cluster_pairs) > 0
            and cluster_move_prob > 0.0
        )
        if use_cluster:
            cluster_pairs = np.asarray(cluster_pairs, dtype=np.int64)
            n_pairs = len(cluster_pairs)

        schema = {
            "best_energy": np.float32,
            "swap_rate":   np.float32,
        }

        with HDF5Logger(file, schema) as logger:
            if logger.filename is not None:
                self.log_metadata(
                    logger=logger,
                    initial_state=initial_state,
                    model=model,
                    num_iterations=num_iterations,
                    T_min=T_min, T_max=T_max,
                    n_replicas=n_replicas,
                    swap_interval=swap_interval,
                    seed=seed,
                )

            start_time = time.time()
            replica_idx = np.arange(n_replicas)

            for step in range(num_iterations):
                do_cluster = use_cluster and (rng.random() < cluster_move_prob)

                if do_cluster:
                    # 1b. Cluster (2-bit) moves, vectorised over replicas.
                    pair_idx = rng.integers(0, n_pairs, size=n_replicas)
                    pairs_k  = cluster_pairs[pair_idx]                # (K, 2)
                    i_arr    = pairs_k[:, 0]
                    j_arr    = pairs_k[:, 1]
                    sigma_i  = states[replica_idx, i_arr]             # (K,)
                    sigma_j  = states[replica_idx, j_arr]             # (K,)
                    M_ij     = J_sym[i_arr, j_arr]                    # (K,)
                    # ΔE = 2σ_i f_i + 2σ_j f_j − 4 σ_i σ_j M_ij
                    delta = (
                        2.0 * sigma_i * local_fields[replica_idx, i_arr]
                        + 2.0 * sigma_j * local_fields[replica_idx, j_arr]
                        - 4.0 * sigma_i * sigma_j * M_ij
                    )

                    arg    = -delta * beta
                    u      = rng.random(n_replicas)
                    accept = (delta < 0) | (u < np.exp(np.minimum(arg, 0.0)))
                    n_cluster_attempts += n_replicas
                    n_cluster_accepts  += int(accept.sum())

                    if accept.any():
                        states[replica_idx[accept], i_arr[accept]] *= -1
                        states[replica_idx[accept], j_arr[accept]] *= -1
                        energies[accept] += delta[accept]
                        # Two field updates (one per flipped site).
                        mask = accept.astype(np.float32)
                        fu_i = (2.0 * sigma_i * mask)[:, None] * J_sym[i_arr]
                        fu_j = (2.0 * sigma_j * mask)[:, None] * J_sym[j_arr]
                        local_fields -= fu_i + fu_j

                        min_idx = int(np.argmin(energies))
                        if energies[min_idx] < best_energy:
                            best_energy = float(energies[min_idx])
                            best_state  = states[min_idx].copy()
                else:
                    # 1a. Single-spin Metropolis per replica (vectorised over K).
                    nodes   = rng.integers(0, N, size=n_replicas)
                    sigma_i = states[replica_idx, nodes]                       # (K,)
                    delta   = 2.0 * sigma_i * local_fields[replica_idx, nodes] # (K,)

                    # Acceptance: delta < 0  →  always accept; else u < exp(-Δ·β).
                    # Clip arg ≤ 0 so float32 exp doesn't overflow on already-accepted moves.
                    arg    = -delta * beta
                    u      = rng.random(n_replicas)
                    accept = (delta < 0) | (u < np.exp(np.minimum(arg, 0.0)))

                    if accept.any():
                        # Flip σ at chosen nodes (only for accepted replicas).
                        states[replica_idx[accept], nodes[accept]] *= -1
                        energies[accept] += delta[accept]
                        # Field update: f_k ← f_k − 2 σ_i J_sym[node_k] (only accepted).
                        fu = (2.0 * sigma_i * accept.astype(np.float32))[:, None] * J_sym[nodes]
                        local_fields -= fu

                        # Track running best across all replicas.
                        min_idx = int(np.argmin(energies))
                        if energies[min_idx] < best_energy:
                            best_energy = float(energies[min_idx])
                            best_state  = states[min_idx].copy()

                # 2. Periodic replica-exchange swap attempts.
                if step > 0 and step % swap_interval == 0:
                    # Even-odd alternating swap rounds: independent within each round.
                    for parity in (0, 1):
                        for k in range(parity, n_replicas - 1, 2):
                            n_swap_attempts += 1
                            log_p = (beta[k] - beta[k+1]) * (energies[k] - energies[k+1])
                            if log_p >= 0 or rng.random() < np.exp(log_p):
                                states[[k, k+1]]       = states[[k+1, k]]
                                local_fields[[k, k+1]] = local_fields[[k+1, k]]
                                energies[k], energies[k+1] = energies[k+1], energies[k]
                                n_swap_accepts += 1

                if logger.filename is not None:
                    swap_rate = (n_swap_accepts / n_swap_attempts) if n_swap_attempts > 0 else 0.0
                    logger.log(best_energy=best_energy, swap_rate=swap_rate)

            end_time = time.time()
            # Rough operation count: per step we do K flip-proposals (each O(1) energy
            # delta) plus an O(N) field update for each accepted replica.
            nb_operations = num_iterations * n_replicas * (3 * N + 5)

            if logger.filename is not None:
                logger.write_metadata(
                    solution_state=best_state,
                    solution_energy=best_energy,
                    total_operations=nb_operations,
                    swap_acceptance=(n_swap_accepts / n_swap_attempts) if n_swap_attempts > 0 else 0.0,
                )

        self.last_swap_rate = (n_swap_accepts / n_swap_attempts) if n_swap_attempts > 0 else 0.0
        self.last_cluster_accept_rate = (
            (n_cluster_accepts / n_cluster_attempts) if n_cluster_attempts > 0 else 0.0
        )
        return best_state, best_energy, end_time - start_time, nb_operations
