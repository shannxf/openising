import random
import time
import pathlib
import numpy as np

from ising.solvers.base import SolverBase
from ising.stages.model.ising import IsingModel
from ising.utils.numpy import triu_to_symm
from ising.utils.HDF5Logger import HDF5Logger


class SAClusterSolver(SolverBase):
    """Single-chain simulated annealing with incremental energy updates and
    optional 2-bit "parity-cluster" moves.

    Differences vs the existing :class:`SASolver`:
      - maintains the local-field vector ``f = J_sym σ + h`` and updates it
        incrementally on accepted flips, so each move costs O(N) instead
        of the O(N²) full re-evaluation that ``model.evaluate`` does;
      - supports an optional pool of code-bit pairs (``cluster_pairs``).
        At every step, with probability ``cluster_move_prob`` we propose
        a 2-bit cluster flip on a uniformly-sampled pair from that pool;
        otherwise we propose a standard single-spin flip. Both go through
        the same Metropolis acceptance at the current temperature.

    The 2-bit-flip energy delta at sites (i, j) is

        ΔE = 2 σ_i f_i + 2 σ_j f_j − 4 σ_i σ_j M_ij

    where ``M = J_sym``.  The −4 σ_i σ_j M_ij term corrects for the
    direct (i, j) interaction that is otherwise double-counted by
    summing two single-flip estimates.
    """

    def __init__(self):
        self.name = "SACluster"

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
        """Run SA with optional cluster moves.

        Args:
            model: IsingModel.
            initial_state: starting state (sign() applied).
            num_iterations: number of Metropolis steps.
            initial_temp: starting temperature.
            cooling_rate: T_{t+1} = T_t * cooling_rate (geometric).
            cluster_pairs: optional (P, 2) int array of pair indices to use
                for 2-bit cluster moves. If None or empty, cluster moves
                are disabled regardless of cluster_move_prob.
            cluster_move_prob: probability per step of proposing a cluster
                move instead of a single-spin flip. 0.0 reproduces the
                behaviour of :class:`SASolver` (with the speedup from
                incremental field updates).
            seed: RNG seed.
            file: optional HDF5 logging path (only summary metadata logged).

        Returns:
            (best_state, best_energy, wall_time, nb_operations)

        Diagnostics stored on the solver instance after solve():
            last_single_accept_rate, last_cluster_accept_rate.
        """
        if seed is None:
            seed = int(time.time() * 1000)
        rng = np.random.default_rng(seed)
        random.seed(seed + 1)

        N = model.num_variables
        J_sym = triu_to_symm(model.J).astype(np.float32)
        h_arr = model.h.astype(np.float32)
        c_const = float(model.c)

        # Initial state (sign of the supplied init).
        s = np.sign(initial_state).astype(np.float32)
        s[s == 0] = 1.0
        local_field = s @ J_sym + h_arr           # (N,)
        energy = float(-0.5 * s @ (J_sym @ s) - h_arr @ s + c_const)
        best_energy, best_state = energy, s.copy()

        use_cluster = (
            cluster_pairs is not None
            and len(cluster_pairs) > 0
            and cluster_move_prob > 0.0
        )
        if use_cluster:
            cluster_pairs = np.asarray(cluster_pairs, dtype=np.int64)
            n_pairs = len(cluster_pairs)

        n_single_attempts  = 0
        n_single_accepts   = 0
        n_cluster_attempts = 0
        n_cluster_accepts  = 0

        schema = {
            "energy":      np.float32,
            "best_energy": np.float32,
            "T":           np.float32,
        }

        with HDF5Logger(file, schema) as logger:
            if logger.filename is not None:
                self.log_metadata(
                    logger=logger,
                    initial_state=initial_state,
                    model=model,
                    num_iterations=num_iterations,
                    initial_temp=initial_temp,
                    cooling_rate=cooling_rate,
                    cluster_move_prob=cluster_move_prob,
                    n_cluster_pairs=int(len(cluster_pairs)) if use_cluster else 0,
                    seed=seed,
                )

            T = float(initial_temp)
            start_time = time.time()
            for _ in range(num_iterations):
                if use_cluster and rng.random() < cluster_move_prob:
                    # 2-bit cluster move
                    idx = int(rng.integers(0, n_pairs))
                    i, j = int(cluster_pairs[idx, 0]), int(cluster_pairs[idx, 1])
                    s_i, s_j = float(s[i]), float(s[j])
                    delta = (
                        2.0 * s_i * local_field[i]
                        + 2.0 * s_j * local_field[j]
                        - 4.0 * s_i * s_j * float(J_sym[i, j])
                    )
                    accept = (delta < 0) or (rng.random() < np.exp(-delta / T))
                    n_cluster_attempts += 1
                    if accept:
                        n_cluster_accepts += 1
                        s[i] = -s_i
                        s[j] = -s_j
                        energy += delta
                        local_field -= 2.0 * s_i * J_sym[i] + 2.0 * s_j * J_sym[j]
                        if energy < best_energy:
                            best_energy, best_state = energy, s.copy()
                else:
                    # Single-spin flip
                    node = int(rng.integers(0, N))
                    s_i = float(s[node])
                    delta = 2.0 * s_i * float(local_field[node])
                    accept = (delta < 0) or (rng.random() < np.exp(-delta / T))
                    n_single_attempts += 1
                    if accept:
                        n_single_accepts += 1
                        s[node] = -s_i
                        energy += delta
                        local_field -= 2.0 * s_i * J_sym[node]
                        if energy < best_energy:
                            best_energy, best_state = energy, s.copy()

                if logger.filename is not None:
                    logger.log(energy=energy, best_energy=best_energy, T=T)
                T *= cooling_rate

            end_time = time.time()
            nb_operations = num_iterations * (3 * N + 5)

            if logger.filename is not None:
                logger.write_metadata(
                    solution_state=best_state,
                    solution_energy=best_energy,
                    total_operations=nb_operations,
                )

        self.last_single_accept_rate = (
            (n_single_accepts / n_single_attempts) if n_single_attempts > 0 else 0.0
        )
        self.last_cluster_accept_rate = (
            (n_cluster_accepts / n_cluster_attempts) if n_cluster_attempts > 0 else 0.0
        )
        return best_state, best_energy, end_time - start_time, nb_operations
