from typing import Any, List, Tuple, Callable
import numpy as np
from pathlib import Path

from ising.stages import TOP
from ising.stages.stage import Stage, StageCallable
from ising.generators.Sudoku import build_sudoku_qubo, get_remain_and_T_iterative_clamping, get_remain_and_T_single_clamping


class _SudokuEnergyEvaluator:
    """Picklable energy evaluator (module-level class, so it survives
    multiprocessing.Pool serialisation, unlike a local closure)."""
    __slots__ = ("Q_full", "T", "clamp")

    def __init__(self, Q_full: np.ndarray, T: np.ndarray | None, clamp: bool):
        self.Q_full = Q_full
        self.T = T
        self.clamp = clamp

    def __call__(self, state: np.ndarray) -> float:
        # Ising spins in [-1, 1] -> QUBO bits in {0, 1}
        binary_state = (state + 1) // 2
        if self.clamp and self.T is not None:
            xpp = np.concatenate([binary_state, np.array([1.0], dtype=float)])
            x_full = self.T @ xpp
        else:
            x_full = binary_state
        return float(x_full @ self.Q_full @ x_full)


class SudokuEnergyCalcStage(Stage):
    """Provide Sudoku QUBO energy evaluation integrated into the pipeline.

        - Installs an energy_evaluator(state)->float into the kwargs so SimulationStage will record
            and display Sudoku QUBO energies instead of the native Ising Hamiltonian values.
        - For completeness, also mirrors these under ans.sudoku_energies (equal to ans.energies).

        If clamping was used during model construction, reconstruct the full 729-length QUBO variable
        vector x via the T matrix (x = T @ [x', 1]) before evaluating E = x^T Q x.
    """

    def __init__(
        self,
        list_of_callables: list[StageCallable],
        *,
        config: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(list_of_callables, **kwargs)
        self.config = config

    def run(self):
        self.kwargs["config"] = self.config

        # Prepare Q_full and T (if needed) once, and build an energy evaluator closure
        lam = float(getattr(self.config, "sudoku_lam", 3.0))
        reward = float(getattr(self.config, "sudoku_reward", 1.0))
        clamp = bool(getattr(self.config, "sudoku_clamp", True))
        iterative_clamping_enabled = bool(getattr(self.config, "sudoku_iterative_clamping_enabled", True))
        benchmark_path = TOP / self.config.benchmark

        Q_full = build_sudoku_qubo(lam, reward)

        clues: List[Tuple[int, int, int]] = []
        T = None
        if clamp:
            clues = self._parse_sudoku_file(benchmark_path)
            # Build T for clamped reconstruction
            get_remain_and_T_fn = None
            if iterative_clamping_enabled:
                get_remain_and_T_fn = get_remain_and_T_iterative_clamping
            else:
                get_remain_and_T_fn = get_remain_and_T_single_clamping
            T, _ = get_remain_and_T_fn(Q_full, clues)

        # Install the evaluator for downstream SimulationStage.
        # Use a picklable callable class (not a local closure) so the
        # evaluator survives multiprocessing.Pool serialisation.
        self.kwargs["energy_evaluator"] = _SudokuEnergyEvaluator(Q_full, T, clamp)

        sub_stage = self.list_of_callables[0](self.list_of_callables[1:], **self.kwargs)
        for ans, debug_info in sub_stage.run():
            # After SimulationStage, ans.energies already reflect Sudoku energies via energy_evaluator
            # Mirror for explicit API if needed
            try:
                ans.sudoku_energies = ans.energies
            except Exception:
                pass
            yield ans, debug_info

    @staticmethod
    def _parse_sudoku_file(path: Path) -> List[Tuple[int, int, int]]:
        clues: list[tuple[int, int, int]] = []
        with path.open() as f:
            rows: list[list[int]] = []
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                tokens = s.split() if (" " in s) else list(s)
                if len(tokens) != 9:
                    raise ValueError(f"Invalid Sudoku row length in line: {line}")
                rows.append([int(t) for t in tokens])
        if len(rows) != 9:
            raise ValueError(f"Sudoku file must contain 9 rows, got {len(rows)}")
        for i in range(9):
            for j in range(9):
                v = int(rows[i][j])
                if v != 0:
                    if not (1 <= v <= 9):
                        raise ValueError(f"Invalid Sudoku value {v} at ({i+1},{j+1})")
                    clues.append((i + 1, j + 1, v))
        return clues
