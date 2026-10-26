from ising.stages import LOGGER, TOP
from typing import Any
from pathlib import Path

from ising.stages.stage import Stage, StageCallable
from ising.stages.model.ising import IsingModel
from ising.generators.Sudoku import SudokuGenerator, SudokuGeneratorExactCover


class SudokuParserStage(Stage):
    """Stage to parse a Sudoku puzzle and generate an Ising model.

    Expects either:
    - config.benchmark pointing to a text file with 9 lines of 9 digits (0 for empty), or
    - dummy_creator providing a prebuilt ising_model in dummy_dict.
    Optionally supports config.sudoku_lam, config.sudoku_reward and config.sudoku_clamp.
    """

    def __init__(
        self,
        list_of_callables: list[StageCallable],
        *,
        config: Any,
        **kwargs: Any,
    ):
        super().__init__(list_of_callables, **kwargs)
        self.config = config
        self.benchmark_filename = TOP / config.benchmark

    def run(self):
        dummy_creator = getattr(self.config, "dummy_creator", False)
        if dummy_creator:
            dummy_dict = self.kwargs.get("dummy_dict", {})
            ising_model: IsingModel | None = dummy_dict.get("ising_model")
            if ising_model is None:
                LOGGER.warning("Dummy creator enabled but no Sudoku dummy provided; generating empty puzzle model.")
                clues: list[tuple[int, int, int]] = []
                ising_model = self._build_sudoku_ising(clues)
            best_found = None
        else:
            LOGGER.info(f"Parsing Sudoku puzzle: {self.benchmark_filename}")
            clues = self._parse_sudoku_file(self.benchmark_filename)
            ising_model = self._build_sudoku_ising(clues)
            best_found = None  # Unknown optimal energy in general

        self.kwargs["config"] = self.config
        self.kwargs["ising_model"] = ising_model
        self.kwargs["best_found"] = best_found
        sub_stage = self.list_of_callables[0](self.list_of_callables[1:], **self.kwargs)
        yield from sub_stage.run()

    def _build_sudoku_ising(self, clues: list[tuple[int, int, int]]) -> IsingModel:
        clamp = bool(getattr(self.config, "sudoku_clamp", True))
        iterative_clamping_enabled = bool(getattr(self.config, "sudoku_iterative_clamping_enabled", True))
        name = Path(self.benchmark_filename).stem if hasattr(self, "benchmark_filename") else "Sudoku"
        use_exact_cover = bool(getattr(self.config, "sudoku_exact_cover", False))
        if use_exact_cover:
            p_empty = float(getattr(self.config, "sudoku_p_empty", 1.0))
            p_duplicate = float(getattr(self.config, "sudoku_p_duplicate", 1.0))
            return SudokuGeneratorExactCover(
                p_empty=p_empty, p_duplicate=p_duplicate,
                clues=clues, clamp=clamp,
                iterative_clamping_enabled=iterative_clamping_enabled, name=name,
            )
        lam = float(getattr(self.config, "sudoku_lam", 3.0))
        reward = float(getattr(self.config, "sudoku_reward", 1.0))
        return SudokuGenerator(lam=lam, reward=reward, clues=clues, clamp=clamp, iterative_clamping_enabled=iterative_clamping_enabled, name=name)

    @staticmethod
    def _parse_sudoku_file(path: Path) -> list[tuple[int, int, int]]:
        """Read a simple 9x9 grid file with digits 0-9; 0 means empty. Returns 1-based (i,j,k) clues.
        Accepts spaces or no spaces; ignores blank lines and comments starting with '#'.
        """
        clues: list[tuple[int, int, int]] = []
        with path.open() as f:
            rows: list[list[int]] = []
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                # allow either '530070000' or '5 3 0 0 7 0 0 0 0'
                if " " in s:
                    tokens = [t for t in s.split() if t]
                else:
                    tokens = list(s)
                if len(tokens) != 9:
                    raise ValueError(f"Invalid Sudoku row length in line: {line}")
                rows.append([int(t) for t in tokens])
        if len(rows) != 9:
            raise ValueError(f"Sudoku file must contain 9 rows, got {len(rows)}")
        for i in range(9):
            for j in range(9):
                val = int(rows[i][j])
                if val != 0:
                    if not (1 <= val <= 9):
                        raise ValueError(f"Invalid Sudoku value {val} at ({i+1},{j+1})")
                    clues.append((i + 1, j + 1, val))
        return clues
