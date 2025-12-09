import numpy as np
import matplotlib.pyplot as plt

from ising.generators.Sudoku import build_sudoku_qubo, get_remain_and_T_single_clamping, get_remain_and_T_iterative_clamping


def complete_solution_state(lam: float, reward: float, solver_solution_state: np.ndarray, clues: list[tuple[int, int, int]], iterative_clamping_enabled: bool = True) -> np.ndarray:
    """
    Given a solution state (length < 729) when clamping is executed, complete it to length 729 by integrating the clamped values.
    Args:
        solver_solution_state: np.ndarray of length m (m < 729) with values -1 or 1
        clues: list of clues, each is (row, col, value), with 1-based indices in 1..9
    Returns:
        np.ndarray of length 729 with values 0 or 1
    """
    Q = build_sudoku_qubo(lam, reward)
    if iterative_clamping_enabled:
        T, _ = get_remain_and_T_iterative_clamping(Q, clues)
    else:
        T, _ = get_remain_and_T_single_clamping(Q, clues)
    binary_state = (solver_solution_state + 1) // 2  # Convert from -1/1 to 0/1
    complete_state = T @ np.concatenate([binary_state, np.array([1.0])])
    return complete_state


def decode_sudoku_state(state: np.ndarray):
    """
    convert QUBO variable state (0/1) of length 729 to a 9x9 grid
    Each cell contains a list of candidate digits (1..9) where the bit is set.
    Args:
        state: np.ndarray of length 729 with values 0 or 1
    Returns:
        list of list of list: grid[i][j] = list of digits (empty list if no bits set)
    """
    grid = [[[] for _ in range(9)] for _ in range(9)]
    for i in range(9):
        for j in range(9):
            var_start_id = i * 81 + j * 9
            bits = state[var_start_id : (var_start_id + 9)]
            candidates = [k + 1 for k in range(9) if bits[k] > 0.5] # collect all digits k where bit k-1 is set
            grid[i][j] = candidates
    return grid


def save_sudoku_plot(grid, outfile: str, title: str = "Sudoku Solution") -> None:
    """
    plot a 9x9 Sudoku grid using matplotlib
    Args:
        grid: list of list of list where grid[i][j] is a list of candidate digits (1..9)
              or a numpy array of shape (9,9) with single integer values (when not clamped)
        outfile: path to save the figure
        title: title of the plot
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_title(title, fontsize=14)
    ax.set_xticks(np.arange(10) - 0.5, minor=True)
    ax.set_yticks(np.arange(10) - 0.5, minor=True)
    ax.grid(which="minor", color="black", linewidth=2)

    # Draw thicker lines for 3x3 blocks
    for k in range(0, 10, 3):
        ax.axhline(k - 0.5, color="black", linewidth=3)
        ax.axvline(k - 0.5, color="black", linewidth=3)

    for i in range(9):
        for j in range(9):
            cell_val = grid[i][j]
            # Handle both list format and integer format
            if isinstance(cell_val, list):
                if len(cell_val) == 1:
                    # Single candidate: large font
                    ax.text(j, i, str(cell_val[0]), va="center", ha="center", fontsize=20, fontweight="bold")
                elif len(cell_val) > 1:
                    # Multiple candidates: smaller font, comma-separated
                    text = ",".join(map(str, cell_val))
                    ax.text(j, i, text, va="center", ha="center", fontsize=10, color="blue")
                # else: empty cell, no text
            elif isinstance(cell_val, (int, np.integer)):
                if cell_val != 0:
                    ax.text(j, i, str(cell_val), va="center", ha="center", fontsize=20, fontweight="bold")

    ax.set_xticks(np.arange(9))
    ax.set_yticks(np.arange(9))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-0.5, 8.5)
    plt.gca().invert_yaxis()
    fig.savefig(outfile, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved {outfile}")


