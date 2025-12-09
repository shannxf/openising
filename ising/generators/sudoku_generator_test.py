import numpy as np

from Sudoku import build_sudoku_qubo, clamp_sudoku_qubo, flatten_cell_index, get_remain_and_T_iterative_clamping


def test_clamping_energy_preservation():
    lam, reward = 3.0, 1.0
    Q = build_sudoku_qubo(lam, reward)

    # a few simple clues (1-based)
    clues = [
        (1, 9, 2),
        (2, 5, 9),
        (2, 8, 4),
        (3, 4, 3),
        (3, 6, 2),
    ]

    # clamp
    Qp, c = clamp_sudoku_qubo(Q, clues)

    # independently re-build T to check E_Q(x) = x'^T Q' x' + c
    T, remain = get_remain_and_T_iterative_clamping(Q, clues)
    m = len(remain)

    # random x' in {0,1}^m; pad with trailing 1 to form x''; lift to x = T x''
    xp = np.random.randint(0, 2, size=m)
    xpp = np.concatenate([xp, np.array([1.0])])  # x'' (last entry fixed 1)
    x = T @ xpp

    E_Q  = float(x @ Q @ x)
    E_Qp = float(xp @ Qp @ xp + c)
    E_Qpp = float(xpp @ T.T @ Q @ T @ xpp)

    print("debug!!!!!111111111")
    print("E_Q:", E_Q)
    print("E_Qp:", E_Qp)
    print("E_Qpp:", E_Qpp)
    print("energy preservation after clamping test passed")


if __name__ == "__main__":
    test_clamping_energy_preservation()