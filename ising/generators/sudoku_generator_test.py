import numpy as np

from Sudoku import build_sudoku_qubo, clamp_sudoku_qubo, flatten_cell_index, get_remain_and_T


def test_qubo_construction():
    lam, reward = 3.0, 1.0
    Q = build_sudoku_qubo(lam, reward)
    assert Q.shape == (729, 729) # the size of Q should be 729x729
    assert np.allclose(Q, Q.T, atol=1e-12) # Q should be symmetry
    assert np.allclose(np.diag(Q), -reward) # diagonal should equal -1
    print("Q matrix construction test passed")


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
    T, remain = get_remain_and_T(Q, clues)
    m = len(remain)

    # random x' in {0,1}^m; pad with trailing 1 to form x''; lift to x = T x''
    rng = np.random.default_rng(0)
    xp = rng.integers(0, 2, size=m, dtype=int).astype(float)
    xpp = np.concatenate([xp, np.array([1.0])])  # x'' (last entry fixed 1)
    x = T @ xpp

    E_full = float(x @ (Q @ x))
    E_red  = float(xp @ (Qp @ xp) + c)
    assert abs(E_full - E_red) < 1e-8, (E_full, E_red)
    print("energy preservation after clamping test passed")


def test_size_reduction_counts(): # TODO: improve this test
    lam, reward = 3.0, -1.0
    Q = build_sudoku_qubo(lam, reward)

    # tiny set of clues
    clues = [(1, 9, 2), (2, 5, 9), (2, 8, 4)]

    # compute reduction
    Qp, constant_offset = clamp_sudoku_qubo(Q, clues)
    m = Qp.shape[0]

    # compute fixed counts directly to verify m = 729 - |I0| - |I1|
    fixed_one = set()
    fixed_zero = set()
    for (i, j, k) in clues:
        fixed_one.add(flatten_cell_index(i, j, k))
        for kk in range(1, 10):
            if kk != k:
                fixed_zero.add(flatten_cell_index(i, j, kk))
        for ii in range(1, 10):
            if ii != i:
                fixed_zero.add(flatten_cell_index(ii, j, k))
        for jj in range(1, 10):
            if jj != j:
                fixed_zero.add(flatten_cell_index(i, jj, k))
        bi = ((i - 1) // 3) * 3 + 1
        bj = ((j - 1) // 3) * 3 + 1
        for di in range(3):
            for dj in range(3):
                ii, jj = bi + di, bj + dj
                if (ii, jj) != (i, j):
                    fixed_zero.add(flatten_cell_index(ii, jj, k))
        print(f"After clue {(i,j,k)}: fixed to 1 count: {len(fixed_one)}, fixed to 0 count: {len(fixed_zero)}")
    fixed = fixed_one | fixed_zero
    expected_m = 729 - len(fixed)
    print("fixed to 1 count:", len(fixed_one))
    print("fixed to 0 count:", len(fixed_zero))
    print("total fixed count:", len(fixed))
    assert m == expected_m
    print("reduction count test passed")


if __name__ == "__main__":
    test_qubo_construction()
    test_clamping_energy_preservation()
    test_size_reduction_counts()