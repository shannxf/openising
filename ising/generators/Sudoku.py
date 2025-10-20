import numpy as np

from ising.stages.model.ising import IsingModel

__all__ = ["Sudoku"]


def SudokuGenerator(
    lam: float = 3.0,
    reward: float = 1.0,
    clues: list[tuple[int, int, int]] | None = None,
    clamp: bool = True,
    name: str = "Sudoku",
) -> IsingModel:
    """
    build an Ising model for Sudoku puzzle, 729 binary vars z_ijk, with optional clamping using given clues

    Args:
        lam: penalty for conflicts (must dominate the reward, 3.0 is a good default according to the paper)
        reward: reward on each variable
        clues: list of clues, each is (row, col, value), with 1-based indices in 1..9
        clamp: if true, clamp clues (eliminate fixed variables)
        name: name of the Ising model
    Returns:
        IsingModel instance of the Sudoku puzzle
    """
    Q = build_sudoku_qubo(lam=lam, reward=reward) # build the full 729x729 QUBO symmetric

    if clues and clamp:
        Q, c_offset = clamp_sudoku_qubo(Q, clues) # the constant offset does not matter anyway in actual optimization or annealing

    Q = np.triu(Q)
    model = IsingModel.from_qubo(Q) # convert to Ising (keep upper triangular only)
    return IsingModel(model.J, model.h, model.c + c_offset, name=name)


def flatten_cell_index(i: int, j: int, k: int) -> int:
    """
    flatten 1-based cell index (i,j,k) to a continuous bit vector in 0..728
    """
    return (i - 1) * 81 + (j - 1) * 9 + (k - 1)


def build_sudoku_qubo(lam: float, reward: float) -> np.ndarray:
    N = 9
    n = N**3 # 729
    Q = np.zeros((n, n))

    # linear reward
    np.fill_diagonal(Q, -reward)

    def add_penalty(u: int, v: int):
        if u == v:
            return
        Q[u, v] = lam
        Q[v, u] = lam
   
    # same number twice in the same row
    for i in range(1, N + 1):
        for k in range(1, N + 1):
            for j1 in range(1, N + 1):
                for j2 in range(j1 + 1, N + 1):
                    u = flatten_cell_index(i, j1, k)
                    v = flatten_cell_index(i, j2, k)
                    add_penalty(u, v)

    # same number twice in the same column
    for j in range(1, N + 1):
        for k in range(1, N + 1):
            for i1 in range(1, N + 1):
                for i2 in range(i1 + 1, N + 1):
                    u = flatten_cell_index(i1, j, k)
                    v = flatten_cell_index(i2, j, k)
                    add_penalty(u, v)

    # same number twice in the same 3x3 block
    for bi in range(3):
        for bj in range(3):
            for k in range(1, N + 1):
                cells = []
                for di in range(3):
                    for dj in range(3):
                        i = bi * 3 + di + 1
                        j = bj * 3 + dj + 1
                        cells.append((i, j))
                for idx1 in range(len(cells)):
                    for idx2 in range(idx1 + 1, len(cells)):
                        i1, j1 = cells[idx1]
                        i2, j2 = cells[idx2]
                        u = flatten_cell_index(i1, j1, k)
                        v = flatten_cell_index(i2, j2, k)
                        add_penalty(u, v)

    # two numbers in the same cell
    for i in range(1, N + 1):
        for j in range(1, N + 1):
            for k1 in range(1, N + 1):
                for k2 in range(k1 + 1, N + 1):
                    u = flatten_cell_index(i, j, k1)
                    v = flatten_cell_index(i, j, k2)
                    add_penalty(u, v)
   
    return Q


def clamp_sudoku_qubo(Q: np.ndarray, clues: list[tuple[int, int, int]]) -> tuple[np.ndarray, float]:
    """
    clamp clues by fixing corresponding variables to 1/0, then algenraically eliminate them

    for each clue (i,j,k):
        z_ijk = 1
        z_ijp = 0 for p != k
        z_qjk = 0 for q != i
        z_iqk = 0 for q != j
        z_pqk = 0 for p,q in the same 3x3 block as (i,j), p != i, q != j

    then eliminate the fixed vairables after determining all:
        find the remaining indices which are not eliminate and therefore build the kappa mapping function,
        then construct the T matrix that re-inserts the implicit bits for x'', Q'' from T and Q,
        returns Q' after reducing Q'' using the x''_m+1 = 1

    Returns:
        reduced Q'
        constant shift c'
    """
    T, remain = get_remain_and_T(Q, clues)
    m = len(remain)
   
    # get Q''
    Qpp = T.T @ Q @ T

    # reduce Q'' to Q', using the diagonal trick (exploiting that x''_m+1 = 1)
    c = float(Qpp[m, m])
    Qp = Qpp[:m, :m].copy()
    Qp += np.diag(Qpp[m, :m])
    Qp += np.diag(Qpp[:m, m])
    Qp = 0.5 * (Qp + Qp.T) # guard symmetric
    print("DEBUG:!! After clamping, QUBO shape:", end=" ")
    print(Qp.shape)
    print("")
    return Qp, c


def get_remain_and_T(Q: np.ndarray, clues: list[tuple[int, int, int]]):
    """
    helper function: given clues, determine the remaining indices and build the T matrix for clamping
    T is size n x (m + 1), where n = 729, m = number of remaining variables after clamping
    """
    n = Q.shape[0] # 729
    fixed_one = set()
    fixed_zero = set()

    # collect fixed variables from the four clamping rules
    for (i, j, k) in clues:
        # clamping rule 1: fix correct value
        fixed_one.add(flatten_cell_index(i, j, k))

        # clamping rule 2: remove the remaining possible values for cell (i, j)
        for kk in range(1, 10):
            if kk != k:
                fixed_zero.add(flatten_cell_index(i, j, kk))

        # clamping rule 3: forbidding the same value in the same row or column
        for ii in range(1, 10):
            if ii != i:
                fixed_zero.add(flatten_cell_index(ii, j, k))
        for jj in range(1, 10):
            if jj != j:
                fixed_zero.add(flatten_cell_index(i, jj, k))

        # clamping rule 4: forbidding the same value in the same block
        bi = ((i - 1) // 3) * 3 + 1
        bj = ((j - 1) // 3) * 3 + 1
        for di in range(3):
            for dj in range(3):
                ii, jj = bi + di, bj + dj
                if (ii, jj) != (i, j):
                    fixed_zero.add(flatten_cell_index(ii, jj, k))
   
    # contradictions? (actually maybe not necessary, just keep this here for debugging)
    if not fixed_one.isdisjoint(fixed_zero):
        raise ValueError("Contradictory clues after clamping (some var forced to both 0 and 1)")
   
    fixed = fixed_one | fixed_zero
    if not fixed:
        return Q, 0
   
    # remaining indices (original -> reduced)
    remain: list[int] = [idx for idx in range(n) if idx not in fixed] # size of remain is m = N - |I0| - |I1|
    m  = len(remain)

    # T, size n x (m + 1)
    T = np.zeros((n, m + 1))
    kappa = {orig_idx : t for t, orig_idx in enumerate(remain)} # build the kappa function

    for i_orig in range(n):
        if i_orig in fixed_zero:
            continue # row of zeros, leave T unchanged
        elif i_orig in fixed_one:
            T[i_orig, m] = 1 # place 1 in the last colomn
        else:
            T[i_orig, kappa[i_orig]] = 1 # map remaining var to its new position
    return T, remain
