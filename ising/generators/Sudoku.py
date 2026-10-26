import numpy as np

from ising.stages.model.ising import IsingModel

__all__ = ["SudokuGenerator", "SudokuGeneratorExactCover"]


def SudokuGenerator(
    lam: float = 3.0,
    reward: float = 1.0,
    clues: list[tuple[int, int, int]] | None = None,
    clamp: bool = True,
    name: str = "Sudoku",
    iterative_clamping_enabled: bool = True,
) -> IsingModel:
    """
    build an Ising model for Sudoku puzzle, 729 binary vars z_ijk, with optional clamping using given clues

    Args:
        lam: penalty for conflicts (must dominate the reward, 3.0 is a good default according to the paper)
        reward: reward on each variable
        clues: list of clues, each is (row, col, value), with 1-based indices in 1..9
        clamp: if true, clamp clues (eliminate fixed variables)
        name: name of the Ising model
        iterative_clamping_enabled: if true, use iterative clamping method
    Returns:
        IsingModel instance of the Sudoku puzzle
    """
    Q = build_sudoku_qubo(lam=lam, reward=reward)  # build the full 729x729 QUBO symmetric

    c_offset = 0.0
    Qp = Q
    if clues and clamp:
        Qp, c_offset = clamp_sudoku_qubo(Q, clues, iterative_clamping_enabled)  # constant offset is added to model.c

    if Qp.size == 0 or Qp.shape[0] == 0:
        raise ValueError("All variables are clamped; energy is -81.0 and no free variables remain to solve.")

    Q_for_ising = np.triu(Qp + Qp.T - np.diag(np.diag(Qp)))
    model = IsingModel.from_qubo(Q_for_ising)  # convert to Ising (keep upper triangular only)
    return IsingModel(model.J, model.h, model.c + c_offset, name=name)
    # return IsingModel.from_qubo(np.triu(Q + Q.T - np.diag(np.diag(Q))))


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
        Q[u, v] = lam / 2
        Q[v, u] = lam / 2
   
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


def clamp_sudoku_qubo(Q: np.ndarray, clues: list[tuple[int, int, int]], iterative_clamping_enabled: bool) -> tuple[np.ndarray, float]:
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
    T: np.ndarray
    remain: list[int]
    if iterative_clamping_enabled:
        T, remain = get_remain_and_T_iterative_clamping(Q, clues)
    else:
        T, remain = get_remain_and_T_single_clamping(Q, clues)
    m = len(remain)
   
    # get Q''
    Qpp = T.T @ Q @ T

    # reduce Q'' to Q', using the diagonal trick (exploiting that x''_m+1 = 1)
    c = float(Qpp[m, m])
    Qp = Qpp[:m, :m].copy()
    Qp += np.diag(Qpp[m, :m])
    Qp += np.diag(Qpp[:m, m])
    return Qp, c


def get_remain_and_T_iterative_clamping(Q: np.ndarray, clues: list[tuple[int, int, int]]):
    """
    Worklist-based constraint propagation for Sudoku clamping.

    Each variable z_{i,j,k} participates in exactly four constraint groups
    (cell, row, col, block). Whenever a candidate is forbidden, only those
    four groups are re-checked — implemented with a deduplicated FIFO
    worklist. Total work is O(|V|·D) = O(|V|), where D = 4 is constant,
    versus the previous O(|V|²) scan-everything-on-every-iteration loop.

    Propagation rules (same as before):
      1) cell single  — only one k remains in (i,j) → set z_{i,j,k}=1
      2) row single   — only one j has digit k in row i
      3) col single   — only one i has digit k in col j
      4) block single — only one (i,j) in 3×3 block has digit k

    Returns T of shape (729, m+1) and the list of unfixed variable indices.
    """
    from collections import deque
    n = Q.shape[0]  # 729
    allowed = np.ones((9, 9, 9), dtype=bool)

    queue: deque = deque()
    in_queue: set = set()

    def enqueue(c: tuple) -> None:
        if c not in in_queue:
            queue.append(c); in_queue.add(c)

    def forbid(ii: int, jj: int, kk: int) -> None:
        """Mark allowed[ii,jj,kk]=False and enqueue the 4 affected groups."""
        if not allowed[ii, jj, kk]:
            return
        allowed[ii, jj, kk] = False
        bi, bj = (ii // 3) * 3, (jj // 3) * 3
        enqueue(("cell",  ii, jj))
        enqueue(("row",   ii, kk))
        enqueue(("col",   jj, kk))
        enqueue(("block", bi, bj, kk))

    def assign(i: int, j: int, k: int) -> None:
        """Set z_{i,j,k}=1 (1-based) → forbid every other variable in the
        four groups containing (i,j,k)."""
        ii, jj, kk = i - 1, j - 1, k - 1
        if not allowed[ii, jj, kk]:
            raise ValueError(f"Contradiction at ({i},{j},{k}): already forbidden")
        # cell (i,j): all other digits are forbidden
        for k2 in range(9):
            if k2 != kk:
                forbid(ii, jj, k2)
        # row i: forbid digit k in other columns
        for jj2 in range(9):
            if jj2 != jj:
                forbid(ii, jj2, kk)
        # column j: forbid digit k in other rows
        for ii2 in range(9):
            if ii2 != ii:
                forbid(ii2, jj, kk)
        # 3×3 block: forbid digit k in other cells of the block
        bi, bj = (ii // 3) * 3, (jj // 3) * 3
        for di in range(3):
            for dj in range(3):
                iii, jjj = bi + di, bj + dj
                if (iii, jjj) != (ii, jj):
                    forbid(iii, jjj, kk)

    # initial clamping from clues
    for (i, j, k) in clues:
        assign(i, j, k)

    # propagate to fixpoint via the worklist
    while queue:
        c = queue.popleft(); in_queue.discard(c)
        ctype = c[0]
        if ctype == "cell":
            _, ii, jj = c
            ks = np.where(allowed[ii, jj, :])[0]
            if ks.size == 0:
                raise ValueError(f"Contradiction: cell ({ii+1},{jj+1}) has no candidates")
            if ks.size == 1:
                assign(ii + 1, jj + 1, int(ks[0]) + 1)
        elif ctype == "row":
            _, ii, kk = c
            js = np.where(allowed[ii, :, kk])[0]
            if js.size == 0:
                raise ValueError(f"Contradiction: row {ii+1}, digit {kk+1} has no place")
            if js.size == 1:
                assign(ii + 1, int(js[0]) + 1, kk + 1)
        elif ctype == "col":
            _, jj, kk = c
            is_ = np.where(allowed[:, jj, kk])[0]
            if is_.size == 0:
                raise ValueError(f"Contradiction: column {jj+1}, digit {kk+1} has no place")
            if is_.size == 1:
                assign(int(is_[0]) + 1, jj + 1, kk + 1)
        else:  # "block"
            _, bi, bj, kk = c
            coords = [(bi+di, bj+dj) for di in range(3) for dj in range(3)
                      if allowed[bi+di, bj+dj, kk]]
            if len(coords) == 0:
                raise ValueError(
                    f"Contradiction: block ({bi//3+1},{bj//3+1}), digit {kk+1} has no place"
                )
            if len(coords) == 1:
                iii, jjj = coords[0]
                assign(iii + 1, jjj + 1, kk + 1)

    # build fixed sets
    fixed_one: set[int] = set()
    fixed_zero: set[int] = set()
    for i in range(9):
        for j in range(9):
            ks = np.where(allowed[i, j, :])[0]
            if ks.size == 0:
                raise ValueError(f"Contradiction: cell ({i+1},{j+1}) has no candidates")
            elif ks.size == 1:
                k = int(ks[0])
                fixed_one.add(flatten_cell_index(i + 1, j + 1, k + 1))
                for k2 in range(9):
                    if k2 != k:
                        fixed_zero.add(flatten_cell_index(i + 1, j + 1, k2 + 1))
            else:
                for k2 in range(9):
                    if not allowed[i, j, k2]:
                        fixed_zero.add(flatten_cell_index(i + 1, j + 1, k2 + 1))

    if not fixed_one.isdisjoint(fixed_zero):
        raise ValueError("Contradictory fix sets after propagation")

    fixed = fixed_one | fixed_zero
    if not fixed:
        remain = list(range(n))
        T = np.eye(n)
        return T, remain

    remain: list[int] = [idx for idx in range(n) if idx not in fixed]
    m = len(remain)
    T = np.zeros((n, m + 1))
    kappa = {orig_idx: t for t, orig_idx in enumerate(remain)}
    for i_orig in range(n):
        if i_orig in fixed_zero:
            continue
        elif i_orig in fixed_one:
            T[i_orig, m] = 1.0
        else:
            T[i_orig, kappa[i_orig]] = 1.0
    return T, remain


def SudokuGeneratorExactCover(
    p_empty: float = 1.0,
    p_duplicate: float = 1.0,
    clues: list[tuple[int, int, int]] | None = None,
    clamp: bool = True,
    name: str = "Sudoku",
    iterative_clamping_enabled: bool = True,
) -> IsingModel:
    """
    Build an Ising model for Sudoku using exact-cover (sum-to-one) penalties instead of
    pairwise penalties + flat reward.

    Each constraint group G uses P*(sum_{x in G} x - 1)^2, which expands to:
        -P per variable (diagonal) + 2P per pair (off-diagonal) + P constant (ignored)

    This encodes "exactly one" rather than "at most one + reward", avoiding trivial
    all-zero local minima and giving a cleaner global minimum of 0 for a valid solution.

    Args:
        p_empty: penalty weight for cell constraints (each cell has exactly one digit)
        p_duplicate: penalty weight for row/column/block uniqueness constraints
        clues: list of clues (row, col, value), 1-based indices in 1..9
        clamp: if True, clamp clues (eliminate fixed variables)
        name: name of the Ising model
        iterative_clamping_enabled: if True, use iterative clamping propagation
    Returns:
        IsingModel instance
    """
    Q = build_sudoku_qubo_exact_cover(p_empty=p_empty, p_duplicate=p_duplicate)

    c_offset = 0.0
    Qp = Q
    if clues and clamp:
        Qp, c_offset = clamp_sudoku_qubo(Q, clues, iterative_clamping_enabled)

    if Qp.size == 0 or Qp.shape[0] == 0:
        raise ValueError("All variables are clamped; no free variables remain to solve.")

    Q_for_ising = np.triu(Qp + Qp.T - np.diag(np.diag(Qp)))
    model = IsingModel.from_qubo(Q_for_ising)
    return IsingModel(model.J, model.h, model.c + c_offset, name=name)


def build_sudoku_qubo_exact_cover(p_empty: float, p_duplicate: float) -> np.ndarray:
    """
    Build the 729x729 symmetric QUBO matrix using exact-cover (sum-to-one) penalties.

    For each constraint group G with penalty P, P*(sum x - 1)^2 contributes:
        Q[u, u] -= P          for each u in G
        Q[u, v] += P          for each pair u != v in G  (symmetric; doubled after triu conversion)
    """
    N = 9
    n = N**3  # 729
    Q = np.zeros((n, n))

    def add_group(group: list[int], P: float):
        for u in group:
            Q[u, u] -= P
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                u, v = group[a], group[b]
                Q[u, v] += P
                Q[v, u] += P

    # Cell: exactly one digit per cell (i, j)
    for i in range(1, N + 1):
        for j in range(1, N + 1):
            group = [flatten_cell_index(i, j, k) for k in range(1, N + 1)]
            add_group(group, p_empty)

    # Row: each digit k exactly once per row i
    for i in range(1, N + 1):
        for k in range(1, N + 1):
            group = [flatten_cell_index(i, j, k) for j in range(1, N + 1)]
            add_group(group, p_duplicate)

    # Column: each digit k exactly once per column j
    for j in range(1, N + 1):
        for k in range(1, N + 1):
            group = [flatten_cell_index(i, j, k) for i in range(1, N + 1)]
            add_group(group, p_duplicate)

    # Block: each digit k exactly once per 3x3 block
    for bi in range(3):
        for bj in range(3):
            for k in range(1, N + 1):
                group = [
                    flatten_cell_index(bi * 3 + di + 1, bj * 3 + dj + 1, k)
                    for di in range(3)
                    for dj in range(3)
                ]
                add_group(group, p_duplicate)

    return Q


def get_remain_and_T_single_clamping(Q: np.ndarray, clues: list[tuple[int, int, int]]):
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
        # nothing fixed -> T = identity matrix
        remain = list(range(n))
        T = np.eye(n)
        return T, remain
   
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
