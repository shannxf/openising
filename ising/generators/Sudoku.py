import numpy as np

from ising.stages.model.ising import IsingModel

__all__ = ["SudokuGenerator"]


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
        # All variables eliminated by clamping; return a zero-sized model carrying the constant offset.
        empty_matrix = np.zeros((0, 0), dtype=np.float32)
        empty_vector = np.zeros((0,), dtype=np.float32)
        return IsingModel(empty_matrix, empty_vector, c_offset, name=name)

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
    Given clues, iteratively apply Sudoku clamping rules until a fixpoint, then build T.

    Rules applied repeatedly:
      1) cell single: if only one k remains in (i,j), set z_ijk=1, others 0
      2) row single: for each row i and digit k, if only one column j is possible, set z_ijk=1
      3) column single: for each column j and digit k, if only one row i is possible, set z_ijk=1
      4) block single: within each 3x3 block and digit k, if only one (i,j) is possible, set z_ijk=1

    Returns T of shape (729, m+1) and remain list of unfixed variable indices.
    """
    n = Q.shape[0]  # 729

    # allowed[i-1, j-1, k-1] indicates whether z_ijk can be 1 (True) or must be 0 (False)
    allowed = np.ones((9, 9, 9), dtype=bool)

    def assign_single(i: int, j: int, k: int) -> bool:
        """
        Force cell (i,j) to value k (1-based); return True if any change happened.
        Input is a clue (i,j,k), 1-based.
        """
        ii, jj, kk = i - 1, j - 1, k - 1
        changed = False
        # in the cell, only k remains
        prev = allowed[ii, jj, :].copy()
        allowed[ii, jj, :] = False
        allowed[ii, jj, kk] = True
        if not np.array_equal(prev, allowed[ii, jj, :]):
            changed = True
        # same row, forbid k in other columns
        for jj2 in range(9):
            if jj2 != jj and allowed[ii, jj2, kk]:
                allowed[ii, jj2, kk] = False
                changed = True
        # same column, forbid k in other rows
        for ii2 in range(9):
            if ii2 != ii and allowed[ii2, jj, kk]:
                allowed[ii2, jj, kk] = False
                changed = True
        # same block, forbid k in other cells
        bi = (ii // 3) * 3
        bj = (jj // 3) * 3
        for di in range(3):
            for dj in range(3):
                iii, jjj = bi + di, bj + dj
                if (iii, jjj) != (ii, jj) and allowed[iii, jjj, kk]:
                    allowed[iii, jjj, kk] = False
                    changed = True
        return changed

    def apply_naked_pairs() -> bool:
        changed = False
        # rows
        for i in range(9):
            cell_cands = []
            for j in range(9):
                ks = np.where(allowed[i, j, :])[0]
                cell_cands.append(frozenset(ks))
            seen = {}
            for j, s in enumerate(cell_cands):
                if len(s) == 2:
                    seen.setdefault(s, []).append(j)
            for candset, js in seen.items():
                if len(js) == 2:
                    # naked pair found
                    for j2 in range(9):
                        if j2 not in js:
                            for k in candset:
                                if allowed[i, j2, k]:
                                    allowed[i, j2, k] = False
                                    changed = True
        # columns
        for j in range(9):
            cell_cands = []
            for i in range(9):
                ks = np.where(allowed[i, j, :])[0]
                cell_cands.append(frozenset(ks))
            seen = {}
            for i, s in enumerate(cell_cands):
                if len(s) == 2:
                    seen.setdefault(s, []).append(i)
            for candset, is_ in seen.items():
                if len(is_) == 2:
                    for i2 in range(9):
                        if i2 not in is_:
                            for k in candset:
                                if allowed[i2, j, k]:
                                    allowed[i2, j, k] = False
                                    changed = True
        # blocks
        for bi in range(0, 9, 3):
            for bj in range(0, 9, 3):
                coords = []
                cell_cands = []
                for di in range(3):
                    for dj in range(3):
                        ii, jj = bi + di, bj + dj
                        coords.append((ii, jj))
                        ks = np.where(allowed[ii, jj, :])[0]
                        cell_cands.append(frozenset(ks))
                seen = {}
                for idx, s in enumerate(cell_cands):
                    if len(s) == 2:
                        seen.setdefault(s, []).append(idx)
                for candset, idxs in seen.items():
                    if len(idxs) == 2:
                        for coord_idx, (ii, jj) in enumerate(coords):
                            if coord_idx not in idxs:
                                for k in candset:
                                    if allowed[ii, jj, k]:
                                        allowed[ii, jj, k] = False
                                        changed = True
        return changed

    def apply_locked_candidates() -> bool:
        changed = False
        # For each block: block -> row/column eliminations (pointing)
        for bi in range(0, 9, 3):
            for bj in range(0, 9, 3):
                # for each digit k
                for k in range(9):
                    coords = []
                    for di in range(3):
                        for dj in range(3):
                            ii, jj = bi + di, bj + dj
                            if allowed[ii, jj, k]:
                                coords.append((ii, jj))
                    if len(coords) <= 1:
                        continue
                    rows = {ii for (ii, jj) in coords}
                    cols = {jj for (ii, jj) in coords}

                    # all candidates for digit k in this block are in one row
                    if len(rows) == 1:
                        (row,) = rows
                        for j2 in range(9):
                            # skip cells inside this block
                            if not (bi <= row < bi+3 and bj <= j2 < bj+3):
                                if allowed[row, j2, k]:
                                    allowed[row, j2, k] = False
                                    changed = True

                    # all candidates for digit k in this block are in one column
                    if len(cols) == 1:
                        (col,) = cols
                        for i2 in range(9):
                            if not (bi <= i2 < bi+3 and bj <= col < bj+3):
                                if allowed[i2, col, k]:
                                    allowed[i2, col, k] = False
                                    changed = True
        # For each row: row -> block eliminations (claiming)
        for i in range(9):
            block_row = (i // 3) * 3
            for k in range(9):
                js = np.where(allowed[i, :, k])[0]
                if js.size <= 1:
                    continue
                block_cols = {j // 3 for j in js}
                if len(block_cols) == 1:
                    block_col = block_cols.pop() * 3
                    for di in range(3):
                        ii = block_row + di
                        if ii == i:
                            continue
                        for dj in range(3):
                            jj = block_col + dj
                            if allowed[ii, jj, k]:
                                allowed[ii, jj, k] = False
                                changed = True
        # For each column: column -> block eliminations (claiming)
        for j in range(9):
            block_col = (j // 3) * 3
            for k in range(9):
                is_ = np.where(allowed[:, j, k])[0]
                if is_.size <= 1:
                    continue
                block_rows = {i // 3 for i in is_}
                if len(block_rows) == 1:
                    block_row = block_rows.pop() * 3
                    for dj in range(3):
                        jj = block_col + dj
                        if jj == j:
                            continue
                        for di in range(3):
                            ii = block_row + di
                            if allowed[ii, jj, k]:
                                allowed[ii, jj, k] = False
                                changed = True
        return changed

    # initial clues clamping
    for (i, j, k) in clues:
        assign_single(i, j, k)

    # Iterative propagation to fixpoint
    while True:
        changed = False

        # 1) Cell singles
        for i in range(9):
            for j in range(9):
                ks = np.where(allowed[i, j, :])[0]
                if ks.size == 0:
                    raise ValueError(f"Contradiction: cell ({i+1},{j+1}) has no candidates")
                if ks.size == 1:
                    changed = changed or assign_single(i + 1, j + 1, ks[0] + 1)

        # 2) Row singles
        for i in range(9):
            for k in range(9):
                js = np.where(allowed[i, :, k])[0]
                if js.size == 0:
                    # no place to put digit in row -> contradiction
                    raise ValueError(f"Contradiction: row {i+1}, digit {k+1} has no place")
                if js.size == 1:
                    changed = changed or assign_single(i + 1, js[0] + 1, k + 1)

        # 3) Column singles
        for j in range(9):
            for k in range(9):
                is_ = np.where(allowed[:, j, k])[0]
                if is_.size == 0:
                    raise ValueError(f"Contradiction: column {j+1}, digit {k+1} has no place")
                if is_.size == 1:
                    changed = changed or assign_single(is_[0] + 1, j + 1, k + 1)

        # 4) Block singles
        for bi in range(0, 9, 3):
            for bj in range(0, 9, 3):
                for k in range(9):
                    coords = []
                    for di in range(3):
                        for dj in range(3):
                            ii, jj = bi + di, bj + dj
                            if allowed[ii, jj, k]:
                                coords.append((ii, jj))
                    if len(coords) == 0:
                        raise ValueError(
                            f"Contradiction: block ({bi//3+1},{bj//3+1}), digit {k+1} has no place"
                        )
                    if len(coords) == 1:
                        ii, jj = coords[0]
                        changed = changed or assign_single(ii + 1, jj + 1, k + 1)
        
        # 5) Naked pairs
        changed = changed or apply_naked_pairs()

        # 6) Locked candidates
        changed = changed or apply_locked_candidates()

        if not changed:
            break

    # Build fixed sets
    fixed_one: set[int] = set()
    fixed_zero: set[int] = set()
    for i in range(9):
        for j in range(9):
            ks = np.where(allowed[i, j, :])[0]
            if ks.size == 0:
                raise ValueError(f"Contradiction: cell ({i+1},{j+1}) has no candidates")
            elif ks.size == 1:
                k = ks[0]
                fixed_one.add(flatten_cell_index(i + 1, j + 1, k + 1))
                # the rest are zero in this cell
                for k2 in range(9):
                    if k2 != k:
                        fixed_zero.add(flatten_cell_index(i + 1, j + 1, k2 + 1))
            else:
                # nothing fixed in this cell; mark all currently forbidden as zeros
                for k2 in range(9):
                    if not allowed[i, j, k2]:
                        fixed_zero.add(flatten_cell_index(i + 1, j + 1, k2 + 1))

    # Sanity check, if there are contradictory variables
    if not fixed_one.isdisjoint(fixed_zero):
        raise ValueError("Contradictory fix sets after propagation")

    # Derive remain indices and T
    fixed = fixed_one | fixed_zero
    if not fixed:
        # nothing fixed -> T = identity matrix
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
