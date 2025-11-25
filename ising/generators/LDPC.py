import numpy as np
from dataclasses import dataclass, field

from ising.stages.model.ising import IsingModel

__all__ = ["LDPCGenerator_GM", "LDPCGenerator_PCM"]


@dataclass
class IsingParams:
    """
    Helper class to accumulate Ising parameters before converting to arrays;
    to avoid large sparse arrays during construction, by using dicts
    """
    J: dict[tuple[int, int], float] = field(default_factory=dict)
    h: dict[int, float] = field(default_factory=dict)
    c: float = 0.0

    def add_J(self, i: int, j: int, val: float):
        if i == j or val == 0.0:
            return
        a, b = (i, j) if i < j else (j, i)
        self.J[(a, b)] = self.J.get((a, b), 0.0) + val

    def add_h(self, i: int, val: float):
        self.h[i] = self.h.get(i, 0.0) + val

    def add_c(self, val: float):
        self.c += val

    def J_to_array(self, total_num_vars: int) -> np.ndarray:
        model_J = np.zeros((total_num_vars, total_num_vars), dtype=float)
        for (i, j), val in self.J.items():
            if i >= total_num_vars or j >= total_num_vars:
                raise IndexError(f"J index out of bounds: {(i, j)} >= {total_num_vars}")
            model_J[i, j] += val
        return model_J

    def h_to_array(self, total_num_vars: int) -> np.ndarray:
        model_h = np.zeros(total_num_vars, dtype=float)
        for i, val in self.h.items():
            if i >= total_num_vars:
                raise IndexError(f"h index out of bounds: {i} >= {total_num_vars}")
            model_h[i] += val
        return model_h


def LDPCGenerator_GM(
    G: np.ndarray,                  # shape (N, K), entries in {0,1}
    r: np.ndarray,                  # length N, received signals (codeword bits with noise)
    lambda_pen: float = 0.5,        # penalty weight for product constraints (paper used ~0.5)
    name: str = "LDPC-GM"           # model name
) -> IsingModel:
    """
    Build an IsingModel for LDPC ML decoding using the generator-matrix based formulation
    in the paper "Maximum Likelihood Channel Decoding with Quantum Annealing Machine".

    Variables:
      - Original spins: sigma_i ∈ {+1,-1} for i=0..M-1.
      - Auxiliary "product spins": p_m ∈ {+1,-1}, introduced to replace k-body products via a binary tree of 2->1 products.
      - One extra helper spin per product constraint (we call it a_m) to make the penalty quadratic (paper Eq. (6)).

    Args:
        G: (N,M) binary generator matrix, N is the encoded length, M is the message length
        r: length-N real vector (BPSK soft information; scale is tunable)
        lambda_pen: weight on product-constraint penalty (the lambda in Eq. (7))
        name: model name
    Returns:
        IsingModel(J, h, c, name)
    """
    N, M = G.shape
    # Spin index: 0..M-1 are the code spins sigma_i
    current_row_p_var_start_idx = M  # start position of allocating auxiliaries
    params = IsingParams()

    for i in range(N):
        M_i_indices = [j for j in range(M) if G[i, j] == 1]
        M_i = len(M_i_indices)
        if M_i == 0:
            continue  # no constraint needed
        elif M_i == 1: # directly use the original variable, no product / helper variable added
            params.add_h(M_i_indices[0], (- r[i] * 0.5)) # only the ML term
        elif M_i == 2: # still use the original variables, no need to add product / helper variables
            params.add_J(M_i_indices[0], M_i_indices[1], (- r[i] * 0.5)) # only the ML term
        else:
            for m in range(1, M_i): # add the product constraint terms for code bit i
                pm_prev = M_i_indices[0] if m == 1 else current_row_p_var_start_idx +  (m - 2)
                pm = current_row_p_var_start_idx + (m - 1)
                im = M_i_indices[m]
                am = current_row_p_var_start_idx + (M_i - 1) + (m - 1)
                add_product_constraint(params=params, pm=pm, pm_prev=pm_prev, im=im, am=am, lambda_pen=lambda_pen)
            p_Mi = current_row_p_var_start_idx + M_i - 2
            params.add_h(p_Mi, (- r[i] * 0.5))  # add the ML term
            current_row_p_var_start_idx += 2 * (M_i - 1) # (M_i - 1) product spins + (M_i - 1) helper spins
    
    # convert the dicts to arrays
    total_num_vars = current_row_p_var_start_idx
    model_J = params.J_to_array(total_num_vars)
    model_h = params.h_to_array(total_num_vars)
    model_c = params.c

    return IsingModel(J=model_J, h=model_h, c=model_c, name=name)


def LDPCGenerator_PCM(
    H: np.ndarray,                  # shape (K, N), entries in {0,1}
    r: np.ndarray,                  # length N, received signals (codeword bits with noise)
    lambda_pc: float = 0.3,         # parity-check weight (paper used ~0.3 in experiments)
    lambda_pen: float = 0.5,        # penalty weight for product constraints (paper used ~0.5)
    name: str = "LDPC-PCM"          # model name, PCM = parity-check matrix, there's also GM = generator matrix
):
    """
    Build an IsingModel for LDPC ML decoding using the parity-check based formulation
    in the paper "Maximum Likelihood Channel Decoding with Quantum Annealing Machine".

    Variables:
      - Original spins: sigma_i ∈ {+1,-1} for i=0..N-1.
      - Auxiliary "product spins": p_m ∈ {+1,-1}, introduced to replace k-body products via a binary tree of 2->1 products.
      - One extra helper spin per product constraint (we call it a_m) to make the penalty quadratic (paper Eq. (6)).

    Args:
        H: (K,N) binary parity-check matrix
        r: length-N received signal
        lambda_pc: weight on parity-check term (the lambda in Eq. (9))
        lambda_pen: weight on product-constraint penalty (the lambda in Eq. (7))
        name: model name

    Returns:
        IsingModel(J, h, c, name)
    """
    K, N = H.shape
    # Spin index: 0..N-1 are the code spins sigma_i
    current_row_p_var_start_idx = N  # start position of allocating auxiliaries
    params = IsingParams()

    # add the ML terms
    for i in range(N):
        params.add_h(i, (- r[i] * 0.5))
    
    # add the parity-check constraints and product constraints
    for i in range(K):
        N_k_indices = [j for j in range(N) if H[i, j] == 1]
        N_k = len(N_k_indices)
        if N_k == 0:
            continue  # no constraint needed
        elif N_k == 1:
            # single variable parity-check: add h term, no auxiliary spins needed
            params.add_h(N_k_indices[0], - 0.5 * lambda_pc)
            params.add_c(0.5 * lambda_pc)
        elif N_k == 2:
            # two-variable parity-check: add J term, no auxiliary spins needed
            params.add_J(N_k_indices[0], N_k_indices[1], - 0.5 * lambda_pc)
            params.add_c(0.5 * lambda_pc)
        else:
            for n_k in range(1, N_k): # add the product constraint terms for parity-check k
                pm_prev = N_k_indices[0] if n_k == 1 else current_row_p_var_start_idx +  (n_k - 2)
                pm = current_row_p_var_start_idx + (n_k - 1)
                im = N_k_indices[n_k]
                am = current_row_p_var_start_idx + (N_k - 1) + (n_k - 1)
                add_product_constraint(params=params, pm=pm, pm_prev=pm_prev, im=im, am=am, lambda_pen=lambda_pen)
            p_Nk = current_row_p_var_start_idx + N_k - 2
            # add the parity-check term using the final product spin
            params.add_h(p_Nk, - 0.5 * lambda_pc)
            params.add_c(0.5 * lambda_pc)
            current_row_p_var_start_idx += 2 * (N_k - 1) # (N_k - 1) product spins + (N_k - 1) helper spins
    
    # convert the dicts to arrays
    total_num_vars = current_row_p_var_start_idx
    model_J = params.J_to_array(total_num_vars)
    model_h = params.h_to_array(total_num_vars)
    model_c = params.c
    return IsingModel(J=model_J, h=model_h, c=model_c, name=name)


def add_product_constraint(
    params: IsingParams,
    pm: int,
    pm_prev: int,
    im: int,
    am: int,
    lambda_pen: float
) -> IsingParams:
    """
    Add the product constraint penalty term to the Ising parameters.

    Args:
        params: IsingParams object to mutate in-place
        pm: index of product spin sigma_pm
        pm_prev: index of previous product spin sigma_pm_prev
        im: index of input spin sigma_im
        am: index of auxiliary helper spin sigma_am
        lambda_pen: penalty weight

    Returns:
        A tuple (J_dict, h_dict, c) with J_dict and h_dict mutated in-place and c incremented.
    """
    params.add_h(pm, -0.5 * lambda_pen)
    params.add_h(pm_prev, -0.5 * lambda_pen)
    params.add_h(im, -0.5 * lambda_pen)
    params.add_h(am, lambda_pen)

    params.add_J(pm, pm_prev, 0.5 * lambda_pen)
    params.add_J(pm, im, 0.5 * lambda_pen)
    params.add_J(pm_prev, im, 0.5 * lambda_pen)
    params.add_J(pm, am, - lambda_pen)
    params.add_J(pm_prev, am, - lambda_pen)
    params.add_J(im, am, - lambda_pen)

    params.add_c(2 * lambda_pen)

    return params
