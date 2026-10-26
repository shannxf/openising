import numpy as np
from dataclasses import dataclass, field

from ising.stages.model.ising import IsingModel

__all__ = ["LDPCGenerator_GM", "LDPCGenerator_PCM", "LDPCGenerator_Qu4Fec"]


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
            params.add_h(M_i_indices[0], (r[i] * 0.5)) # only the ML term
        elif M_i == 2: # still use the original variables, no need to add product / helper variables
            params.add_J(M_i_indices[0], M_i_indices[1], (r[i] * 0.5)) # only the ML term
        else:
            for m in range(1, M_i): # add the product constraint terms for code bit i
                pm_prev = M_i_indices[0] if m == 1 else current_row_p_var_start_idx +  (m - 2)
                pm = current_row_p_var_start_idx + (m - 1)
                im = M_i_indices[m]
                am = current_row_p_var_start_idx + (M_i - 1) + (m - 1)
                add_product_constraint(params=params, pm=pm, pm_prev=pm_prev, im=im, am=am, lambda_pen=lambda_pen)
            p_Mi = current_row_p_var_start_idx + M_i - 2
            params.add_h(p_Mi, (r[i] * 0.5))  # add the ML term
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
    name: str = "LDPC-PCM",          # model name, PCM = parity-check matrix, there's also GM = generator matrix
    syndrome: np.ndarray = None     # Optional target syndrome vector (length K). If None, assumes all zeros.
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
        syndrome: (K,) array of 0/1. If check i has syndrome[i]=1, it requires odd parity.

    Returns:
        IsingModel(J, h, c, name)
    """
    K, N = H.shape
    # Spin index: 0..N-1 are the code spins sigma_i
    current_row_p_var_start_idx = N  # start position of allocating auxiliaries
    params = IsingParams()

    # add the ML terms
    for i in range(N):
        params.add_h(i, (r[i] * 0.5))
    
    # add the parity-check constraints and product constraints
    for i in range(K):
        # Determine sign based on syndrome
        # Standard (syndrome=0) implies we want to SATISFY the check (product=1 usually?)
        # If syndrome=1, we want the opposite.
        # We achieve this by flipping the sign of the parity-check penalty term.
        s_val = 0 if syndrome is None else syndrome[i]
        pc_sign = 1.0 if s_val == 0 else -1.0

        N_k_indices = [j for j in range(N) if H[i, j] == 1]
        N_k = len(N_k_indices)
        if N_k == 0:
            continue  # no constraint needed
        elif N_k == 1:
            # single variable parity-check: add h term, no auxiliary spins needed
            params.add_h(N_k_indices[0], pc_sign * 0.5 * lambda_pc)
            params.add_c(0.5 * lambda_pc)
        elif N_k == 2:
            # two-variable parity-check: add J term, no auxiliary spins needed
            params.add_J(N_k_indices[0], N_k_indices[1], pc_sign * 0.5 * lambda_pc)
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
            params.add_h(p_Nk, pc_sign * 0.5 * lambda_pc)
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
    
    Implements Equation (6) from the paper:
    H_im = 1/2(pm*pm_prev + pm_prev*im + pm*im) + (am + 1/2)(2am - pm - pm_prev - im)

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
    # Linear terms
    params.add_h(pm, 0.5 * lambda_pen)
    params.add_h(pm_prev, 0.5 * lambda_pen)
    params.add_h(im, 0.5 * lambda_pen)
    params.add_h(am, -1.0 * lambda_pen)

    # Quadratic terms
    # From first term (tangle): +0.5
    params.add_J(pm, pm_prev, -0.5 * lambda_pen)
    params.add_J(pm_prev, im, -0.5 * lambda_pen)
    params.add_J(pm, im, -0.5 * lambda_pen)

    # From second term (helper): -1.0
    params.add_J(am, pm, 1.0 * lambda_pen)
    params.add_J(am, pm_prev, 1.0 * lambda_pen)
    params.add_J(am, im, 1.0 * lambda_pen)
    
    # Constant (2.0 from 2*am^2)
    params.add_c(2.0 * lambda_pen)

    return params


@dataclass
class QUBOParams:
    """
    Helper class to accumulate QUBO parameters (q_i in {0, 1}) before 
    converting them into an Ising model (sigma_i in {+1, -1}).
    """
    Q: dict[tuple[int, int], float] = field(default_factory=dict)
    L: dict[int, float] = field(default_factory=dict)
    C: float = 0.0

    def add_linear(self, i: int, val: float):
        self.L[i] = self.L.get(i, 0.0) + val

    def add_quadratic(self, i: int, j: int, val: float):
        if i == j: # In QUBO, q_i^2 = q_i, so quadratic self-terms are linear
            self.add_linear(i, val)
            return
        a, b = (i, j) if i < j else (j, i)
        self.Q[(a, b)] = self.Q.get((a, b), 0.0) + val

    def add_constant(self, val: float):
        self.C += val

    def to_ising(self, ising_params):
        """
        Converts QUBO formulation to Ising formulation.
        Transformation: q_i = (1 - sigma_i) / 2
        """
        # The framework's energy convention is E = -s^T J s - h^T s + c
        # (see evaluate_ising). To make minimizing E_ising equivalent to
        # minimizing E_qubo, we negate J and h relative to the naive
        # substitution q_i = (1 - sigma_i) / 2, matching from_qubo's signs.
        c_ising = self.C + 0.5 * sum(self.L.values()) + 0.25 * sum(self.Q.values())
        ising_params.add_c(c_ising)

        for i, val in self.L.items():
            ising_params.add_h(i, 0.5 * val)

        for (i, j), val in self.Q.items():
            ising_params.add_h(i, 0.25 * val)
            ising_params.add_h(j, 0.25 * val)
            ising_params.add_J(i, j, -0.25 * val)


def LDPCGenerator_Qu4Fec(
    H: np.ndarray,
    y: np.ndarray,
    name: str = "LDPC-Qu4Fec",
    Hamming_encoding: bool = True,
    penalty_scale: float = 0.1,
    bridge_vars: bool = False,
    lambda_bridge: float = 0.5,
    bridge_pairs_per_check: int = None,
) -> IsingModel:
    """
    Build an IsingModel for LDPC decoding using the Qu4Fec P2 formulation.
    This formulation guarantees that the minimum energy corresponds to the ML codeword
    without requiring manual hyperparameter tuning.

    Variables:
      - Code spins: q_k for k=0..N-1.
      - Ancillary bits: q_e for row constraints to validate modulo-2 arithmetic.
      - Bridge spins (optional): for each pair (k, l) in each check row, a bridge spin
        b_{kl} and helper spin a_{kl} softly enforce b_{kl} = σ_k * σ_l (Ising product).
        This creates a relay path between valid codewords with barrier ~4*lambda_bridge
        instead of the full Qu4Fec parity barrier.

        bridge_pairs_per_check caps how many pairs are bridged per check row; when set,
        only the most ambiguous pairs (smallest min(|y_k|, |y_l|)) are chosen, since
        those are the bits closest to 0 where an incorrect flip is most likely.  Without
        a cap, high check-node degree (dc) causes O(dc²) extra spins per row which makes
        bSB very slow (cost is O(N²) per step).

    Args:
        H: (K, N) binary parity-check matrix
        y: length-N received signal (BPSK soft information)
        name: model name
        bridge_vars: if True, add auxiliary bridge spins (Idea 2 from brainstorming)
        lambda_bridge: penalty weight for bridge product constraints; effective bridge
            barrier ≈ 4*lambda_bridge (pre-normalization); keep below a'_j to be useful
        bridge_pairs_per_check: if set, cap bridge pairs per check row at this value
            (recommended for dc > 4 to avoid problem-size explosion with bSB)
    Returns:
        IsingModel(J, h, c, name)
    """
    K, N = H.shape
    qubo = QUBOParams()
    
    # Start allocating ancillary variables after the N code variables
    current_ancillary_idx = N  

    for j in range(K):
        # Find indices of non-zero elements in row j
        H_j_indices = [k for k in range(N) if H[j, k] == 1]
        d_c = len(H_j_indices)
        
        if d_c == 0:
            continue
            
        # 1. dynamic row-weight penalty (a'_j)
        # a_prime_j = sum([2 * abs(y[k]) for k in H_j_indices]) * penalty_scale
        a_prime_j = max([2 * abs(y[k]) for k in H_j_indices])

        if d_c == 1:
            k = H_j_indices[0]
            qubo.add_linear(k, a_prime_j + 2 * y[k])
            qubo.add_constant(-y[k])
        
        elif d_c == 2:
            k1, k2 = H_j_indices
            qubo.add_linear(k1, a_prime_j + 2 * y[k1])
            qubo.add_linear(k2, a_prime_j + 2 * y[k2])
            qubo.add_quadratic(k1, k2, -2 * a_prime_j)
            qubo.add_constant(-y[k1] - y[k2])
        
        else:
            # 2. number of ancillary variables needed
            t_j = int(np.floor(np.log2(d_c // 2))) + 1 if not Hamming_encoding else int(d_c / 2)
            
            # 3. Add the Correlation Function (P_c^j) constants for this row
            for k in H_j_indices:
                qubo.add_constant(-y[k])
            
            # 4. Add Linear and Quadratic terms for Code Bits (q_k)
            for idx, k in enumerate(H_j_indices):
                # Linear terms: a'_j * 1 + 2 * y_k
                qubo.add_linear(k, a_prime_j + 2 * y[k])
            
                # Quadratic cross-terms between code bits
                for k2 in H_j_indices[idx + 1:]:
                    qubo.add_quadratic(k, k2, a_prime_j * 2)

            # 5. Add Linear, Quadratic, and Cross terms for Ancillary Bits (q_{e, s})
            # s is 1-indexed in the mathematical formulation
            if not Hamming_encoding: # binary encoding: log decomposition of L_j
                for s in range(1, t_j + 1):
                    idx_s = current_ancillary_idx + s - 1
                
                    # Linear terms for ancillary bits
                    qubo.add_linear(idx_s, a_prime_j * (2 ** (2 * s)))
                
                    # Quadratic cross-terms between ancillary bits
                    for s2 in range(s + 1, t_j + 1):
                        idx_s2 = current_ancillary_idx + s2 - 1
                        qubo.add_quadratic(idx_s, idx_s2, a_prime_j * (2 ** (s + s2 + 1)))
                    
                    # Cross-terms between code bits and ancillary bits
                    for k in H_j_indices:
                        qubo.add_quadratic(k, idx_s, a_prime_j * -(2 ** (s + 1)))
            else:
                for s in range(1, t_j + 1): # hamming encoding: linear decomposition of L_j
                    idx_s = current_ancillary_idx + s - 1
                    
                    # linear terms for ancillary bits: 
                    qubo.add_linear(idx_s, a_prime_j * 4)
                    
                    # quadratic terms for cross terms between code bits and ancillary bits: 
                    for s2 in range(s + 1, t_j + 1):
                        idx_s2 = current_ancillary_idx + s2 - 1
                        qubo.add_quadratic(idx_s, idx_s2, a_prime_j * 8)
                    
                    # cross terms between code bits and ancillary bits: 
                    for k in H_j_indices:
                        qubo.add_quadratic(k, idx_s, a_prime_j * -4)

            # 6. Move the ancillary variable index forward for the next row
            current_ancillary_idx += t_j

    # Convert the assembled QUBO model into the expected IsingModel layout
    total_num_vars = current_ancillary_idx
    ising_params = IsingParams()
    qubo.to_ising(ising_params)

    # Bridge variables (Idea 2): for each pair (k, l) sharing a check row, add a bridge
    # spin b_{kl} and helper spin a_{kl} that softly enforce b_{kl} = σ_k * σ_l via a
    # product constraint.  The relay path (σ_k,σ_l) → (flip b) → (flip σ_k) → (flip σ_l)
    # → (flip b) has a maximum intermediate energy of ~4*lambda_bridge instead of the full
    # Qu4Fec parity barrier, allowing the solver to escape local minima more easily.
    if bridge_vars:
        current_bridge_idx = total_num_vars
        for j in range(K):
            H_j_indices = [k for k in range(N) if H[j, k] == 1]
            all_pairs = [
                (H_j_indices[i], H_j_indices[l])
                for i in range(len(H_j_indices))
                for l in range(i + 1, len(H_j_indices))
            ]
            if bridge_pairs_per_check is not None and len(all_pairs) > bridge_pairs_per_check:
                # Select the most ambiguous pairs: smallest min(|y_k|, |y_l|) first.
                # These are the bits closest to 0, where the solver is most likely to
                # flip the wrong direction and would most benefit from a relay path.
                all_pairs = sorted(all_pairs, key=lambda p: min(abs(y[p[0]]), abs(y[p[1]])))
                all_pairs = all_pairs[:bridge_pairs_per_check]
            for ki, kl in all_pairs:
                b_idx = current_bridge_idx
                a_idx = current_bridge_idx + 1
                add_product_constraint(
                    params=ising_params,
                    pm=b_idx,
                    pm_prev=ki,
                    im=kl,
                    am=a_idx,
                    lambda_pen=lambda_bridge,
                )
                current_bridge_idx += 2
        total_num_vars = current_bridge_idx

    model_J = ising_params.J_to_array(total_num_vars)
    model_h = ising_params.h_to_array(total_num_vars)
    model_c = ising_params.c

    # Scale the parameters down so the constraints play well with physics-based diff eq solvers like Simulated Bifurcation.
    max_val = max(np.max(np.abs(model_J)), np.max(np.abs(model_h)))
    if max_val > 0:
        model_J = model_J / max_val
        model_h = model_h / max_val
        model_c = model_c / max_val

    return IsingModel(J=model_J, h=model_h, c=model_c, name=name)
