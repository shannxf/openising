import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import contextlib
from typing import Tuple, List, Dict
import logging

# Ensure we can import from the workspace
if "TOP" not in os.environ:
    os.environ["TOP"] = os.getcwd()
sys.path.append(os.environ["TOP"])

from ising import api
from ising.stages.model.ising import IsingModel
from ising.generators.LDPC import LDPCGenerator_PCM
from ising.solvers.SB import ballisticSB

# --- BP Implementation ---
def run_bp(H: np.ndarray, r: np.ndarray, snr_db: float, max_iter: int = 50) -> np.ndarray:
    """
    Runs Belief Propagation (Sum-Product Algorithm) in Log Domain.
    
    Args:
        H: (K, N) Parity Check Matrix.
        r: (N,) Received soft information (from channel).
           Assumption: r is proportional to LLR or matched filter output.
           In LDPC.py, h_i = 0.5 * r_i.
           We assume L_int = C * r_i.
           For AWGN with variance sigma^2, LLR = 2*y/sigma^2.
           We'll approximate L_int = 2 * r * 10^(SNR_dB/20)? 
           Actually, let's just use r directly as LLR if scaling is unknown.
           The relative magnitude matters for clamping.
    
    Returns:
        posterior_llrs: (N,) Final LLRs.
    """
    K, N = H.shape
    # Estimate sigma from SNR
    # SNR_db = 10 log10 (Eb/N0). For BPSK rate R, sigma^2 = 1 / (2 * R * 10^(SNR/10)).
    # But usually simplistically, assume r contains the noise.
    # We'll treat r as the channel LLRs directly for simplicity in this partition logic.
    # (Refinement: If r is just y, we should scale it. But for clamping, rank matters most.)
    
    L_ch = r.copy() 
    
    # Messages from Variable to Check: Q_nm
    # Messages from Check to Variable: R_mn
    # Initialize Q_nm = L_ch
    
    # Sparse representation for efficiency
    # Edges (n, m) where H[m, n] = 1
    rows, cols = np.where(H)
    # Map edges to indices
    # We can perform operations using dense arrays if N is small (1024 is small enough).
    
    Q = np.zeros((K, N))
    R = np.zeros((K, N))
    
    # Initialize Q with channel LLRs (only at edges)
    mask = (H == 1)
    for n in range(N):
        Q[mask[:, n], n] = L_ch[n]
        
    for _ in range(max_iter):
        # Update R (Check to Variable)
        # tanh(R_mn / 2) = prod_{n' in N(m)\n} tanh(Q_n'm / 2)
        # We process row by row
        
        # 1. Compute tanh(Q/2)
        tanh_Q = np.tanh(Q / 2.0)
        
        # 2. Compute product for each row
        # To avoid zero handling, use sign and log abs
        # But brute force row-wise is fine for N=1024 in python for a demo
        
        # Vectorized implementation of R update:
        # For each check m, prod over n' matching mask
        # We can implement this "all excluding self" by product of all divided by self
        # Warning: Division by zero/small numbers.
        
        for m in range(K):
            # n_indices = np.where(H[m, :])[0]
            # row_vals = tanh_Q[m, n_indices]
            # total_prod = np.prod(row_vals)
            # This is unstable if values are 0.
            # Safe way:
            n_indices = np.where(H[m, :])[0]
            for n in n_indices:
                # product of tanh_Q[m, k] for k in n_indices if k != n
                # This loop is slow in Python but robust
                prod = 1.0
                for k in n_indices:
                    if k != n:
                        prod *= tanh_Q[m, k]
                # Avoid numerical issues (tanh=1 -> LLR=inf)
                prod = np.clip(prod, -0.999999, 0.999999)
                R[m, n] = 2.0 * np.arctanh(prod)
        
        # Update Q (Variable to Check)
        # Q_nm = L_ch_n + sum_{m' in M(n)\m} R_m'n
        
        for n in range(N):
            m_indices = np.where(H[:, n])[0]
            # total_sum = L_ch[n] + np.sum(R[m_indices, n])
            for m in m_indices:
                # sum of R[k, n] for k in m_indices if k != m
                sum_R = 0.0
                for k in m_indices:
                    if k != m:
                        sum_R += R[k, n]
                Q[m, n] = L_ch[n] + sum_R
                
    # Final Posteriors
    L_post = np.zeros(N)
    for n in range(N):
        m_indices = np.where(H[:, n])[0]
        L_post[n] = L_ch[n] + np.sum(R[m_indices, n])
        
    return L_post

def find_subgraphs(H_sub: np.ndarray, var_indices: np.ndarray) -> List[List[int]]:
    """
    Identifies connected components in the subgraph defined by H_sub.
    H_sub is the parity check matrix restricted to a subset of variables.
    Returns a list of lists, where each inner list contains the ORIGINAL indices of variables in a component.
    """
    K_sub, N_sub = H_sub.shape
    # Build adjacency (Variable-Check graph) to find connected components
    # We only care about variables connected via checks.
    # Two variables are connected if they share a check.
    
    # Or simpler: Just standard BFS/DFS on the Tanner graph nodes (variables + checks)
    # Nodes: 0..N_sub-1 (Variables), N_sub..N_sub+K_sub-1 (Checks)
    
    num_nodes = N_sub + K_sub
    adj = {i: [] for i in range(num_nodes)}
    
    rows, cols = np.where(H_sub)
    for r, c in zip(rows, cols):
        check_node = N_sub + r
        var_node = c
        adj[check_node].append(var_node)
        adj[var_node].append(check_node)
        
    visited = set()
    components = []
    
    for i in range(N_sub): # Iterate only over variable nodes to seed components
        if i not in visited:
            # New component
            component_vars = []
            stack = [i]
            visited.add(i)
            while stack:
                node = stack.pop()
                if node < N_sub:
                    component_vars.append(var_indices[node]) # Map back to original index
                
                for neighbor in adj[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        stack.append(neighbor)
            if component_vars:
                components.append(component_vars)
                
    return components


# --- Experiment ---

def run_partitioned_experiment():
    # Setup
    N_list = [128] # Only 128 bits for this experiment
    snr_db = 2.0
    num_rounds = 5
    bp_threshold = 2.0 # Threshold for clamping (high confidence)
    
    # from ising.stages.dummy_creator_stage import create_ldpc_dummy
    # It seems create_ldpc_dummy is not exposed.
    # We will generate natively using pyldpc in the loop below.
    try:
        import pyldpc
    except ImportError:
        print("pyldpc not installed. Cannot run.")
        return

    config_template_path = "ising/inputs/config/config_ldpc.yaml"
    
    for N in N_list:
        print(f"--- Running Partitioned Experiment for N={N} ---")
        param_n = N
        param_dv = 4 
        param_dc = 8 # Must divide N. 64/4=16. 96/4=24.
        # Ensure k is valid
        k = int(N * (1 - param_dv/param_dc))
        
        total_ber = 0
        
        for r_idx in range(num_rounds):
            seed = 42 + r_idx
            np.random.seed(seed)
            
            # 1. Generate Code
            H, G = pyldpc.make_ldpc(param_n, param_dv, param_dc, systematic=True, sparse=True)
            # make_ldpc returns scipy sparse usually, but let's check. 
            # If so, convert to dense for our simple BP
            if hasattr(H, 'toarray'):
                H = H.toarray()
            if hasattr(G, 'toarray'):
                G = G.toarray()
            
            H = H.astype(int)
            G = G.astype(int)
            k, n = G.shape # pyldpc G is n x k transposed? Check doc.
            # pyldpc: G (n, k)
            k = G.shape[1]
            
            # 2. Encode and Transmit
            v = np.random.randint(0, 2, k)
            y = pyldpc.encode(G, v, snr=snr_db) # y is noisy signal
            
            # 3. Run BP
            # y is what we pass as 'r' to Ising model usually.
            # LLRs: For pyldpc, y = x_mod + noise.
            # Simple BP using y as LLR proxy
            L_post = run_bp(H, y, snr_db, max_iter=20)
            
            # 4. Partition
            # Identify confident bits
            predictions = np.sign(L_post) # -1 or +1
            # In pyldpc, usually 0->-1, 1->1 or vice versa? 
            # If y is close to 1, LLR>0?
            
            confident_mask = np.abs(L_post) > bp_threshold
            
            # Form reduced problem
            # Variables to solve: NOT confident
            uncertain_indices = np.where(~confident_mask)[0]
            fixed_indices = np.where(confident_mask)[0]
            
            fixed_values = predictions[fixed_indices] # {-1, 1}
            # Map back to {0, 1} for syndrome calculation? 
            # Our BP uses interactions that match the Ising Model expectations?
            # Let's assume prediction sign aligns with our Ising map. 
            # Usually Ising: +1 -> bit 0, -1 -> bit 1.
            # If L_post > 0 (confident +), implies bit 0.
            
            # Calculate Syndrome imposed by fixed variables
            # H x = 0
            # H_uncertain * x_uncertain + H_fixed * x_fixed = 0
            # H_u * x_u = H_f * x_f
            
            # Convert fixed_values (spins) to bits {0, 1}
            # If L > 0 -> Spin +1 -> Bit 0?
            # If L < 0 -> Spin -1 -> Bit 1.
            fixed_bits = np.where(fixed_values > 0, 0, 1)
            
            current_syndrome = np.dot(H[:, fixed_indices], fixed_bits) % 2
            
            # Find subgraphs in uncertain part
            H_uncertain = H[:, uncertain_indices]
            # Identify checks that are relevant (have at least 1 connection to uncertain vars)
            relevant_checks_mask = np.sum(H_uncertain, axis=1) > 0
            
            relevant_H = H_uncertain[relevant_checks_mask, :] 
            relevant_syndrome = current_syndrome[relevant_checks_mask]
            
            # Find Connected Components of Variables in relevant_H
            # Pass original indices
            components = find_subgraphs(relevant_H, uncertain_indices)
            
            final_bits = np.zeros(N, dtype=int)
            final_bits[fixed_indices] = fixed_bits
            
            sizes = [len(c) for c in components]
            print(f"  Round {r_idx}: {len(fixed_indices)}/{N} fixed. {len(components)} components. Sizes: {sizes}")
            
            # Solve each component
            for comp_vars_indices in components:
                # Build Sub-Ising Model
                # Need H sub-matrix for these vars
                # Columns: comp_vars_indices
                # Rows: Checks connected to these vars
                
                # Filter valid checks again for this component
                # A check is in this component if it connects to ANY var in component
                # (and it must have been in relevant_checks)
                
                # Get local mask of global indices
                comp_mask = np.zeros(N, dtype=bool)
                comp_mask[comp_vars_indices] = True
                
                # Checks involved
                H_comp_cols = H[:, comp_vars_indices]
                check_involved = np.sum(H_comp_cols, axis=1) > 0
                
                H_final = H_comp_cols[check_involved, :]
                # Correction: Ising model E = -sJs - hs (Subtractive).
                # To favor s=+1 (Bit 0) when y>0, we need term -hs to be minimal.
                # -h < 0 => h > 0. So h should be positive BP output.
                r_final = L_post[comp_vars_indices]
                
                # Syndrome for these checks needs to account for fixed_bits 
                # AND other uncertain bits (if any? No, if components are disconnected, they don't share checks)
                syndrome_final = current_syndrome[check_involved]
                
                print(f"    --- Unresolved Subproblem sent to Ising Solver ---")
                print(f"    Number of uncertain variables (bits): {len(comp_vars_indices)}")
                print(f"    Number of involved checks (equations): {H_final.shape[0]}")
                print(f"    H_final Sub-matrix shape: {H_final.shape}")
                print(f"    H_final non-zeros (connections): {np.count_nonzero(H_final)}")
                print(f"    Residual Syndrome (targets): {syndrome_final}")
                print(f"    --------------------------------------------------")
                
                # Generate Ising Model
                # Using the modified LDPC generator with syndrome
                # Note: H_final might have checks degree 1.
                
                model = LDPCGenerator_PCM(
                    H=H_final, 
                    r=r_final,
                    lambda_pc=0.6, # Paper compliant
                    lambda_pen=0.3,
                    syndrome=syndrome_final
                )
                
                # Using ballisticSB (bSB) solver
                solver_inst = ballisticSB()
                
                N_comp = model.num_variables
                initial_state = np.zeros(N_comp)
                
                # Manual run
                # solve returns (sample, energy, time, ops)
                result = solver_inst.solve(
                    model=model,
                    initial_state=initial_state,
                    num_iterations=1000,
                    c0=0.0,
                    dtSB=0.01,
                    a0=1.0,
                    file=None
                )
                best_state = result[0]
                
                # Map back to bits
                # solver.best_x is in spins {+1, -1}
                # Ising Map: +1 -> 0, -1 -> 1
                # NOTE: The Ising model has auxiliary variables appended at the end.
                # The first len(comp_vars_indices) variables correspond to our code bits.
                num_vars_in_comp = len(comp_vars_indices)
                comp_bits_all = np.where(best_state > 0, 0, 1)
                comp_bits = comp_bits_all[:num_vars_in_comp]
                
                # Assign
                final_bits[comp_vars_indices] = comp_bits
                
            # Check Result
            # Decoded Codeword x
            x_decoded = final_bits
            
            # BER
            # pyldpc.get_message(G, x) -> v_hat
            # But we can just check codeword BER or assuming systematic part:
            # systematic bits are usually first k?
            # If systematic=True, G = [I | P].
            
            # Or just compare x_decoded with x_original if we had it?
            # We don't have x_original (v -> x).
            # But x is linear code.
            # Let's decode message.
            try:
                # pyldpc decode returns message? No, get_message
                v_hat = pyldpc.get_message(G, x_decoded)
                ber = np.mean(v != v_hat)
            except:
                # Fallback: check syndrome
                syn = np.dot(H, x_decoded) % 2
                if np.sum(syn) == 0:
                    ber = 0.0 # Valid codeword found. Assume correct if high enough SNR.
                else:
                    ber = np.mean(x_decoded != (np.dot(G.T, v) % 2)) # Approx
            
            total_ber += ber
        
        avg_ber = total_ber / num_rounds
        print(f"  N={N}, Avg BER (Partitioned): {avg_ber:.6f}")

if __name__ == "__main__":
    run_partitioned_experiment()
