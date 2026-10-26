import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import json

# Ensure we can import from the workspace
if "TOP" not in os.environ:
    os.environ["TOP"] = os.getcwd()
sys.path.append(os.environ["TOP"])

import pyldpc
from ising.stages.model.ising import IsingModel
from ising.generators.LDPC import LDPCGenerator_PCM
from ising.solvers.SB import ballisticSB

# --- BP Implementation ---
def run_bp(H: np.ndarray, r: np.ndarray, max_iter: int = 50) -> np.ndarray:
    K, N = H.shape
    L_ch = r.copy()
    Q = np.zeros((K, N))
    R = np.zeros((K, N))
    mask = (H == 1)
    
    for n in range(N):
        Q[mask[:, n], n] = L_ch[n]
        
    for _ in range(max_iter):
        tanh_Q = np.tanh(Q / 2.0)
        for m in range(K):
            n_indices = np.where(H[m, :])[0]
            for n in n_indices:
                prod = 1.0
                for k in n_indices:
                    if k != n: prod *= tanh_Q[m, k]
                prod = np.clip(prod, -0.999999, 0.999999)
                R[m, n] = 2.0 * np.arctanh(prod)
        for n in range(N):
            m_indices = np.where(H[:, n])[0]
            for m in m_indices:
                sum_R = 0.0
                for k in m_indices:
                    if k != m: sum_R += R[k, n]
                Q[m, n] = L_ch[n] + sum_R
                
    L_post = np.zeros(N)
    for n in range(N):
        m_indices = np.where(H[:, n])[0]
        L_post[n] = L_ch[n] + np.sum(R[m_indices, n])
    return L_post

def find_subgraphs(H_sub: np.ndarray, var_indices: np.ndarray):
    K_sub, N_sub = H_sub.shape
    num_nodes = N_sub + K_sub
    adj = {i: [] for i in range(num_nodes)}
    rows, cols = np.where(H_sub)
    for r, c in zip(rows, cols):
        adj[N_sub + r].append(c)
        adj[c].append(N_sub + r)
        
    visited = set()
    components = []
    for i in range(N_sub):
        if i not in visited:
            component_vars = []
            stack = [i]
            visited.add(i)
            while stack:
                node = stack.pop()
                if node < N_sub: component_vars.append(var_indices[node])
                for neighbor in adj[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        stack.append(neighbor)
            if component_vars: components.append(component_vars)
    return components

def run_pure_bp(H, G, y, v):
    start = time.time()
    L_post = run_bp(H, y, max_iter=50)
    x_decoded = np.where(L_post > 0, 0, 1)
    decode_time = time.time() - start
    
    try:
        v_hat = pyldpc.get_message(G, x_decoded)
        ber = np.mean(v != v_hat)
    except:
        ber = np.mean(x_decoded != (np.dot(G.T, v) % 2))
    return ber, decode_time

def run_pure_ising(H, G, y, v):
    start = time.time()
    syndrome = np.zeros(H.shape[0], dtype=int)
    model = LDPCGenerator_PCM(H=H, r=y, lambda_pc=0.6, lambda_pen=0.3, syndrome=syndrome)
    solver_inst = ballisticSB()
    initial_state = np.zeros(model.num_variables)
    result = solver_inst.solve(model=model, initial_state=initial_state, num_iterations=10000, c0=0.0, dtSB=0.01, a0=1.0, file=None)
    best_state = result[0][:H.shape[1]]
    x_decoded = np.where(best_state > 0, 0, 1)
    decode_time = time.time() - start
    
    try:
        v_hat = pyldpc.get_message(G, x_decoded)
        ber = np.mean(v != v_hat)
    except:
        ber = np.mean(x_decoded != (np.dot(G.T, v) % 2))
    return ber, decode_time

def run_bp_ising(H, G, y, v, bp_threshold=2.0):
    start = time.time()
    L_post = run_bp(H, y, max_iter=20)
    confident_mask = np.abs(L_post) > bp_threshold
    uncertain_indices = np.where(~confident_mask)[0]
    fixed_indices = np.where(confident_mask)[0]
    fixed_bits = np.where(L_post[fixed_indices] > 0, 0, 1)
    current_syndrome = np.dot(H[:, fixed_indices], fixed_bits) % 2
    
    H_uncertain = H[:, uncertain_indices]
    relevant_checks_mask = np.sum(H_uncertain, axis=1) > 0
    relevant_H = H_uncertain[relevant_checks_mask, :] 
    
    components = find_subgraphs(relevant_H, uncertain_indices)
    final_bits = np.zeros(H.shape[1], dtype=int)
    final_bits[fixed_indices] = fixed_bits
    
    solver_inst = ballisticSB()
    for comp_vars_indices in components:
        check_involved = np.sum(H[:, comp_vars_indices], axis=1) > 0
        H_final = H[check_involved][:, comp_vars_indices]
        r_final = L_post[comp_vars_indices]
        syndrome_final = current_syndrome[check_involved]
        
        model = LDPCGenerator_PCM(H=H_final, r=r_final, lambda_pc=0.6, lambda_pen=0.3, syndrome=syndrome_final)
        initial_state = np.zeros(model.num_variables)
        result = solver_inst.solve(model=model, initial_state=initial_state, num_iterations=1000, c0=0.0, dtSB=0.01, a0=1.0, file=None)
        
        best_state = result[0][:len(comp_vars_indices)]
        final_bits[comp_vars_indices] = np.where(best_state > 0, 0, 1)
        
    decode_time = time.time() - start
    
    try:
        v_hat = pyldpc.get_message(G, final_bits)
        ber = np.mean(v != v_hat)
    except:
        ber = np.mean(final_bits != (np.dot(G.T, v) % 2))
    return ber, decode_time

def main():
    os.makedirs("results/ldpc/ldpc_results_0303", exist_ok=True)
    N_list = [32, 64, 128]
    snr_list = [1.0, 2.0, 3.0, 4.0, 5.0]
    codes_per_snr = 20 # per point
    
    results = {
        N: {
            "SNR": snr_list,
            "Pure BP": {"BER": [], "Time": []},
            "Pure Ising": {"BER": [], "Time": []},
            "BP + Ising": {"BER": [], "Time": []}
        } for N in N_list
    }
    
    for N in N_list:
        print(f"--- Running Code Length {N} ---")
        param_n = N
        param_dv = 4
        param_dc = 8
        
        for snr_db in snr_list:
            bp_ber_list, bp_time_list = [], []
            is_ber_list, is_time_list = [], []
            bp_is_ber_list, bp_is_time_list = [], []
            
            print(f"  SNR: {snr_db} dB")
            for i in range(codes_per_snr):
                # Generate new code
                H, G = pyldpc.make_ldpc(param_n, param_dv, param_dc, systematic=True, sparse=True)
                if hasattr(H, 'toarray'): H = H.toarray().astype(int)
                if hasattr(G, 'toarray'): G = G.toarray().astype(int)
                k = G.shape[1]
                
                v = np.random.randint(0, 2, k)
                y = pyldpc.encode(G, v, snr=snr_db)
                
                # Pure BP
                b1, t1 = run_pure_bp(H, G, y, v)
                bp_ber_list.append(b1); bp_time_list.append(t1)
                
                # Pure Ising
                b2, t2 = run_pure_ising(H, G, y, v)
                is_ber_list.append(b2); is_time_list.append(t2)
                
                # BP + Ising
                b3, t3 = run_bp_ising(H, G, y, v)
                bp_is_ber_list.append(b3); bp_is_time_list.append(t3)
                
            results[N]["Pure BP"]["BER"].append(np.mean(bp_ber_list))
            results[N]["Pure BP"]["Time"].append(np.mean(bp_time_list))
            
            results[N]["Pure Ising"]["BER"].append(np.mean(is_ber_list))
            results[N]["Pure Ising"]["Time"].append(np.mean(is_time_list))
            
            results[N]["BP + Ising"]["BER"].append(np.mean(bp_is_ber_list))
            results[N]["BP + Ising"]["Time"].append(np.mean(bp_is_time_list))
            
            # Save intermediate results in case of crash
            with open("results/ldpc/ldpc_results_0303/intermediate_results.json", "w") as f:
                json.dump(results, f, indent=4)
            
        # Plot for N
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # BER Plot
        axes[0].plot(snr_list, results[N]["Pure BP"]["BER"], marker='o', label="Pure BP")
        axes[0].plot(snr_list, results[N]["Pure Ising"]["BER"], marker='s', label="Pure Ising")
        axes[0].plot(snr_list, results[N]["BP + Ising"]["BER"], marker='^', label="BP + Ising")
        axes[0].set_yscale('log')
        axes[0].set_xlabel("SNR (dB)")
        axes[0].set_ylabel("Average BER")
        axes[0].set_title(f"BER vs SNR (N={N})")
        axes[0].legend()
        axes[0].grid(True)
        
        # Time Plot
        axes[1].plot(snr_list, results[N]["Pure BP"]["Time"], marker='o', label="Pure BP")
        axes[1].plot(snr_list, results[N]["Pure Ising"]["Time"], marker='s', label="Pure Ising")
        axes[1].plot(snr_list, results[N]["BP + Ising"]["Time"], marker='^', label="BP + Ising")
        axes[1].set_xlabel("SNR (dB)")
        axes[1].set_ylabel("Average Runtime (s)")
        axes[1].set_title(f"Runtime vs SNR (N={N})")
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(f"results/ldpc/ldpc_results_0303/comparison_N_{N}.png")
        plt.close()

if __name__ == "__main__":
    main()
