import os
import sys
import time
import numpy as np

if "TOP" not in os.environ:
    os.environ["TOP"] = os.getcwd()
sys.path.append(os.environ["TOP"])

try:
    import pyldpc
except ImportError:
    print("pyldpc is required for generating LDPC codes. Please install it.")
    sys.exit(1)

from ising.generators.LDPC import LDPCGenerator_PCM
from ising.solvers.SB import ballisticSB

def run_ml_postprocessing_exp():
    print("=== Annealing with ML Post-Processing (Sampling) ===")
    
    # 1. Setup Simulation Parameters
    N = 128             # Codelength
    snr_db = 5.0        # Validation SNR
    num_samples = 100   # Number of reads (samples) to batch from annealer
    num_trials = 5      # Number of random validation trials
    
    dv = 4
    dc = 8
    
    total_ber_baseline = 0.0
    total_ber_ml_pp = 0.0
    total_ber_bp = 0.0
    
    for trial in range(num_trials):
        np.random.seed(42 + trial)
        print(f"\n--- Trial {trial+1}/{num_trials} ---")
        
        # 1. Generate LDPC Code
        H_sparse, G_sparse = pyldpc.make_ldpc(N, dv, dc, systematic=True, sparse=True)
        if hasattr(H_sparse, 'toarray'):
            H = H_sparse.toarray().astype(int)
        else:
            H = H_sparse.astype(int)
            
        if hasattr(G_sparse, 'toarray'):
            G = G_sparse.toarray().astype(int)
        else:
            G = G_sparse.astype(int)
        k = G.shape[1]
        
        # 2. Encode and Transmit
        # Send a random message
        v = np.random.randint(0, 2, k)
        y = pyldpc.encode(G, v, snr=snr_db)  # 'y' is the received noisy signal: y = (-1)^x + noise
        
        # LLR approximation or matched filter (for Ising we use y directly as r in our simplified mapping)
        # pyldpc encodes 0 -> 1, 1 -> -1 (BPSK). Noisy signal y is around +1 for 0, and -1 for 1.
        # So we align y with Ising spins: +1 spin = bit 0, -1 spin = bit 1.
        
        # 3. Create Ising Model for annealing
        model = LDPCGenerator_PCM(
            H=H, 
            r=y,
            lambda_pc=0.3,
            lambda_pen=0.6,
        )
        
        solver = ballisticSB()
        num_iterations = 5000 # short anneals for batching
        
        # 4. Gather Reads (Batch of samples)
        samples = []
        best_energy = float('inf')
        baseline_state = None
        
        print(f"Gathering {num_samples} reads from annealer...")
        start_time = time.time()
        for s in range(num_samples):
            # Random initial state for each read
            initial_state = np.random.choice([-1.0, 1.0], size=model.num_variables)
            
            result = solver.solve(
                model=model,
                initial_state=initial_state,
                num_iterations=num_iterations,
                c0=0.0,
                dtSB=0.05, # TODO: tune this also, to higher
                a0=1.0,
                file=None
            )
            state, energy, _, _ = result
            
            # The model has aux variables. We only want the first N variables (the code bits)
            spin_codeword = state[:N] 
            samples.append(spin_codeword)
            
            # Track baseline (the single lowest energy state)
            if energy < best_energy:
                best_energy = energy
                baseline_state = spin_codeword
                
        print(f"Annealing took {time.time() - start_time:.2f} seconds.")
        
        # 5. Baseline Evaluation (Lowest energy state)
        # Map baseline spin (-1, 1) -> bits (1, 0)
        baseline_bits = np.where(baseline_state > 0, 0, 1)
        valid_baseline = np.sum(np.dot(H, baseline_bits) % 2) == 0
        ber_baseline = np.mean(baseline_bits != (np.dot(G, v) % 2))
        total_ber_baseline += ber_baseline
        print(f"Baseline (Lowest Energy): Parity Valid={valid_baseline}, BER={ber_baseline:.4f}")
        
        # 6. ML Post-Processing (The "Quick Win")
        # Step 6a: Filter by Parity
        valid_samples = []
        for spin_sample in samples:
            bits = np.where(spin_sample > 0, 0, 1)
            syndrome = np.dot(H, bits) % 2
            if np.sum(syndrome) == 0:
                valid_samples.append(bits)

        # Remove duplicates from valid_samples to save time
        if len(valid_samples) > 0:
            valid_samples_unique = np.unique(np.array(valid_samples), axis=0)
            print(f"Found {len(valid_samples_unique)} unique parity-valid codewords out of {num_samples} reads.")
        else:
            valid_samples_unique = []
            print("Warning: No parity-valid codewords found in samples!")

        # Step 6b: Calculate Classical ML distance: argmin ||r - x_bpsk||^2
        if len(valid_samples_unique) > 0:
            best_ml_dist = float('inf')
            best_ml_bits = None
            
            for bits in valid_samples_unique:
                # Map bits to BPSK symbols for distance calculation to match pyldpc 'y'
                # Bit 0 -> +1, Bit 1 -> -1
                x_bpsk = np.where(bits == 0, 1, -1)
                
                # Classical ML distance ||y - x_bpsk||^2
                dist = np.sum((y - x_bpsk)**2)
                
                if dist < best_ml_dist:
                    best_ml_dist = dist
                    best_ml_bits = bits
            
            ber_ml_pp = np.mean(best_ml_bits != (np.dot(G, v) % 2))
            print(f"ML PP Result: Picked codeword with ML distance {best_ml_dist:.2f}, BER={ber_ml_pp:.4f}")
            total_ber_ml_pp += ber_ml_pp
        else:
            print("Falling back to baseline due to no valid codewords.")
            total_ber_ml_pp += ber_baseline
            
        # 7. Belief Propagation (PyLDPC)
        start_time_bp = time.time()
        decoded_bp = pyldpc.decode(H_sparse, y, snr_db, 100)
        time_bp = time.time() - start_time_bp
        ber_bp = np.mean(decoded_bp != (np.dot(G, v) % 2))
        total_ber_bp += ber_bp
        print(f"BP (PyLDPC) Result: BER={ber_bp:.4f} (took {time_bp:.2f} seconds)")
            
    print("\n=== Final Results ===")
    print(f"Average Baseline BER: {total_ber_baseline / num_trials:.4f}")
    print(f"Average ML PP BER:    {total_ber_ml_pp / num_trials:.4f}")
    print(f"Average BP BER:       {total_ber_bp / num_trials:.4f}")

if __name__ == "__main__":
    run_ml_postprocessing_exp()