import os
import sys
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
if "TOP" not in os.environ:
    os.environ["TOP"] = os.getcwd()
sys.path.append(os.environ["TOP"])

import yaml
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ising.api import get_hamiltonian_energy
import logging

def main():
    base_config_path = "ising/inputs/temp_config/config_ldpc.yaml"
    temp_config_path = "ising/inputs/temp_config/config_ldpc_temp.yaml"
    
    with open(base_config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # SNR from 0 to 5, step 1
    snr_values = np.arange(0, 6, 1)
    num_experiments = 50
    codelengths = [32]
    
    # Ensure correct configuration
    config['dummy_creator'] = True
    config['ldpc_formulation'] = 'QU4FEC'
    
    try:
        for n in codelengths:
            print(f"=====================================")
            print(f"Running for Code Length: {n}")
            print(f"=====================================")
            config['ldpc_n'] = n
            
            results_ber = []
            
            for snr in snr_values:
                print(f"Running SNR: {snr} for length {n}...")
                current_snr_ber = []
                
                for exp in range(num_experiments):
                    # Change the seed for each experiment to get different channel instantiations
                    config['initialization_seed'] = 42 + exp * 1000 + int(snr * 10)
                    config['ldpc_snr_db'] = float(snr)
                    
                    with open(temp_config_path, "w") as f:
                        yaml.dump(config, f)
                    
                    # Suppress lower-level logging to keep output clean
                    ans, debug_info = get_hamiltonian_energy(
                        problem_type="LDPC",
                        config_path=temp_config_path,
                        logging_level=logging.ERROR
                    )
                    
                    try:
                        solver = config['solvers'][0]
                        ber = ans.BER[solver]
                    except (AttributeError, KeyError):
                        ber = 1.0 # fallback if it fails
                    
                    current_snr_ber.append(ber)
                
                avg_ber = np.mean(current_snr_ber)
                print(f"Average BER for SNR {snr}, length {n}: {avg_ber}")
                results_ber.append(avg_ber)
            
            # Plot the results for this codelength
            plt.figure(figsize=(10, 6))
            plt.plot(snr_values, results_ber, marker='o', linestyle='-', markersize=4)
            plt.title(f'Qu4Fec LDPC Decoding (n={n}, Hamming): BER vs SNR')
            plt.xlabel('SNR (dB)')
            plt.ylabel('Bit Error Rate (BER)')
            plt.grid(True)
            plt.yscale('log')
            os.makedirs('results/ldpc/snr_sweep', exist_ok=True)
            plt.savefig(f'results/ldpc/snr_sweep/ldpc_snr_sweep_quick_validation_n{n}.png', dpi=600, bbox_inches='tight')
            print(f"Saved plot to results/ldpc/snr_sweep/ldpc_snr_sweep_quick_validation_n{n}.png")
            plt.close()
            
    finally:
        if os.path.exists(temp_config_path):
            os.remove(temp_config_path)

if __name__ == "__main__":
    main()
