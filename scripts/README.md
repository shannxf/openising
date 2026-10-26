# Sudoku & LDPC experiment scripts

Experiment scripts for the Sudoku and LDPC (Qu4Fec) problems.
The problem definitions themselves live in the framework:

- Sudoku: `ising/generators/Sudoku.py`, `ising/stages/sudoku_parser_stage.py`, `ising/stages/sudoku_energy_calc_stage.py`
- LDPC: `ising/generators/LDPC.py`, `ising/stages/ldpc_parser_stage.py`, `ising/stages/ldpc_ber_calc_stage.py`
- Extra solvers used by the LDPC experiments: `ising/solvers/{PT,SACluster,SAClusterFast,SAClusterMulti,SAClusterSyndrome}.py`

## Running

Run everything **from the repository root** (input/output paths are relative to it):

```bash
source .setup                                   # sets TOP / PYTHONPATH, activates the `ising` env
python scripts/sudoku/exp/sudoku_exp.py --smoke
python scripts/ldpc/exp/run_compare_random.py --n 64
bash   scripts/sudoku/shell/sudoku_exp_run_4way.sh
```

The LDPC scripts additionally need `pyldpc` (`pip install --no-build-isolation pyldpc`).

## Layout

```
scripts/
├── sudoku/
│   ├── exp/     sudoku_exp.py (EC / ORIG mappings × clamping), sudoku_clamping_exp.py
│   │            (+ plot_clamping_results.py, imported by the clamping experiment)
│   └── shell/   launchers for the experiment runs
└── ldpc/
    ├── exp/     BER / TTS comparisons, bridge-variable studies, SNR sweeps, scale-ups
    └── shell/   launchers for the long "mega" BER comparison runs
```

## Outputs

All scripts write to `results/` at the repository root (git-ignored):

| Folder                                 | Written by                                                     |
| -------------------------------------- | -------------------------------------------------------------- |
| `results/sudoku/experiments/`          | `sudoku_exp.py` (default `--outdir`), `sudoku_exp_run*.sh`     |
| `results/sudoku/success_rate/`         | `sudoku_success_rate_run*.sh`                                  |
| `results/sudoku/clamping_experiments/` | `sudoku_clamping_exp.py`, `run_sudoku_clamping.sh`             |
| `results/ldpc/ber_compare/`            | `run_ber_comparison*.py`, `launch_mega_*.sh`                   |
| `results/ldpc/tts_compare/`            | `run_compare_{bphard,random}.py`                               |
| `results/ldpc/tts_scaleup/`            | `run_tts_scaleup*.py`                                          |
| `results/ldpc/three_way/`              | `run_three_way_scaleup.py`                                     |
| `results/ldpc/bridge/`                 | `run_bridge_*.py`, `run_lambda_sweep_n64.py`                   |
| `results/ldpc/snr_sweep/`              | `run_ldpc_snr_sweep.py`, `run_ldpc_quick_validation.py`        |
| `results/ldpc/ldpc_results_0303/`      | `run_ldpc_comparison.py`                                       |

Framework logs still go to `ising/outputs/<problem>/logs`, and `main.py` still writes
`simulation_summary_*.pkl` to the working directory.
