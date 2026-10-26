# 🧮**OpenIsing**

This repository aims at exploring different flavors of Ising model solvers with the overarching goal of developing
on-chip Ising machines. The codebase serves as a platform for testing, benchmarking, and evaluating various algorithms
and strategies in software and hardware.

## **Getting Started**

### **Requirements**
- **Python Version**: 3.12
- **Python-deps**: Automatically installed via `pip` using the provided setup script.

### **Setup**
 
```bash
git clone git@gitlab.esat.kuleuven.be:ising-project/ising.git
cd ising
source .setup
```

## **How to get results**
To simulate, just run:
```bash
python main.py
```

## Sudoku integration

- Generator: `ising/generators/Sudoku.py` builds the Sudoku QUBO/Ising model, with optional clue clamping.
- Parser stage: `ising/stages/sudoku_parser_stage.py` reads a 9x9 grid file and produces an `IsingModel`.
- Example puzzle: `ising/benchmarks/Sudoku/easy_01.txt` (format shown in the file, 0 indicates empty in the given clue).
- Example config: `ising/inputs/config/config_sudoku.yaml`.

Try it by calling the API:

```python
from ising import api
ans, debug_info = api.get_hamiltonian_energy(problem_type="Sudoku", config_path="ising/inputs/config/config_sudoku.yaml")
```

Experiment scripts for Sudoku and LDPC are in [`scripts/`](./scripts/README.md).

A configuration file (YAML) is required as the input for the framework. The readme for the configuration can be found in the [readme](./ising/inputs/config/README.md) of the folder.

It is allowed to use [Gurobi](https://www.gurobi.com/), indicated by the argument `-use_gurobi`. However, it can only be used when you have an active [Gurobi license](https://www.gurobi.com/solutions/licensing/).
