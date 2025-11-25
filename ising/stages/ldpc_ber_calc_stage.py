import numpy as np

from typing import Any
from ising.stages.stage import Stage, StageCallable


class LDPCBERCalcStage(Stage):
    """! Stage to calculate the BER for LDPC benchmark workload.

    This stage expects the parser (or DummyCreatorStage) to provide the original
    message (`ldpc_message`) for GM formulation or the encoded `ldpc_codeword`
    for PCM formulation via `kwargs` (and it will also accept `G`/`H` matrices).
    The simulation stage produces `ans.states[solver]` (list of solution states)
    which are arrays of spins in {-1,+1}. We convert those to bits via
    (state+1)/2 and compare to the reference to compute BER per solver.
    """

    def __init__(self,
                 list_of_callables: list[StageCallable],
                 *,
                 config: Any,
                 **kwargs: Any):
        super().__init__(list_of_callables, **kwargs)
        self.config = config

    def run(self) -> Any:
        """Compute BER for LDPC problem after simulation stage."""
        self.kwargs["config"] = self.config
        sub_stage = self.list_of_callables[0](self.list_of_callables[1:], **self.kwargs)

        formulation = getattr(self.config, 'ldpc_formulation', 'PCM').upper()

        for ans, debug_info in sub_stage.run():
            # Prepare result containers
            ans.difference = {solver: None for solver in self.config.solvers}
            ans.lowest_energy = {solver: None for solver in self.config.solvers}
            ans.lowest_energy_state = {solver: None for solver in self.config.solvers}
            ans.BER = {solver: None for solver in self.config.solvers}

            # Reference bits
            ref_message = self.kwargs.get('ldpc_message', None)
            ref_codeword = self.kwargs.get('ldpc_codeword', None)

            for solver in self.config.solvers:
                min_en = np.inf
                best_found = 0
                # find best solution (lowest energy)
                for i in range(len(ans.states[solver])):
                    energy = ans.energies[solver][i]
                    if energy < min_en:
                        min_en = energy
                        best_found = i

                state = ans.states[solver][best_found]
                # convert spins {-1,+1} to bits {0,1}
                spins = np.where(state >= 0, 1, -1)
                decoded_bits = ((1 - spins) / 2).astype(int)
                print("DEBUG: saved decoded bits into file!!!")
                np.savetxt(f"debug_decoded_bits_{solver}.txt", decoded_bits, fmt='%d')

                if formulation == 'GM':
                    ref = np.asarray(ref_message, dtype=int)
                    decoded_msg = decoded_bits[: ref.shape[0]]
                    diff = (decoded_msg != ref).astype(int)
                else:  # PCM
                    if ref_codeword is None:
                        raise ValueError("Reference codeword not provided for PCM BER calculation.")
                    ref = np.asarray(ref_codeword, dtype=int)
                    decoded_cw = decoded_bits[: ref.shape[0]]
                    diff = (decoded_cw != ref).astype(int)

                ber = float(np.sum(diff) / diff.size)

                ans.difference[solver] = diff
                ans.lowest_energy[solver] = min_en
                ans.lowest_energy_state[solver] = ans.states[solver][best_found]
                ans.BER[solver] = ber

            yield ans, debug_info

