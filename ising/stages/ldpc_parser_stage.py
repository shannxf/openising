from __future__ import annotations

import numpy as np
from typing import Any

from ising.stages import LOGGER, TOP
from ising.stages.stage import Stage, StageCallable
from ising.stages.model.ising import IsingModel
from ising.generators.LDPC import LDPCGenerator_GM, LDPCGenerator_PCM, LDPCGenerator_Qu4Fec


class LDPCParserStage(Stage):
    """Stage to synthesize an LDPC instance using pyldpc and build an Ising model.

    Config keys (Namespace):
        ldpc_formulation: 'GM', 'PCM', or 'QU4FEC' (default 'PCM')
        ldpc_n: codeword length n (default 64)
        ldpc_dv: variable-node degree (default 4)
        ldpc_dc: check-node degree (default 8)
        ldpc_snr_db: SNR in dB used in pyldpc.encode noise model (default 3.0)
        ldpc_random_message: if True pick random message, else all-zero (default True)
        ldpc_lambda_pen: product-constraint weight for generators (default 0.5)
        ldpc_lambda_pc: parity-check weight used for PCM (default 0.3)

    Notes:
        - Requires `pyldpc` to be installed. If missing, a clear ImportError is raised.
        - We generate H and G via pyldpc.make_ldpc and the noisy observations y via pyldpc.encode.
        - y serves as the soft information vector r for our Ising generators.
    """

    def __init__(
        self,
        list_of_callables: list[StageCallable],
        *,
        config: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(list_of_callables, **kwargs)
        self.config = config

    def run(self):
        # Read config
        formulation = getattr(self.config, 'ldpc_formulation', 'PCM').upper()
        lambda_pen = float(getattr(self.config, 'ldpc_lambda_pen', 0.5))
        lambda_pc = float(getattr(self.config, 'ldpc_lambda_pc', 0.3))

        # Determine source of LDPC data: dummy creator or benchmark files or generation fallback
        dummy_creator = getattr(self.config, 'dummy_creator', False)
        H = None
        G = None
        r = None
        original_message = None
        original_codeword = None

        if dummy_creator:
            # Expect dummy_dict to be provided by DummyCreatorStage
            dummy_dict = self.kwargs.get('dummy_dict', {})
            H = dummy_dict.get('H', None)
            G = dummy_dict.get('G', None)
            r = dummy_dict.get('r', None)
            original_message = dummy_dict.get('ldpc_message', None)
            original_codeword = dummy_dict.get('ldpc_codeword', None)
            LOGGER.info("Using LDPC data from dummy creator")
        else:
            # Try to read benchmark files from configured benchmark folder
            benchmark_path = TOP / getattr(self.config, 'benchmark', '')
            try:
                import pathlib
                bpath = pathlib.Path(benchmark_path)
                if bpath.is_dir():
                    hfile = bpath / 'H.txt'
                    gfile = bpath / 'G.txt'
                    rfile = bpath / 'received_codeword.txt'
                    original_message_file = bpath / 'original_message.txt'
                    original_codeword_file = bpath / 'original_codeword.txt'
                    if hfile.exists():
                        H = np.loadtxt(hfile, dtype=int)
                        LOGGER.info("Loaded H from %s", hfile)
                    if gfile.exists():
                        G = np.loadtxt(gfile, dtype=int)
                        LOGGER.info("Loaded G from %s", gfile)
                    if rfile.exists():
                        r = np.loadtxt(rfile, dtype=float)
                        LOGGER.info("Loaded received codeword from %s", rfile)
                    if original_message_file.exists():
                        original_message = np.loadtxt(original_message_file, dtype=int)
                        LOGGER.info("Loaded original message from %s", original_message_file)
                    if original_codeword_file.exists():
                        original_codeword = np.loadtxt(original_codeword_file, dtype=int)
                        LOGGER.info("Loaded original codeword from %s", original_codeword_file)
            except Exception:
                LOGGER.debug("No benchmark files found or error reading them; will attempt generation if configured.")

        # Build Ising model
        if formulation == 'GM':
            if G is None:
                raise ValueError("Generator matrix G is required for GM formulation (provide G.txt or use dummy_creator).")
            # pyldpc's G is shape (n, k) with 0/1 entries
            ising_model: IsingModel = LDPCGenerator_GM(G.astype(int), r, lambda_pen=lambda_pen, name='LDPC_GM')
        elif formulation == 'PCM':
            if H is None:
                raise ValueError("Parity-check matrix H is required for PCM formulation (provide H.txt or use dummy_creator).")
            ising_model = LDPCGenerator_PCM(H.astype(int), r, lambda_pc=lambda_pc, lambda_pen=lambda_pen, name='LDPC_PCM')
        elif formulation == 'QU4FEC':
            if H is None:
                raise ValueError("Parity-check matrix H is required for QU4FEC formulation (provide H.txt or use dummy_creator).")
            bridge = bool(getattr(self.config, 'ldpc_bridge_vars', False))
            lambda_bridge = float(getattr(self.config, 'ldpc_lambda_bridge', 0.5))
            bridge_pairs = getattr(self.config, 'ldpc_bridge_pairs_per_check', None)
            if bridge_pairs is not None:
                bridge_pairs = int(bridge_pairs)
            ising_model = LDPCGenerator_Qu4Fec(
                H.astype(int), r,
                Hamming_encoding=True,
                bridge_vars=bridge,
                lambda_bridge=lambda_bridge,
                bridge_pairs_per_check=bridge_pairs,
                name='LDPC-Qu4Fec',
            )
        else:
            raise ValueError("ldpc_formulation must be 'GM', 'PCM', or 'QU4FEC'")

        # expose original message / codeword and matrices to downstream stages for BER calc
        if 'original_message' in locals():
            self.kwargs['ldpc_message'] = np.asarray(original_message, dtype=int)
        if 'original_codeword' in locals():
            self.kwargs['ldpc_codeword'] = np.asarray(original_codeword, dtype=int)

        self.kwargs['ising_model'] = ising_model
        self.kwargs['config'] = self.config
        self.kwargs['best_found'] = None
        if r is not None:
            self.kwargs['ldpc_r'] = r

        LOGGER.info(
            "Constructed LDPC Ising model: variables=%d, interactions=%d", ising_model.num_variables, ising_model.num_interactions
        )

        sub_stage = self.list_of_callables[0](self.list_of_callables[1:], **self.kwargs)
        yield from sub_stage.run()
