import os
import numpy as np

from pyldpc import make_ldpc, encode, decode, get_message


def simple_ldpc_example(n : int, d_v : int, d_c : int, snr : float, save_path : str = None):
    """"
    Simple LDPC example: generate code, encode message, add noise, decode.
    n: codeword length
    d_v: variable-node degree (1s per column in H)
    d_c: check-node degree (1s per row in H)
    snr: signal to noise ratio in dB
    """

    if save_path == None:
        save_path = f"n{n}_dv{d_v}_dc{d_c}_snr{snr}"
    os.makedirs(save_path, exist_ok=True)

    H, G = make_ldpc(n, d_v, d_c, systematic=True, sparse=False)
    N, M = G.shape # G shape (N, M), N=codeword length, M=message length
    K = H.shape[0] # number of parity checks, H shape (K, N)
    m = np.random.default_rng(seed=42).integers(0, 2, size=M, dtype=int)
    r = encode(G, m, snr) # noisy codeword
    original_codeword = (G.astype(int) @ m) % 2 # original codeword

    x = decode(H, r, snr) # decoded codeword, BP decoding
    m_p = get_message(G, x) # retrieve original message

    np.savetxt(f"{save_path}/H.txt", H, fmt="%d")
    np.savetxt(f"{save_path}/G.txt", G, fmt="%d")
    np.savetxt(f"{save_path}/original_message.txt", m, fmt="%d")
    np.savetxt(f"{save_path}/received_codeword.txt", r, fmt="%.3f")
    np.savetxt(f"{save_path}/original_codeword.txt", original_codeword, fmt="%d")
    # assert abs(x - m).sum() == 0 # check if decoding was successful


def ldpc_ber(n=32, d_v=4, d_c=8, snr_db=5.0, trials=1000, systematic=True, sparse=True, seed=None):
    """
    Compute message and codeword BER for an LDPC code over AWGN at a single SNR.

    - n: codeword length
    - d_v: variable-node degree (1s per column in H)
    - d_c: check-node degree (1s per row in H)
    - snr_db: SNR in dB
    - trials: number of Monte-Carlo trials
    - systematic: if true G = [I | P] (I = unit matrix)
    - sparse: if true use sparse matrix representation, else normal numpy arrays; we might want dense for Ising test
    - seed: numpy RNG seed for reproducibility
    """
    if seed is not None:
        np.random.seed(seed)

    H, G = make_ldpc(n, d_v, d_c, systematic=systematic, sparse=sparse)
    m = G.shape[1]  # message length

    msg_bit_errors = 0
    cw_bit_errors = 0
    msg_frame_errors = 0
    cw_frame_errors = 0

    for _ in range(trials):
        # random message
        v = np.random.default_rng(seed if seed > 0 else None).integers(0, 2, size=m, dtype=int)
        print("DEBUG: message v:", v)

        # channel output (noisy codeword)
        y = encode(G, v, snr_db)

        # decode to binary codeword d (0/1)
        d = decode(H, y, snr_db, maxiter=3000)
        d = np.asarray(d, dtype=int)

        # retrieve message x from decoded codeword
        x = get_message(G, d)
        x = np.asarray(x, dtype=int)

        # transmitted binary codeword from G and v
        c = (G @ v) % 2
        c = np.asarray(c, dtype=int)

        # errors
        msg_errs = np.count_nonzero(x != v)
        cw_errs = np.count_nonzero(d != c)

        msg_bit_errors += msg_errs
        cw_bit_errors += cw_errs
        if msg_errs > 0:
            msg_frame_errors += 1
        if cw_errs > 0:
            cw_frame_errors += 1

    msg_ber = msg_bit_errors / (m * trials)
    cw_ber = cw_bit_errors / (n * trials)
    msg_fer = msg_frame_errors / trials
    cw_fer = cw_frame_errors / trials

    return {
        "n": n, "m": m, "rate": m / n,
        "snr_db": snr_db, "trials": trials,
        "message_BER": msg_ber, "codeword_BER": cw_ber,
        "message_FER": msg_fer, "codeword_FER": cw_fer,
    }


def has_converged(H, d):
    # Check parity constraints: H @ d % 2 == 0
    s = (H @ d) % 2
    return np.all(s == 0)

def decode_with_retry(H, y, snr_db, maxiter_seq=(50, 150, 300)):
    """
    Try decoding with increasing maxiter until parity checks pass or we exhaust attempts.
    Returns (d, converged, tried_iters)
    """
    d = None
    converged = False
    tried = []
    for it in maxiter_seq:
        # Many pyldpc versions accept maxiter and log (to reduce console spam)
        d = decode(H, y, snr_db, maxiter=it).astype(int)
        tried.append(it)
        if has_converged(H, d):
            converged = True
            break
    return d, converged, tried

def ldpc_ber_with_retry():
    n = 64
    d_v = 4
    d_c = 8
    snr = 4.0  # dB
    trials = 1000
    rng = np.random.default_rng(123)

    H, G = make_ldpc(n, d_v, d_c, systematic=True, sparse=True)
    k = G.shape[1]

    msg_bit_errors = 0
    cw_bit_errors = 0
    msg_frame_errors = 0
    cw_frame_errors = 0
    nonconv_count = 0

    for _ in range(trials):
        v = rng.integers(0, 2, size=k)
        y = encode(G, v, snr)  # noisy codeword (BPSK+AWGN handled by pyldpc)

        # Use increased iterations and a fallback attempt
        d, converged, tried = decode_with_retry(H, y, snr, maxiter_seq=(100, 300, 600))
        if not converged:
            nonconv_count += 1

        x = get_message(G, d).astype(int)
        c = (G @ v) % 2

        msg_errs = np.count_nonzero(x != v)
        cw_errs = np.count_nonzero(d != c)

        msg_bit_errors += msg_errs
        cw_bit_errors += cw_errs
        msg_frame_errors += int(msg_errs > 0)
        cw_frame_errors += int(cw_errs > 0)

    stats = {
        "n": n,
        "m": H.shape[0],
        "rate": k / n,
        "snr_db": snr,
        "trials": trials,
        "message_BER": msg_bit_errors / (k * trials),
        "codeword_BER": cw_bit_errors / (n * trials),
        "message_FER": msg_frame_errors / trials,
        "codeword_FER": cw_frame_errors / trials,
        "non_converged_frames": nonconv_count,
    }
    print(stats)

if __name__ == "__main__":
    # main()

    # stats = ldpc_ber(n=64, d_v=4, d_c=8, snr_db=4.0, trials=1000, seed=42)
    # print(stats)

    simple_ldpc_example(n=16, d_v=4, d_c=8, snr=4.0)
