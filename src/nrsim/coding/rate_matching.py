"""LDPC rate matching and its inverse, 3GPP TS 38.212 Section 5.4.2 (one code block).

Bit selection (5.4.2.1)
    The circular buffer is d_0 .. d_{N_cb - 1}, d_k = c_{k + 2 Z_c} (the first 2 Z_c systematic bits
    are punctured). Starting at k0(rv) the buffer is read circularly, skipping filler bits, until
    E bits are collected; if E exceeds the bits in the buffer they repeat. Table 5.4.2.1-2 gives
    k0 = floor(m N_cb / N) Z_c with N = 66 Z_c (BG1) or 50 Z_c (BG2) and

        rv             0    1    2    3
        m for BG1      0   17   33   56
        m for BG2      0   13   25   43

    (m N_cb / N is written m N_cb / (66 Z_c) in the table). By default the buffer holds the whole
    code word, N_cb = N. The DL-SCH always limits it (I_LBRM = 1, Section 7.2.5) to
    N_cb = min(N, N_ref), N_ref = floor(TBS_LBRM / (C 2/3)): pass ``n_cb = limited_buffer_size(...)``.
    TBS_LBRM, the largest transport block of the carrier (38.214 Section 5.1.3.2), is the caller's.

Bit interleaving (5.4.2.2)
    f_{i + j Q_m} = e_{i E/Q_m + j},  i < Q_m, j < E/Q_m: the e sequence is written row-wise into
    Q_m rows and read column-wise, so consecutive bits of one QAM symbol come from E/Q_m apart and
    systematic bits land on the better-protected (more significant) label bits.

Rate recovery is the transpose: received LLRs are added back at the buffer positions they came
from (repetitions and HARQ retransmissions combine by addition), punctured and never-sent bits get
LLR 0, filler bits a large positive LLR (known zeros).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .ldpc import KNOWN_LLR, N_PUNCTURED_COLS, LDPCCode

K0_NUMERATOR = {1: (0, 17, 33, 56), 2: (0, 13, 25, 43)}      # Table 5.4.2.1-2, by base graph and rv


def k0(code: LDPCCode, rv: int, n_cb: int | None = None) -> int:
    n_cb = code.n if n_cb is None else n_cb
    if rv not in (0, 1, 2, 3):
        raise ValueError("rv must be 0, 1, 2 or 3")
    return (K0_NUMERATOR[code.bg][rv] * n_cb // code.n) * code.zc


def limited_buffer_size(code: LDPCCode, tbs_lbrm: int, n_blocks: int = 1) -> int:
    """N_cb = min(N, floor(TBS_LBRM / (C R_LBRM))) with R_LBRM = 2/3 (Section 5.4.2.1)."""
    return min(code.n, 3 * int(tbs_lbrm) // (2 * int(n_blocks)))


@lru_cache(maxsize=256)
def _selection(code: LDPCCode, e: int, rv: int, qm: int, n_cb: int | None = None) -> np.ndarray:
    """Index into the full code word of every transmitted bit f_0 .. f_{E-1}."""
    if e <= 0 or e % qm:
        raise ValueError(f"E = {e} must be a positive multiple of Q_m = {qm}")
    n_cb = code.n if n_cb is None else n_cb
    if not 0 < n_cb <= code.n:
        raise ValueError(f"N_cb = {n_cb} must be in 1..N = {code.n}")
    offset = N_PUNCTURED_COLS * code.zc
    order = (k0(code, rv, n_cb) + np.arange(n_cb)) % n_cb           # buffer positions, circular
    word = order + offset                                           # d_k = c_{k + 2 Z_c}
    word = word[(word < code.filler_slice.start) | (word >= code.filler_slice.stop)]  # skip <NULL>
    e_idx = np.resize(word, e)                                      # repeats if E > buffer
    return e_idx.reshape(qm, e // qm).T.reshape(-1)                 # 5.4.2.2 interleaver


def rate_match(code: LDPCCode, codeword: np.ndarray, e: int, rv: int = 0, qm: int = 2,
               n_cb: int | None = None) -> np.ndarray:
    """Full code words (..., N + 2 Z_c) -> the E transmitted bits (..., E), ready for the QAM mapper."""
    return np.asarray(codeword)[..., _selection(code, e, rv, qm, n_cb)]


def rate_recover(code: LDPCCode, llr: np.ndarray, rv: int = 0, qm: int = 2,
                 combine_with: np.ndarray | None = None, n_cb: int | None = None) -> np.ndarray:
    """LLRs of the E received bits (B, E) -> decoder input (B, N + 2 Z_c).

    ``combine_with`` is the output of an earlier call for the same code block (HARQ soft combining):
    the new LLRs are added to it.
    """
    llr = np.atleast_2d(np.asarray(llr, dtype=float))
    idx = _selection(code, llr.shape[1], rv, qm, n_cb)
    if combine_with is None:
        out = np.zeros((llr.shape[0], code.n_full))
        out[:, code.filler_slice] = KNOWN_LLR
    else:
        out = np.array(combine_with, dtype=float, copy=True)
    np.add.at(out, (slice(None), idx), llr)
    return out
