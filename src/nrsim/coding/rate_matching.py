"""LDPC rate matching and its inverse, 3GPP TS 38.212 Section 5.4.2 (one code block).

Bit selection (5.4.2.1)
    The circular buffer is d_0 .. d_{N_cb - 1}, d_k = c_{k + 2 Z_c} (the first 2 Z_c systematic bits
    are punctured). Starting at k0(rv) the buffer is read circularly, skipping filler bits, until
    E bits are collected; if E exceeds the bits in the buffer they repeat. For BG2, Table 5.4.2.1-2:

        rv 0: 0
        rv 1: floor(13 N_cb / (50 Z_c)) Z_c
        rv 2: floor(25 N_cb / (50 Z_c)) Z_c
        rv 3: floor(43 N_cb / (50 Z_c)) Z_c

    Limited-buffer rate matching is not modelled (I_LBRM = 0, so N_cb = N = 50 Z_c).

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

K0_NUMERATOR_BG2 = {0: 0, 1: 13, 2: 25, 3: 43}


def k0(code: LDPCCode, rv: int, n_cb: int | None = None) -> int:
    n_cb = code.n if n_cb is None else n_cb
    if rv not in K0_NUMERATOR_BG2:
        raise ValueError("rv must be 0, 1, 2 or 3")
    return (K0_NUMERATOR_BG2[rv] * n_cb // (50 * code.zc)) * code.zc


@lru_cache(maxsize=256)
def _selection(code: LDPCCode, e: int, rv: int, qm: int) -> np.ndarray:
    """Index into the full 52 Z_c word of every transmitted bit f_0 .. f_{E-1}."""
    if e <= 0 or e % qm:
        raise ValueError(f"E = {e} must be a positive multiple of Q_m = {qm}")
    n_cb = code.n
    offset = N_PUNCTURED_COLS * code.zc
    order = (k0(code, rv, n_cb) + np.arange(n_cb)) % n_cb           # buffer positions, circular
    word = order + offset                                           # d_k = c_{k + 2 Z_c}
    word = word[(word < code.filler_slice.start) | (word >= code.filler_slice.stop)]  # skip <NULL>
    e_idx = np.resize(word, e)                                      # repeats if E > buffer
    return e_idx.reshape(qm, e // qm).T.reshape(-1)                 # 5.4.2.2 interleaver


def rate_match(code: LDPCCode, codeword: np.ndarray, e: int, rv: int = 0, qm: int = 2) -> np.ndarray:
    """Full code words (..., 52 Z_c) -> the E transmitted bits (..., E), ready for the QAM mapper."""
    return np.asarray(codeword)[..., _selection(code, e, rv, qm)]


def rate_recover(code: LDPCCode, llr: np.ndarray, rv: int = 0, qm: int = 2,
                 combine_with: np.ndarray | None = None) -> np.ndarray:
    """LLRs of the E received bits (B, E) -> decoder input (B, 52 Z_c).

    ``combine_with`` is the output of an earlier call for the same code block (HARQ soft combining):
    the new LLRs are added to it.
    """
    llr = np.atleast_2d(np.asarray(llr, dtype=float))
    idx = _selection(code, llr.shape[1], rv, qm)
    if combine_with is None:
        out = np.zeros((llr.shape[0], code.n_full))
        out[:, code.filler_slice] = KNOWN_LLR
    else:
        out = np.array(combine_with, dtype=float, copy=True)
    np.add.at(out, (slice(None), idx), llr)
    return out
