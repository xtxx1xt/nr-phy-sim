"""One-tap equalisers for SISO OFDM (one complex gain per resource element).

    y = h x + w,  w ~ CN(0, N0)

ZF:    x_hat = y / h                         -> x + w / h,  noise N0 / |h|^2
MMSE:  z = conj(h) y / (|h|^2 + N0)          -> beta x + noise,  beta = |h|^2 / (|h|^2 + N0)

The MMSE output is *biased* (it shrinks towards 0, which is what minimises E|z - x|^2). A QAM
demapper needs an unbiased input, so ``mmse`` divides by beta. After that the SISO MMSE output is
identical to ZF, with the same SINR |h|^2 / N0: for a single stream there is nothing for MMSE to
trade off. The difference appears with several streams (MIMO, week 2), where ZF inverts the whole
channel matrix and amplifies noise, while MMSE balances noise against inter-stream interference.

Both return ``(x_hat, n0_eff)``: the unbiased estimate and the noise variance to give the demapper.
"""

from __future__ import annotations

import numpy as np


def zf(y: np.ndarray, h: np.ndarray, n0) -> tuple[np.ndarray, np.ndarray]:
    return y / h, n0 / np.abs(h) ** 2


def mmse_biased(y: np.ndarray, h: np.ndarray, n0) -> tuple[np.ndarray, np.ndarray]:
    """The textbook MMSE estimate and its bias factor beta."""
    p = np.abs(h) ** 2
    return np.conj(h) * y / (p + n0), p / (p + n0)


def mmse(y: np.ndarray, h: np.ndarray, n0) -> tuple[np.ndarray, np.ndarray]:
    z, beta = mmse_biased(y, h, n0)
    sinr = np.abs(h) ** 2 / n0                    # = beta / (1 - beta)
    return z / beta, 1.0 / sinr


EQUALIZERS = {"zf": zf, "mmse": mmse}
