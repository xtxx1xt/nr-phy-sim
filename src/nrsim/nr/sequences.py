"""Pseudo-random (Gold) sequence of 3GPP TS 38.211 Section 5.2.1.

    x1(n+31) = (x1(n+3) + x1(n)) mod 2,                       x1(0) = 1, x1(1..30) = 0
    x2(n+31) = (x2(n+3) + x2(n+2) + x2(n+1) + x2(n)) mod 2,   sum_i x2(i) 2^i = c_init
    c(n)     = (x1(n + Nc) + x2(n + Nc)) mod 2,               Nc = 1600

Used by DMRS, PT-RS, CSI-RS and scrambling. Both recursions only look 3 steps back from the
31-step-old value, so 28 new values can be produced per numpy step instead of one per Python loop.
"""

from __future__ import annotations

import numpy as np

NC = 1600
_STEP = 28  # largest block for which every input of the recursion is already known


def _lfsr(init: np.ndarray, taps: tuple[int, ...], length: int) -> np.ndarray:
    x = np.zeros(length + 31 + _STEP, dtype=np.uint8)
    x[:31] = init
    for n in range(0, length, _STEP):
        acc = x[n : n + _STEP].copy()
        for t in taps:
            acc ^= x[n + t : n + t + _STEP]
        x[n + 31 : n + 31 + _STEP] = acc
    return x[: length + 31]


_X1_CACHE: np.ndarray | None = None


def _x1(length: int) -> np.ndarray:
    """x1 does not depend on c_init, so it is generated once and extended when needed."""
    global _X1_CACHE
    if _X1_CACHE is None or _X1_CACHE.size < length:
        init = np.zeros(31, dtype=np.uint8)
        init[0] = 1
        _X1_CACHE = _lfsr(init, (3,), max(length, 1 << 14))
    return _X1_CACHE[:length]


def gold_sequence(c_init: int, length: int) -> np.ndarray:
    """c(0), ..., c(length-1) as uint8 bits."""
    if not 0 <= c_init < 2**31:
        raise ValueError("c_init must be in [0, 2^31)")
    init2 = ((c_init >> np.arange(31)) & 1).astype(np.uint8)
    n = NC + length
    x1 = _x1(n)
    x2 = _lfsr(init2, (1, 2, 3), n)[:n]
    return x1[NC:n] ^ x2[NC:n]
