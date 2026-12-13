"""QAM modulation and soft demodulation following 3GPP TS 38.211 Section 5.1.

Bit-to-symbol mapping
---------------------
38.211 defines QPSK, 16QAM, 64QAM and 256QAM with a nested formula in which the
even-indexed bits (b0, b2, ...) set the in-phase amplitude and the odd-indexed
bits (b1, b3, ...) set the quadrature amplitude, e.g. for 16QAM

    d = [(1-2b0)(2-(1-2b2)) + j(1-2b1)(2-(1-2b3))] / sqrt(10).

Each axis is therefore an independent Gray-labelled PAM with L = 2**q levels
(q = bits per axis). The module builds that per-axis table once and uses it for
both mapping and demapping.

LLR convention
--------------
    LLR(b) = ln P(b=0 | y) / P(b=1 | y)

so a positive LLR favours bit 0 and the hard decision is ``llr < 0``. The noise
model is y = x + n with n ~ CN(0, N0), i.e. variance N0/2 per real dimension.

Because the mapping is separable, the exact log-MAP and max-log LLR of an
I-bit depend only on Re(y) (likewise Q-bits on Im(y)). Demapping per axis is
exact, not an approximation, and costs O(N * sqrt(M)) instead of O(N * M).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp

BITS_PER_SYMBOL = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8}


def bits_per_symbol(name: str) -> int:
    try:
        return BITS_PER_SYMBOL[name.upper()]
    except KeyError as exc:
        raise ValueError(f"unknown modulation {name!r}; choose from {list(BITS_PER_SYMBOL)}") from exc


@dataclass(frozen=True)
class _AxisTable:
    q: int                 # bits per axis
    bits: np.ndarray       # (L, q) int8, row i holds the axis bits (c0 ... c_{q-1}) of label i
    amp: np.ndarray        # (L,) float, normalised amplitude of label i
    scale: float           # normalisation factor applied to the integer amplitudes


def _axis_amplitude(c: np.ndarray) -> np.ndarray:
    """Integer amplitude of the 38.211 nested formula on one axis.

    ``c`` has shape (..., q) with the axis bits c0 ... c_{q-1}
    (= b0, b2, b4, ... for I and b1, b3, b5, ... for Q).

        q=1: s0
        q=2: s0 (2 - s1)
        q=3: s0 (4 - s1 (2 - s2))
        q=4: s0 (8 - s1 (4 - s2 (2 - s3)))      with s_k = 1 - 2 c_k
    """
    s = 1 - 2 * c.astype(np.int64)
    q = c.shape[-1]
    if q == 1:
        return s[..., 0]
    v = 2 - s[..., q - 1]
    for k in range(q - 2, 0, -1):
        v = 2 ** (q - k) - s[..., k] * v
    return s[..., 0] * v


@lru_cache(maxsize=None)
def _axis_table(name: str) -> _AxisTable:
    m = bits_per_symbol(name)
    q = m // 2
    labels = np.arange(2**q)
    # label -> bits with c0 as the most significant bit
    bits = ((labels[:, None] >> np.arange(q - 1, -1, -1)) & 1).astype(np.int8)
    levels = 2**q
    scale = 1.0 / np.sqrt(2.0 * (levels**2 - 1) / 3.0)   # unit average symbol energy
    amp = _axis_amplitude(bits) * scale
    bits.setflags(write=False)
    amp.setflags(write=False)
    return _AxisTable(q=q, bits=bits, amp=amp, scale=scale)


def constellation(name: str) -> tuple[np.ndarray, np.ndarray]:
    """All 2**m points and their bit labels.

    Returns ``(points, labels)`` with ``points`` of shape (2**m,) and ``labels`` of
    shape (2**m, m), ordered so that label row i is the binary expansion of i
    with b0 as the most significant bit. Useful for brute-force reference
    demappers and, later, for sphere / K-best MIMO detectors.
    """
    m = bits_per_symbol(name)
    idx = np.arange(2**m)
    labels = ((idx[:, None] >> np.arange(m - 1, -1, -1)) & 1).astype(np.int8)
    return modulate(labels.reshape(-1), name), labels


def modulate(bits: np.ndarray, name: str) -> np.ndarray:
    """Map a flat bit array (length a multiple of m) to complex symbols."""
    m = bits_per_symbol(name)
    bits = np.asarray(bits)
    if bits.ndim != 1 or bits.size % m:
        raise ValueError(f"expected a 1-D bit array with length divisible by {m}, got shape {bits.shape}")
    tab = _axis_table(name)
    b = bits.reshape(-1, m)
    weights = 1 << np.arange(tab.q - 1, -1, -1)
    i_label = b[:, 0::2] @ weights
    q_label = b[:, 1::2] @ weights
    return tab.amp[i_label] + 1j * tab.amp[q_label]


def demodulate(y: np.ndarray, name: str, n0, method: str = "maxlog") -> np.ndarray:
    """Soft-demap symbols to bit LLRs.

    Parameters
    ----------
    y : complex array, shape (N,)
    name : modulation name, e.g. "16QAM"
    n0 : noise variance per complex symbol. Scalar, or shape (N,) for a
        per-symbol effective noise (e.g. after MMSE equalisation).
    method : "maxlog" or "logmap"

    Returns
    -------
    float array of shape (N * m,), ordered b0, b1, ... per symbol.
    """
    m = bits_per_symbol(name)
    tab = _axis_table(name)
    y = np.asarray(y).reshape(-1)
    n0 = np.broadcast_to(np.asarray(n0, dtype=float), y.shape)[:, None]
    if method not in ("maxlog", "logmap"):
        raise ValueError("method must be 'maxlog' or 'logmap'")

    llr = np.empty((y.size, m))
    for axis, comp in enumerate((y.real, y.imag)):
        metric = -((comp[:, None] - tab.amp[None, :]) ** 2) / n0      # (N, L) log-likelihoods
        for k in range(tab.q):
            zero = tab.bits[:, k] == 0
            if method == "maxlog":
                l0 = metric[:, zero].max(axis=1)
                l1 = metric[:, ~zero].max(axis=1)
            else:
                l0 = logsumexp(metric[:, zero], axis=1)
                l1 = logsumexp(metric[:, ~zero], axis=1)
            llr[:, 2 * k + axis] = l0 - l1
    return llr.reshape(-1)


def hard_decision(llr: np.ndarray) -> np.ndarray:
    """Bits from LLRs under the ln P(0)/P(1) convention."""
    return (np.asarray(llr) < 0).astype(np.int8)
