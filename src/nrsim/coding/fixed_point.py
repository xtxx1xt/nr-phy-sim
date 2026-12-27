"""Fixed-point number format of the min-sum decoder.

A decoder in hardware works on small integers. An LLR L is stored as the integer L / step, rounded to nearest and
saturated. Four numbers describe the whole data path:

    bits        width of the channel LLRs and of the check-to-variable messages, sign included.
                Range -M .. M with M = 2^(bits - 1) - 1; the code -M - 1 of two's complement stays unused, so that
                the format is symmetric and a magnitude needs bits - 1 bits.
    step        the LLR one integer step stands for. bits and step together fix the largest LLR, M * step.
    extra_bits  the posteriors L_v are sums of a channel LLR and up to 30 messages, so they get
                bits + extra_bits bits; two more is the common choice (e.g. Terrill et al., arXiv:2104.09480).
    llr_max     the largest channel LLR in steps, by default one less than the largest message. The scaling makes
                messages smaller than M: with 4 bits and alpha = 0.75 none exceeds 5. Most parity bits of the
                5G codes are in a single check. A channel LLR of -7 there would outvote its only message, so a
                wrong bit stays wrong, that check fails for good and early termination never happens.

One layer of the decoder (compare the module docstring of ldpc.py):

    Q_cv = L_v - R_cv                                       exact, one bit wider than L_v
    m1, m2 = the two smallest min(|Q_cv|, M)                the check node sees bits-wide inputs
    |R_cv| = max(round(alpha * m1 or m2) - beta, 0)         alpha in sixteenths, beta in whole steps
    L_v  = saturate(Q_cv + R_cv)                            to bits + extra_bits

Messages are only a few steps large, so the rounding of alpha * m matters. Halves round down: alpha = 0.75 is
(12 m + 7) >> 4 = (3 m + 1) >> 2, one addition and shifts, and maps 1, 2, 3, 4, .. to 1, 1, 2, 3, .. steps. Rounding
halves up leaves m = 2 unscaled, which is plain min-sum for the small messages that matter most; dropping the
fraction turns m = 1 into an erasure.

Filler bits are known zeros and start at the largest posterior. Repeated bits and HARQ retransmissions are added
before quantisation (``rate_recover`` works in floating point); a chip would add quantised LLRs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FixedPoint:
    """Number format of the fixed-point min-sum decoder, see the module docstring."""

    bits: int
    step: float
    extra_bits: int = 2
    llr_max: int | None = None

    def __post_init__(self):
        if not 2 <= self.bits <= 12:
            raise ValueError("bits must be 2..12, sign included")
        if not (np.isfinite(self.step) and self.step > 0):
            raise ValueError("step must be a positive number")
        if self.extra_bits < 0 or self.bits + self.extra_bits > 15:
            raise ValueError("extra_bits must not be negative, and bits + extra_bits at most 15")
        if self.llr_max is not None and not 1 <= self.llr_max <= self.msg_max:
            raise ValueError(f"llr_max must be 1..{self.msg_max}")

    @property
    def msg_max(self) -> int:           # M, the largest magnitude of this width
        return 2 ** (self.bits - 1) - 1

    @property
    def post_max(self) -> int:          # the largest posterior
        return 2 ** (self.bits + self.extra_bits - 1) - 1

    def channel_limit(self, alpha16: int, offset: int) -> int:
        """The largest channel LLR in steps: ``llr_max``, or one step below the largest message."""
        return self.llr_max or max(1, int(scale(self.msg_max, alpha16, offset)) - 1)

    def quantize(self, llr: np.ndarray, limit: int | None = None) -> np.ndarray:
        """LLRs -> integers in -limit .. limit (int16); the default limit is M."""
        limit = limit or self.msg_max
        return np.clip(np.rint(np.asarray(llr) / self.step), -limit, limit).astype(np.int16)


def scale(m, alpha16: int, offset: int):
    """Magnitude of a message from the minimum m, both in steps: alpha m to nearest, halves down, minus the offset."""
    return np.maximum(((alpha16 * m + 7) >> 4) - offset, 0)


def integer_rule(algorithm: str, alpha: float, beta: float, step: float) -> tuple[int, int]:
    """(alpha in sixteenths, beta in steps) of a min-sum variant."""
    if algorithm == "nms":
        alpha16 = round(16 * alpha)
        if not 0 <= alpha16 <= 16 or abs(16 * alpha - alpha16) > 1e-9:
            raise ValueError(f"alpha = {alpha:g}: the fixed-point decoder needs a multiple of 1/16 up to 1")
        return alpha16, 0
    if algorithm == "oms":
        offset = int(np.floor(beta / step + 0.5))
        if offset < 1:
            raise ValueError(f"beta = {beta:g} is less than half a step of {step:g}: that is plain min-sum")
        return 16, offset
    return 16, 0                        # "ms"


def check_node_fixed(q: np.ndarray, alpha16: int, offset: int, msg_max: int) -> np.ndarray:
    """Integer check-to-variable messages for checks along axis 0: q (d, ...) -> r (d, ...)."""
    mag = np.minimum(np.abs(q), msg_max)
    m1 = np.full(q.shape[1:], msg_max, dtype=q.dtype)
    m2 = m1.copy()
    for x in mag:                                       # running smallest and second smallest
        np.minimum(m2, np.maximum(m1, x), out=m2)
        np.minimum(m1, x, out=m1)
    m = np.where(mag == m1, m2, m1).astype(np.int32)
    m = scale(m, alpha16, offset).astype(q.dtype)
    neg = q < 0
    return np.where(neg ^ np.logical_xor.reduce(neg, axis=0), -m, m)
