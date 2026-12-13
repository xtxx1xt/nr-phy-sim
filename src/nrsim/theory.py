"""Closed-form reference curves used to validate the simulator.

Uncoded BER of Gray-labelled square M-QAM in AWGN uses the exact expression of
K. Cho and D. Yoon, "On the general BER expression of one- and two-dimensional
amplitude modulations," IEEE Trans. Commun., vol. 50, no. 7, 2002 (eq. 14-16).
The 38.211 constellations are Gray-labelled per axis, so the expression applies
directly.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc

from .modulation import bits_per_symbol
from .utils import db2lin


def ber_qam_awgn(ebn0_db, name: str) -> np.ndarray:
    """Exact bit error probability of Gray square M-QAM at the given Eb/N0 (dB)."""
    m = bits_per_symbol(name)
    M = 2**m
    sqrt_m = int(round(np.sqrt(M)))
    gamma_b = db2lin(ebn0_db)
    arg_scale = np.sqrt(3.0 * m * gamma_b / (2.0 * (M - 1)))

    k_max = int(np.log2(sqrt_m))
    pb = np.zeros_like(gamma_b, dtype=float)
    for k in range(1, k_max + 1):
        n_terms = int((1 - 2.0**-k) * sqrt_m)
        pk = np.zeros_like(pb)
        for i in range(n_terms):
            t = (i * 2 ** (k - 1)) // sqrt_m                       # floor(i 2^{k-1} / sqrt(M))
            w = (-1) ** t * (2 ** (k - 1) - np.floor(i * 2 ** (k - 1) / sqrt_m + 0.5))
            pk = pk + w * erfc((2 * i + 1) * arg_scale)
        pb = pb + pk / sqrt_m
    return pb / k_max


def ebn0_for_ber(target_ber: float, name: str, lo_db: float = -10.0, hi_db: float = 45.0) -> float:
    """Eb/N0 (dB) at which the theoretical BER equals ``target_ber``."""
    if not 0.0 < target_ber < 0.5:
        raise ValueError("target_ber must be in (0, 0.5)")
    f = lambda x: np.log(np.maximum(ber_qam_awgn(x, name), 1e-300)) - np.log(target_ber)  # noqa: E731
    return brentq(f, lo_db, hi_db, xtol=1e-6)


def snr_gap_db(measured_ber: float, ebn0_db: float, name: str) -> float:
    """Horizontal distance (dB) between a simulated point and the theory curve.

    Positive means the simulation needs more Eb/N0 than theory for the same BER
    (i.e. it performs worse). Returns NaN when the BER is 0 or >= 0.5.
    """
    if not 0.0 < measured_ber < 0.5:
        return float("nan")
    return float(ebn0_db - ebn0_for_ber(measured_ber, name))
