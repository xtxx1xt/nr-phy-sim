"""Closed-form reference curves used to validate the simulator.

AWGN: uncoded BER of Gray-labelled square M-QAM uses the exact expression of
K. Cho and D. Yoon, "On the general BER expression of one- and two-dimensional
amplitude modulations," IEEE Trans. Commun., vol. 50, no. 7, 2002 (eq. 14-16).
The 38.211 constellations are Gray-labelled per axis, so the expression applies directly.

Rayleigh: with ideal CSI and a one-tap equaliser, every resource element of an OFDM link in
TDL fading sees a flat Rayleigh channel, so the average BER is the AWGN BER averaged over an
exponentially distributed instantaneous SNR:

    Pb(g) = integral_0^inf Pb_AWGN(x) exp(-x / g) / g dx,      g = average Eb/N0.

For QPSK this has the closed form 0.5 (1 - sqrt(g / (1 + g))) (used as a test of the integral).

Coded links: the best block error rate any code of k information bits and n binary channel uses
can reach is well approximated by the normal approximation of Y. Polyanskiy, H. V. Poor and
S. Verdu, "Channel coding rate in the finite blocklength regime," IEEE Trans. Inf. Theory,
vol. 56, no. 5, 2010 (eq. 296, with the 1/2 log2 n term they use for the BI-AWGN channel):

    eps ~= Q( (n C - k + 0.5 log2 n) / sqrt(n V) ),

C and V the capacity and dispersion of the binary-input AWGN channel (mean and variance of the
information density, by Gauss-Hermite quadrature). Gray QPSK is two independent BI-AWGN uses per
symbol, each at SNR = Es/N0, so n is the number of coded bits.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erfc, ndtr

from .modulation import bits_per_symbol
from .utils import db2lin


def _ber_qam_awgn_lin(gamma_b, name: str) -> np.ndarray:
    m = bits_per_symbol(name)
    M = 2**m
    sqrt_m = int(round(np.sqrt(M)))
    gamma_b = np.asarray(gamma_b, dtype=float)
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


def ber_qam_awgn(ebn0_db, name: str) -> np.ndarray:
    """Exact bit error probability of Gray square M-QAM at the given Eb/N0 (dB)."""
    return _ber_qam_awgn_lin(db2lin(ebn0_db), name)


def ber_qam_rayleigh(ebn0_db, name: str) -> np.ndarray:
    """Average BER of Gray square M-QAM in flat Rayleigh fading with ideal CSI (average Eb/N0 in dB)."""
    g_all = np.atleast_1d(db2lin(ebn0_db)).astype(float)
    out = np.empty_like(g_all)
    for i, g in enumerate(g_all):
        # substitute x = g u^2 so the sqrt behaviour of erfc near 0 becomes smooth
        f = lambda u: _ber_qam_awgn_lin(g * u * u, name) * np.exp(-u * u) * 2 * u  # noqa: E731
        out[i] = quad(f, 0.0, np.inf, epsabs=0.0, epsrel=1e-10, limit=200)[0]
    return out.reshape(np.shape(ebn0_db)) if np.ndim(ebn0_db) else out[0]


def ebn0_for_ber(target_ber: float, name: str, curve: Callable = ber_qam_awgn,
                 lo_db: float = -10.0, hi_db: float = 90.0) -> float:
    """Eb/N0 (dB) at which ``curve`` (default: AWGN) equals ``target_ber``."""
    if not 0.0 < target_ber < 0.5:
        raise ValueError("target_ber must be in (0, 0.5)")
    f = lambda x: np.log(np.maximum(curve(x, name), 1e-300)) - np.log(target_ber)  # noqa: E731
    return brentq(f, lo_db, hi_db, xtol=1e-6)


def snr_gap_db(measured_ber: float, ebn0_db: float, name: str, curve: Callable = ber_qam_awgn) -> float:
    """Horizontal distance (dB) between a simulated point and a theory curve.

    Positive means the simulation needs more Eb/N0 than theory for the same BER
    (i.e. it performs worse). Returns NaN when the BER is 0 or >= 0.5.
    """
    if not 0.0 < measured_ber < 0.5:
        return float("nan")
    return float(ebn0_db - ebn0_for_ber(measured_ber, name, curve))


# --------------------------------------------------------------- finite-blocklength reference


def biawgn_capacity_dispersion(snr_db, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Capacity C (bit/use) and dispersion V (bit^2/use) of BPSK x = +-1 in real AWGN, SNR = 1/sigma^2.

    Information density for x = +1: i(y) = 1 - log2(1 + exp(-2y/sigma^2)), y = 1 + sigma z.
    """
    z, w = np.polynomial.hermite_e.hermegauss(n_points)       # weight exp(-z^2/2)
    w = w / np.sqrt(2.0 * np.pi)
    snr = np.atleast_1d(db2lin(snr_db)).astype(float)
    sigma = 1.0 / np.sqrt(snr)[:, None]
    llr = 2.0 * (1.0 + sigma * z[None, :]) / sigma**2
    dens = 1.0 - np.logaddexp(0.0, -llr) / np.log(2.0)
    c = dens @ w
    v = (dens**2) @ w - c**2
    shape = np.shape(snr_db)
    return (c.reshape(shape), np.maximum(v, 0.0).reshape(shape)) if shape else (c[0], max(v[0], 0.0))


def bler_normal_approx(esn0_db, n: int, k: int, name: str = "QPSK") -> np.ndarray:
    """Normal-approximation block error rate of the best (n, k) binary code on Gray QPSK / AWGN."""
    if bits_per_symbol(name) != 2:
        raise ValueError("the BI-AWGN normal approximation applies to QPSK (two BPSK axes) only")
    c, v = biawgn_capacity_dispersion(esn0_db)
    arg = (n * c - k + 0.5 * np.log2(n)) / np.sqrt(np.maximum(n * v, 1e-300))
    return ndtr(-arg)


def esn0_for_bler_normal_approx(target_bler: float, n: int, k: int, name: str = "QPSK",
                                lo_db: float = -20.0, hi_db: float = 30.0) -> float:
    """Es/N0 (dB) at which ``bler_normal_approx`` equals ``target_bler``."""
    f = lambda x: np.log(np.maximum(bler_normal_approx(x, n, k, name), 1e-300)) - np.log(target_bler)  # noqa: E731
    return brentq(f, lo_db, hi_db, xtol=1e-6)
