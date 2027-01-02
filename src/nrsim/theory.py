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

Fading: a code block whose symbols see the gains h_1 .. h_S is a code over parallel channels, so C and V
add up over the symbols it occupies (``bler_parallel_channels``):

    eps(h) ~= Q( (sum C(|h_i|^2 SNR) - k + 0.5 log2 n) / sqrt(sum V(|h_i|^2 SNR)) ).

Averaged over the channel this is the outage probability with a finite-blocklength correction. For 16QAM
and above C and V are those of bit-interleaved coded modulation (G. Caire, G. Taricco, E. Biglieri,
"Bit-interleaved coded modulation," IEEE Trans. Inf. Theory, vol. 44, no. 3, 1998): the information
density of a symbol is the sum over its label bits of 1 - log2(1 + exp(-+LLR)), LLR from the log-MAP
demapper. That is what a receiver which demaps once and then decodes bits can use.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erfc, exp1, logsumexp, ndtr

from .modulation import _axis_table, bits_per_symbol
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


def bicm_capacity_dispersion(esn0_db, name: str, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """C (bit/symbol) and V (bit^2/symbol) of Gray QAM with bitwise log-MAP demapping, in AWGN at Es/N0.

    I and Q are independent PAM channels, so both values are twice those of one axis.
    """
    tab = _axis_table(name.upper())
    z, w = np.polynomial.hermite_e.hermegauss(n_points)
    w = w / np.sqrt(2.0 * np.pi) / tab.amp.size                          # noise and equiprobable labels
    snr = np.atleast_1d(db2lin(esn0_db)).astype(float)
    c, v = np.empty(snr.size), np.empty(snr.size)
    for i, g in enumerate(snr):
        y = tab.amp[:, None] + z[None, :] * np.sqrt(0.5 / g)             # (label sent, noise)
        metric = -((y[..., None] - tab.amp) ** 2) * g                    # (label sent, noise, label)
        total = logsumexp(metric, axis=-1)
        dens = np.zeros_like(y)
        for k in range(tab.q):                                           # 1 + log2 P(sent bit | y)
            for b in (0, 1):
                sel = tab.bits[:, k] == b
                dens[sel] += 1.0 + (logsumexp(metric[sel][..., sel], axis=-1) - total[sel]) / np.log(2.0)
        mean = float(np.sum(dens @ w))
        c[i], v[i] = 2.0 * mean, 2.0 * max(float(np.sum((dens**2) @ w)) - mean**2, 0.0)
    shape = np.shape(esn0_db)
    return (c.reshape(shape), v.reshape(shape)) if shape else (c[0], v[0])


@lru_cache(maxsize=None)
def _bicm_table(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(-50.0, 50.01, 0.1)
    return (x, *bicm_capacity_dispersion(x, name))


def bler_parallel_channels(snr: np.ndarray, sizes, k: int, name: str) -> float:
    """Normal-approximation error rate of a transport block over known per-symbol SNRs (linear).

    ``sizes`` are the coded bits E_r of its code blocks, which take the symbols of ``snr`` in order;
    each block carries ``k`` bits, and the transport block fails if any of them does.
    """
    m = bits_per_symbol(name)
    sizes = np.asarray(sizes, dtype=int)
    if sizes.sum() != m * np.size(snr):
        raise ValueError("the code blocks must fill the symbols exactly")
    x, c_tab, v_tab = _bicm_table(name.upper())
    snr_db = 10.0 * np.log10(np.maximum(np.asarray(snr, dtype=float).reshape(-1), 1e-30))
    starts = np.concatenate([[0], np.cumsum(sizes // m)[:-1]])
    c = np.add.reduceat(np.interp(snr_db, x, c_tab), starts)
    v = np.add.reduceat(np.interp(snr_db, x, v_tab), starts)
    ok = ndtr((c - k + 0.5 * np.log2(sizes)) / np.sqrt(np.maximum(v, 1e-300)))
    return float(1.0 - np.prod(ok))


# --- Shannon limits of a fading link ----------------------------------------------------------

def ergodic_capacity_rayleigh(snr_db) -> np.ndarray:
    """E[log2(1 + |h|^2 SNR)] in bits per symbol for Rayleigh fading with E|h|^2 = 1 and average SNR ``snr_db``.

    The mean throughput of a transmitter that matches its rate to every channel state, without adapting its power.
    """
    x = 1.0 / db2lin(snr_db)
    return np.exp(x) * exp1(x) / np.log(2.0)


def fixed_rate_throughput(capacity: np.ndarray) -> tuple[float, float]:
    """(throughput, rate) of the best single rate over blocks whose channels support ``capacity`` bits per symbol.

    A block whose channel does not support the rate R is lost (outage), so the throughput is R P(capacity >= R), largest at one of the
    observed values. This is the limit for a transmitter that knows the average SNR only.
    """
    c = np.sort(np.asarray(capacity, dtype=float).reshape(-1))
    throughput = c * (c.size - np.arange(c.size)) / c.size
    best = int(np.argmax(throughput))
    return float(throughput[best]), float(c[best])


# --- synchronisation --------------------------------------------------------------------------

def timing_crb(positions, energy_over_n0) -> np.ndarray:
    """Cramer-Rao bound on the timing of a known symbol with unknown phase, as a standard deviation in OFDM symbols.

    ``positions`` are the subcarriers it occupies with equal power, ``energy_over_n0`` its total energy over N0:
        var(tau) >= 1 / (2 E/N0 (2 pi)^2 beta^2),   beta^2 = variance of the positions.
    Multiply by the FFT size to get samples.
    """
    beta2 = np.var(np.asarray(positions, dtype=float))
    return 1.0 / np.sqrt(2.0 * np.asarray(energy_over_n0, dtype=float) * (2 * np.pi) ** 2 * beta2)


def cfo_cp_std(symbols, gain, n_fft: int, n0: float) -> float:
    """Standard deviation, in subcarriers, of the cyclic-prefix CFO estimate over AWGN.

    ``symbols`` lists (samples of the prefix used, power per subcarrier of that OFDM symbol) and ``gain`` the amplitude of
    the receive filter per subcarrier. The phase of P = sum r*[n] r[n+N] is disturbed by signal x noise (twice) and noise x
    noise. Both have the band of the filter, so neighbouring samples are correlated; with autocorrelations R_s and R_w

        var(arg P) = sum_d (L - |d|) Re[ R_s(d) R_w*(d) + |R_w(d)|^2 / 2 ] / (L R_s(0))^2     (one prefix of L samples).

    First order, for small errors. For white signals of SNR g it is 1 / (L g) + 1 / (2 L g^2).
    """
    g2 = np.abs(np.asarray(gain, dtype=float)) ** 2
    k = np.arange(g2.size)
    variance, amplitude = 0.0, 0.0
    for length, power in symbols:
        d = np.arange(-(length - 1), length)
        phase = np.exp(2j * np.pi * np.outer(d, k) / n_fft) / n_fft
        r_s, r_w = phase @ (g2 * np.asarray(power, dtype=float)), phase @ (g2 * n0)
        variance += float(np.sum((length - np.abs(d)) * (r_s * np.conj(r_w) + 0.5 * np.abs(r_w) ** 2).real))
        amplitude += length * float(np.sum(g2 * power)) / n_fft
    return float(np.sqrt(variance) / amplitude / (2 * np.pi))


def cfo_coefficient(q, cfo: float, n_fft: int) -> np.ndarray:
    """Gain from subcarrier k + q to subcarrier k of one OFDM symbol under a CFO of ``cfo`` subcarriers (q = 0: wanted signal).

        S(q) = 1/N sum_n exp(j 2 pi n (q + cfo) / N) = sin(pi (q + cfo)) / (N sin(pi (q + cfo) / N)) exp(j pi (q + cfo)(N-1)/N)

    The time axis starts at the first sample of the FFT window.
    """
    x = np.asarray(q, dtype=float) + cfo
    num, den = np.sin(np.pi * x), n_fft * np.sin(np.pi * x / n_fft)
    whole = np.abs(den) < 1e-12                                          # x is a multiple of N, where the ratio tends to +-1
    gain = np.where(whole, np.cos(np.pi * x) * np.cos(np.pi * x / n_fft), num / np.where(whole, 1.0, den))
    return gain * np.exp(1j * np.pi * x * (n_fft - 1) / n_fft)


def ici_power(cfo, n_fft: int | None = None, n_sc: int | None = None):
    """Inter-carrier interference over received signal power without CFO, for equal power on every subcarrier.

    Without further arguments the textbook value 1 - sinc^2(cfo), about pi^2 cfo^2 / 3: all N subcarriers used, N large.
    With ``n_fft`` and ``n_sc`` the value of each of the ``n_sc`` adjacent subcarriers; those at the edges have neighbours on
    one side only.
    """
    if n_fft is None:
        return 1.0 - np.sinc(np.asarray(cfo, dtype=float)) ** 2
    return ici_gains(float(cfo), n_fft, n_sc).sum(axis=1)


@lru_cache(maxsize=32)
def ici_gains(cfo: float, n_fft: int, n_sc: int) -> np.ndarray:
    """(n_sc, n_sc) power gains |S(m - k)|^2 from subcarrier m (column) to k (row), with a zero diagonal."""
    k = np.arange(n_sc)
    g = np.abs(cfo_coefficient(k[None, :] - k[:, None], cfo, n_fft)) ** 2
    np.fill_diagonal(g, 0.0)
    g.setflags(write=False)
    return g


def cfo_pilot_std(n_pilots: int, pilot_snr: float, distance: float) -> float:
    """Standard deviation, in subcarriers, of a CFO taken from the phase between two looks at ``n_pilots`` pilots.

    ``distance`` is the time between them in units of N samples. Same form as the cyclic-prefix estimator, whose distance is 1.
    """
    variance = 1.0 / (n_pilots * pilot_snr) + 1.0 / (2.0 * n_pilots * pilot_snr**2)
    return float(np.sqrt(variance) / (2.0 * np.pi * distance))
