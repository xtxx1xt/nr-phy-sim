"""MIMO TDL channel with antenna correlation (Kronecker model of the 3GPP performance tests).

Correlation (uniform linear arrays; TS 36.101 Annex B.2.3, taken over by TS 38.101-4 Annex B.2.3)
    Antennas at normalised positions p = 0 .. 1 (first to last) have the correlation  rho^((p_i - p_j)^2),
    so rho is the correlation of the two *outermost* antennas: for 4 antennas the neighbours have rho^(1/9).
    rho = alpha at the gNB, beta at the UE. Levels: low (0, 0), medium (0.3, 0.9), high (0.9, 0.9).

    R_spat = R_gNB kron R_UE = E[vec(H) vec(H)^H],   vec stacks the columns of H (Nr x Nt), downlink.

    The specification tabulates R_spat with 4 digits. Where rounding makes it indefinite it tabulates
    (R_spat + a I) / (1 + a) instead, with a = 0.00010 or 0.00012 (``_PSD_FIX``).
    Combinations that the specification does not list and that rounding would break (1x4, say) use the exact matrix.
    This is no detail: exact 4x4 correlation matrices have eigenvalues down to 1e-11, so a and the rounding decide how
    much is left in the weakest directions, which is what a ZF receiver lives on.

Channel
    Every tap of the TDL model gets an Nr x Nt matrix of independent Jakes fading processes, coloured by
    R_spat^(1/2). All taps share R_spat, so H(f) has it at every subcarrier. Power: E|H_rt|^2 = 1 for every
    antenna pair; splitting the transmit power over the layers is up to the transmitter.

    The tap gains are evaluated on the coarse time grid of ``TDLChannel.sample_gains`` and interpolated linearly
    between its points. By linearity the output is the same interpolation between the outputs of the channels frozen
    at the grid points, which takes a few FFTs instead of one tap-gain matrix per sample.
"""

from __future__ import annotations

import numpy as np

from ..nr.numerology import Carrier
from .tdl import TDLChannel, TDLModel

CORRELATION_LEVELS = {"low": (0.0, 0.0), "medium": (0.3, 0.9), "high": (0.9, 0.9)}      # (alpha gNB, beta UE)
_PSD_FIX = {("high", 4, 2): 1.0e-4, ("high", 4, 4): 1.2e-4, ("medium", 2, 4): 1.0e-4, ("medium", 4, 4): 1.2e-4}


def antenna_correlation(n: int, rho: float) -> np.ndarray:
    """(n, n) correlation matrix of a uniform linear array whose outermost antennas have correlation rho."""
    if n < 1 or not 0.0 <= rho < 1.0:
        raise ValueError("need n >= 1 and 0 <= rho < 1")
    if n == 1 or rho == 0.0:
        return np.eye(n)
    p = np.arange(n) / (n - 1)
    return rho ** ((p[:, None] - p[None, :]) ** 2)


def spatial_correlation(level: str, n_tx: int, n_rx: int) -> np.ndarray:
    """R_spat (Nt Nr x Nt Nr) of a 3GPP correlation level for the downlink, 4 digits as tabulated."""
    if level not in CORRELATION_LEVELS:
        raise ValueError(f"correlation level must be one of {list(CORRELATION_LEVELS)}")
    alpha, beta = CORRELATION_LEVELS[level]
    R = np.kron(antenna_correlation(n_tx, alpha), antenna_correlation(n_rx, beta))
    a = _PSD_FIX.get((level, n_tx, n_rx), 0.0)
    table = np.round((R + a * np.eye(len(R))) / (1.0 + a), 4)
    return table if np.linalg.eigvalsh(table)[0] >= -1e-12 else R


def matrix_sqrt(R: np.ndarray) -> np.ndarray:
    """Hermitian square root of a positive semi-definite matrix."""
    w, v = np.linalg.eigh(R)
    if w[0] < -1e-9 * w[-1]:
        raise ValueError(f"correlation matrix is not positive semi-definite (smallest eigenvalue {w[0]:.2e})")
    return (v * np.sqrt(np.maximum(w, 0.0))) @ v.conj().T


class MimoTDLChannel:
    """One random realisation of an Nr x Nt TDL channel; ``correlation`` is R_spat (None: independent antennas)."""

    def __init__(self, model: TDLModel, sample_rate: float, rng: np.random.Generator, n_rx: int, n_tx: int,
                 correlation: np.ndarray | None = None, filter_half_length: int = 8):
        self.model, self.fs, self.n_rx, self.n_tx = model, float(sample_rate), n_rx, n_tx
        # white fading processes in the order of vec(H): receive antennas run fastest
        self._links = [TDLChannel(model, sample_rate, rng, filter_half_length) for _ in range(n_rx * n_tx)]
        self.filters, self.filter_delay = self._links[0].filters, filter_half_length
        if correlation is None:
            correlation = np.eye(n_rx * n_tx)
        if np.shape(correlation) != (n_rx * n_tx,) * 2:
            raise ValueError(f"correlation must be {n_rx * n_tx} x {n_rx * n_tx}")
        self._root = matrix_sqrt(correlation)

    def gains_at(self, t: np.ndarray) -> np.ndarray:
        """Correlated tap gains (len(t), P, Nr, Nt) at times t (seconds)."""
        white = np.stack([link.gains_at(t) for link in self._links], axis=-1)          # (T, P, Nr Nt)
        g = white @ self._root.T
        return g.reshape(*g.shape[:2], self.n_tx, self.n_rx).swapaxes(-1, -2)

    def _time_grid(self, n_samples: int) -> tuple[np.ndarray, int]:
        """Sample indices of the grid (the fastest sinusoid turns by at most 0.05 rad per step) and its step."""
        fd = self.model.max_doppler_hz
        step = n_samples if fd == 0 else min(max(1, int(0.05 / (2 * np.pi * fd) * self.fs)), n_samples)
        return np.arange(0, n_samples + step, step), step

    def __call__(self, x: np.ndarray, t0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Send x (Nt, N) through the channel from time t0; returns y (Nr, N) and the grid gains for
        :meth:`frequency_response`."""
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[0] != self.n_tx:
            raise ValueError(f"x must have shape ({self.n_tx}, N)")
        n = x.shape[1]
        grid, step = self._time_grid(n)
        gains = self.gains_at(t0 + grid / self.fs)                                      # (G, P, Nr, Nt)
        nfft = 1 << int(np.ceil(np.log2(n + self.filters.shape[1])))
        X, S = np.fft.fft(x, nfft), np.fft.fft(self.filters, nfft, axis=1)
        y = np.zeros((self.n_rx, n), dtype=complex)
        ramp = np.arange(n) / step
        for i, g in enumerate(gains):                      # output of the frozen channel, times its hat function
            lo, hi = max(0, grid[i] - step), min(n, grid[i] + step)
            if lo >= hi:
                continue
            H = np.tensordot(g, S, axes=(0, 0))                                         # (Nr, Nt, nfft)
            frozen = np.fft.ifft(np.einsum("rtf,tf->rf", H, X))
            y[:, lo:hi] += np.maximum(1.0 - np.abs(ramp[lo:hi] - i), 0.0) * frozen[:, lo:hi]
        return y, gains

    def frequency_response(self, gains: np.ndarray, carrier: Carrier, slot: int = 0) -> np.ndarray:
        """Ideal CSI (n_sc, 14, Nr, Nt) of a slot sent through ``__call__``: gains averaged over each FFT window."""
        N = carrier.fft_size
        if self.filters.shape[1] > N:
            raise ValueError("channel longer than the FFT size")
        grid, step = self._time_grid(carrier.slot_samples(slot))
        starts = carrier.symbol_starts(slot) + carrier.cp_lengths(slot)
        pos = (starts[:, None] + np.arange(N)) / step                                   # (14, N)
        w = np.stack([np.maximum(1.0 - np.abs(pos - i), 0.0).mean(axis=1) for i in range(grid.size)], axis=1)
        g_mean = np.tensordot(w, gains, axes=(1, 0))                                    # (14, P, Nr, Nt)
        S = np.fft.fft(self.filters, N, axis=1)[:, carrier.fft_bins]                    # (P, n_sc)
        return np.einsum("pk,lprt->klrt", S, g_mean, optimize=True)
