"""DM-RS based channel estimation for one SISO PDSCH slot.

Least squares (LS) at the pilots
--------------------------------
On a DM-RS resource element the receiver knows what was sent (X_p), so

    H_LS = Y_p / X_p = H + W / X_p,     error variance N0 / |X_p|^2.

With two CDM groups without data the DM-RS is boosted by 3 dB (|X_p|^2 = 2), so the LS error
at a pilot is N0 / 2: NMSE = -(SNR per RE) - 3 dB. LS needs no knowledge of the channel
statistics, which is its strength; it also does nothing against noise, which is its weakness
(LMMSE, Day 6, fixes that).

Filling the grid
----------------
Frequency: DM-RS type 1 sits on every other subcarrier, so each DM-RS symbol is linearly
interpolated across subcarriers (real and imaginary parts; edge subcarriers take the nearest
pilot). Two subcarriers (60 kHz) are tiny against a coherence bandwidth of MHz, so linear
interpolation is nearly exact here.

Time: there are only a few DM-RS symbols per slot (l = 2 and 11 by default):
  * ``nearest``: every symbol copies the closest DM-RS symbol (no noise averaging, no tracking);
  * ``average``: every symbol uses the mean of all DM-RS symbols (halves the noise with two
    DM-RS symbols, but cannot follow a channel that changes within the slot);
  * ``linear``: straight line through the DM-RS symbols, extrapolated at the ends (follows
    Doppler, keeps the full noise of each DM-RS symbol).
Which one wins depends on SNR versus Doppler: exactly the trade-off the Day 5 experiment shows.

The receiver is assumed to know N0 (noise estimation comes later).
"""

from __future__ import annotations

import numpy as np

from ..nr import Carrier, PdschConfig, dmrs_grid

TIME_MODES = ("nearest", "average", "linear")


def ls_at_pilots(Y: np.ndarray, carrier: Carrier, pdsch: PdschConfig, slot: int):
    """LS estimates at the DM-RS REs.

    Returns ``(k, symbols, H)``: pilot subcarriers (shared by all DM-RS symbols), the DM-RS
    symbol indices, and H of shape (len(k), len(symbols)).
    """
    X = dmrs_grid(carrier, pdsch, slot)
    symbols = list(pdsch.dmrs.symbols)
    k = np.nonzero(X[:, symbols[0]])[0]
    H = Y[np.ix_(k, symbols)] / X[np.ix_(k, symbols)]
    return k, symbols, H


def interpolate_frequency(k_pilot: np.ndarray, h_pilot: np.ndarray, n_sc: int) -> np.ndarray:
    """Linear interpolation over subcarriers; h_pilot may be (n_pilot,) or (n_pilot, n_cols)."""
    k_all = np.arange(n_sc)
    h_pilot = np.asarray(h_pilot)
    if h_pilot.ndim == 1:
        return np.interp(k_all, k_pilot, h_pilot.real) + 1j * np.interp(k_all, k_pilot, h_pilot.imag)
    return np.stack([interpolate_frequency(k_pilot, h_pilot[:, j], n_sc) for j in range(h_pilot.shape[1])],
                    axis=1)


def time_weights(dmrs_symbols, n_symbols: int = 14, mode: str = "average") -> np.ndarray:
    """(n_symbols, n_dmrs) weights W so that H[:, l] = sum_j W[l, j] * H_dmrs[:, j]."""
    d = np.asarray(dmrs_symbols, dtype=float)
    n = d.size
    W = np.zeros((n_symbols, n))
    if mode not in TIME_MODES:
        raise ValueError(f"time interpolation must be one of {TIME_MODES}")
    for l in range(n_symbols):
        if mode == "average" or n == 1:
            W[l] = 1.0 / n
        elif mode == "nearest":
            W[l, int(np.argmin(np.abs(d - l)))] = 1.0
        else:  # linear, extrapolated with the first / last segment
            j = int(np.clip(np.searchsorted(d, l) - 1, 0, n - 2))
            t = (l - d[j]) / (d[j + 1] - d[j])
            W[l, j], W[l, j + 1] = 1.0 - t, t
    return W


def estimate_ls(Y: np.ndarray, carrier: Carrier, pdsch: PdschConfig, slot: int,
                time_interp: str = "average") -> np.ndarray:
    """Full-grid LS estimate H_hat (n_sc, 14): LS at pilots, frequency then time interpolation."""
    k, symbols, H_p = ls_at_pilots(Y, carrier, pdsch, slot)
    H_cols = interpolate_frequency(k, H_p, carrier.n_sc)                      # (n_sc, n_dmrs)
    return H_cols @ time_weights(symbols, Y.shape[-1], time_interp).T         # (n_sc, 14)
