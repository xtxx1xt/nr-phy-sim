"""CP-OFDM modulation and demodulation of one slot (38.211 Section 5.3.1, without upconversion).

Normalisation: the IFFT/FFT are unitary (``norm="ortho"``). Consequences used everywhere else:
  * the energy of a time-domain symbol equals the energy of its resource-grid column;
  * white noise of variance N0 per time sample becomes noise of variance N0 per resource element.
So "SNR" in this simulator means Es/N0 per resource element, with Es = 1 for data REs.

Arrays may carry leading dimensions (e.g. antennas): grids are (..., n_sc, 14) and waveforms
(..., n_samples).
"""

from __future__ import annotations

import numpy as np

from .nr.numerology import SYMBOLS_PER_SLOT, Carrier


def _window_indices(carrier: Carrier, slot: int) -> np.ndarray:
    """(14, n_fft) sample indices of each symbol's FFT window (CP skipped)."""
    starts = carrier.symbol_starts(slot) + carrier.cp_lengths(slot)
    return starts[:, None] + np.arange(carrier.fft_size)[None, :]


def modulate(grid: np.ndarray, carrier: Carrier, slot: int = 0) -> np.ndarray:
    """Resource grid (..., n_sc, 14) -> time samples (..., slot_samples) with cyclic prefixes."""
    grid = np.asarray(grid)
    if grid.shape[-2:] != (carrier.n_sc, SYMBOLS_PER_SLOT):
        raise ValueError(f"grid must end in ({carrier.n_sc}, {SYMBOLS_PER_SLOT}), got {grid.shape}")
    lead = grid.shape[:-2]
    bins = np.zeros(lead + (SYMBOLS_PER_SLOT, carrier.fft_size), dtype=complex)
    bins[..., carrier.fft_bins] = np.swapaxes(grid, -1, -2)
    sym = np.fft.ifft(bins, axis=-1, norm="ortho")                       # (..., 14, n_fft)

    out = np.empty(lead + (carrier.slot_samples(slot),), dtype=complex)
    cps = carrier.cp_lengths(slot)
    for l, (start, cp) in enumerate(zip(carrier.symbol_starts(slot), cps)):
        out[..., start:start + cp] = sym[..., l, carrier.fft_size - cp:]  # cyclic prefix
        out[..., start + cp:start + cp + carrier.fft_size] = sym[..., l, :]
    return out


def demodulate(x: np.ndarray, carrier: Carrier, slot: int = 0) -> np.ndarray:
    """Time samples (..., slot_samples) -> resource grid (..., n_sc, 14).

    Uses the FFT window that starts right after each CP (perfect timing assumed here; the
    synchronisation module in week 3 estimates it).
    """
    x = np.asarray(x)
    if x.shape[-1] != carrier.slot_samples(slot):
        raise ValueError(f"expected {carrier.slot_samples(slot)} samples, got {x.shape[-1]}")
    windows = x[..., _window_indices(carrier, slot)]                     # (..., 14, n_fft)
    bins = np.fft.fft(windows, axis=-1, norm="ortho")
    return np.swapaxes(bins[..., carrier.fft_bins], -1, -2)
