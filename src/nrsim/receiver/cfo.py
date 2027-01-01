"""What a residual carrier frequency offset (CFO) does to a slot, and how the DM-RS takes it out.

After initial synchronisation an offset of e subcarriers is left, a few hundredths at most. In the received grid

    Y[k, l] = S(0) exp(j 2 pi e n_l / N) H[k, l] X[k, l] + ICI + noise,        n_l = first sample of FFT window l,

so it does two things (``theory.cfo_coefficient`` has S):

  * common phase: every subcarrier of symbol l turns by the same angle, which grows from symbol to symbol by
    2 pi e (N + N_cp) / N. For e = 0.01 that is 3.9 degrees per symbol and 35 degrees between DM-RS symbols 2 and 11;
  * inter-carrier interference (ICI) of power 1 - sinc^2(e), about pi^2 e^2 / 3 of the signal: -35 dB for e = 0.01.

``dmrs_cfo`` measures e from the phase between the channel estimates of two DM-RS symbols. Turning the samples back
(``sync.rotate``) removes both effects. ``remove_common_phase`` acts after the FFT and leaves the ICI.
"""

from __future__ import annotations

import numpy as np

from ..nr import Carrier, PdschConfig
from .estimation import ls_at_pilots


def common_phase(cfo: float, carrier: Carrier, slot: int) -> np.ndarray:
    """(14,) angles in radians by which ``cfo`` turns each symbol, counted from the first sample of the slot."""
    first = carrier.symbol_starts(slot) + carrier.cp_lengths(slot)
    return 2 * np.pi * cfo * (first + (carrier.fft_size - 1) / 2) / carrier.fft_size


def remove_common_phase(Y: np.ndarray, cfo: float, carrier: Carrier, slot: int) -> np.ndarray:
    """Turn every symbol of the grid (..., n_sc, 14) back by its common phase; the ICI stays."""
    return Y * np.exp(-1j * common_phase(cfo, carrier, slot))


def _dmrs_distances(carrier: Carrier, pdsch: PdschConfig, slot: int) -> list[tuple[float, int, int]]:
    """(distance in units of N samples, i, j) for all pairs of DM-RS symbols, nearest first."""
    symbols = list(pdsch.dmrs.symbols)
    if len(symbols) < 2:
        raise ValueError("tracking the CFO needs at least two DM-RS symbols (additional_position >= 1)")
    first = (carrier.symbol_starts(slot) + carrier.cp_lengths(slot))[symbols] / carrier.fft_size
    return sorted((float(first[j] - first[i]), i, j) for j in range(len(symbols)) for i in range(j))


def dmrs_cfo_range(carrier: Carrier, pdsch: PdschConfig, slot: int = 0) -> float:
    """Largest |CFO| in subcarriers that ``dmrs_cfo`` can tell: half a turn between the nearest two DM-RS symbols."""
    return 0.5 / _dmrs_distances(carrier, pdsch, slot)[0][0]


def dmrs_cfo(Y: np.ndarray, carrier: Carrier, pdsch: PdschConfig, slot: int) -> float:
    """CFO in subcarriers left in the grid ``Y``, from the DM-RS.

    The phase between two DM-RS symbols is that of sum_k H_i*[k] H_j[k], over all pilot subcarriers. The nearest pair sets the
    range; pairs further apart then refine the value, since the same phase error means a smaller CFO error over a longer time.
    """
    _, _, H = ls_at_pilots(Y, carrier, pdsch, slot)
    cfo = 0.0
    for distance, i, j in _dmrs_distances(carrier, pdsch, slot):
        turn = np.vdot(H[:, i], H[:, j]) * np.exp(-2j * np.pi * cfo * distance)
        cfo += float(np.angle(turn)) / (2 * np.pi * distance)
    return cfo
