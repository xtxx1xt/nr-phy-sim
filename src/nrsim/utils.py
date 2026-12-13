"""Small helpers shared across modules: dB conversions and SNR bookkeeping.

Convention used throughout the simulator: transmitted symbols have unit average
energy (Es = 1), so the complex noise variance is N0 = 10**(-Es/N0[dB] / 10).
"""

from __future__ import annotations

import numpy as np


def db2lin(x_db):
    return 10.0 ** (np.asarray(x_db, dtype=float) / 10.0)


def lin2db(x):
    return 10.0 * np.log10(np.asarray(x, dtype=float))


def ebn0_to_esn0_db(ebn0_db, bits_per_symbol: int, code_rate: float = 1.0):
    """Es/N0 = Eb/N0 + 10 log10(m * R)."""
    return np.asarray(ebn0_db, dtype=float) + 10.0 * np.log10(bits_per_symbol * code_rate)


def esn0_db_to_n0(esn0_db):
    """Noise variance per complex symbol for unit-energy symbols."""
    return 10.0 ** (-np.asarray(esn0_db, dtype=float) / 10.0)
