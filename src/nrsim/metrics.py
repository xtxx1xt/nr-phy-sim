"""Signal-quality metrics shared by the link and RF experiments."""

from __future__ import annotations

import numpy as np


def evm_rms(reference: np.ndarray, received: np.ndarray) -> float:
    """RMS error vector magnitude, as a fraction of the RMS reference amplitude (x100 for %)."""
    reference = np.asarray(reference)
    err = np.asarray(received) - reference
    return float(np.sqrt(np.mean(np.abs(err) ** 2) / np.mean(np.abs(reference) ** 2)))


def evm_db(reference: np.ndarray, received: np.ndarray) -> float:
    e = evm_rms(reference, received)
    return float(20 * np.log10(e)) if e > 0 else float("-inf")


def nmse_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Normalised mean squared error in dB (used for channel estimates)."""
    reference = np.asarray(reference)
    num = np.mean(np.abs(np.asarray(estimate) - reference) ** 2)
    return float(10 * np.log10(num / np.mean(np.abs(reference) ** 2)))
