"""Choosing the MCS of a slot from its channel, with a table measured in AWGN.

The table holds one curve per MCS: the block error rate against the SNR when every resource element (RE) has the same SNR. Such a
curve is a waterfall a few tenths of a dB wide, described well by two numbers (``Waterfall``):

    BLER(SNR) = Q((SNR_dB - snr50_db) / width_db).

In a frequency-selective channel every RE has its own SNR. The effective SNR is the one at which an AWGN channel would offer the same
mean mutual information per RE, for the modulation in use (mutual information effective SNR mapping, MIESM):

    I(SNR_eff) = 1/N sum_i I(SNR_i),      I = bit-interleaved capacity of the modulation (``theory.bicm_capacity_dispersion``).

The table read at SNR_eff predicts the block error rate of this slot. The inner loop of link adaptation is then one comparison: take the
most efficient MCS whose predicted error rate does not exceed the target (``choose``). In NR the phone does this and reports the result
as CQI, whose target is 10 % (38.214 Section 5.2.2.1). The prediction is not exact, so the table is read ``margin_db`` below the effective
SNR. Real systems adjust this margin with the ACKs and NACKs that come back (outer loop); here it is a constant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr, ndtri

from .theory import _bicm_table
from .utils import lin2db


@dataclass(frozen=True)
class Waterfall:
    snr50_db: float             # SNR at which half the blocks fail
    width_db: float             # standard deviation of the Gaussian transition

    def bler(self, snr_db) -> np.ndarray:
        return ndtr(-(np.asarray(snr_db, dtype=float) - self.snr50_db) / self.width_db)

    def snr_at(self, bler: float) -> float:
        return float(self.snr50_db - self.width_db * ndtri(bler))


def fit_waterfall(snr_db, errors, blocks) -> Waterfall:
    """Maximum-likelihood fit to error counts. Needs an SNR with some but not all blocks in error, or the width is unknown."""
    x, e, n = (np.asarray(v, dtype=float) for v in (snr_db, errors, blocks))
    if not np.any((e > 0) & (e < n)):
        raise ValueError("no SNR point inside the waterfall")
    start = np.interp(0.5, (e / n)[np.argsort(x)][::-1], np.sort(x)[::-1])

    def cost(p):
        z = (x - p[0]) * np.exp(-p[1])
        return -float(np.sum(e * log_ndtr(-z) + (n - e) * log_ndtr(z)))

    res = minimize(cost, [start, np.log(0.2)], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 2000})
    return Waterfall(float(res.x[0]), float(np.exp(res.x[1])))


def effective_snr_db(snr: np.ndarray, modulation: str) -> float:
    """Effective SNR in dB of REs with the SNRs ``snr`` (linear), by mutual information."""
    x, c, _ = _bicm_table(modulation.upper())
    mean = float(np.mean(np.interp(lin2db(np.maximum(snr, 1e-30)), x, c)))
    return float(np.interp(mean, c, x))


def predict_bler(snr_eff_db: dict[str, float], table: dict[int, Waterfall], modulation: dict[int, str], margin_db: float = 0.0) -> dict[int, float]:
    """Predicted block error rate of every MCS in ``table`` for a slot, given its effective SNR for each modulation."""
    return {i: float(w.bler(snr_eff_db[modulation[i]] - margin_db)) for i, w in table.items()}


def choose(predicted: dict[int, float], efficiency: dict[int, float], target: float = 0.1) -> int:
    """The most efficient MCS predicted to meet ``target``; the least efficient one if none does."""
    good = [i for i, p in predicted.items() if p <= target]
    return max(good, key=efficiency.__getitem__) if good else min(predicted, key=efficiency.__getitem__)
