"""Linear MMSE channel estimation from DM-RS, separable in frequency and time.

Model the LS estimates at the pilots as  h_p = H_p + e,  e ~ CN(0, sigma2 I),  sigma2 = N0 / |X_p|^2.
The linear estimator of the channel H_a at any set of REs that minimises E|H_a - W h_p|^2 is

    W = R_ap (R_pp + sigma2 I)^-1,        MSE_k = 1 - Re( sum_j W[k, j] conj(R_ap[k, j]) )

where R are channel correlations (E|H|^2 = 1). So LMMSE needs the channel *statistics*:

  * frequency: R(df) = Fourier transform of the assumed power-delay profile (PDP):
      - "exponential" with rms delay spread s:  R = 1 / (1 + j 2 pi df s)      (practical default)
      - "uniform" over [0, T]:                   R = exp(-j pi df T) sinc(df T)  (worst-case design)
      - a TDL profile ("TDL-A", "TDL-C"):        R = sum_p P_p exp(-j 2 pi df tau_p)
    The TDL prior knows every path delay exactly: it is a *genie* bound, not a receiver anyone can
    build, and it is brittle: scale its delay spread wrongly and its taps no longer sit where the
    channel's energy is, so it filters the channel out (the mismatch study shows NMSE near 0 dB).
    The smooth exponential and uniform priors put some power at every delay in their range and
    degrade gracefully;
  * time: R(dt) = J0(2 pi f_D dt) (Jakes), from the assumed maximum Doppler.

Structure (as most real receivers do it):
  1. per DM-RS symbol, frequency LMMSE from all pilot subcarriers to all subcarriers;
  2. per subcarrier, time Wiener interpolation from the DM-RS symbols to all 14 symbols, treating
     the step-1 error (its average MSE) as the noise.
Full 2-D LMMSE would be marginally better and far more expensive. A full-band 612 x 306 filter
is used here for clarity; hardware splits the band into sub-blocks of a few RBs.

How LMMSE resolves the Day 5 trade-off: at low SNR (large sigma2) W averages many pilots
(noise suppression); at high SNR it follows the pilots closely (resolution). With a slow channel
the time step averages the DM-RS symbols; with a fast one it interpolates. No mode to choose.

Timing: the simulated channel contains a known bulk delay (the delay filters' ``filter_delay``),
which appears as a linear phase across subcarriers. A real receiver estimates its timing first;
here the prior is given that offset (``delay_offset_s``), the equivalent of perfect timing.

Filters depend only on the prior, the pilot pattern and sigma2, never on the received data, so they
are computed once and cached.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import j0

from ..channel import TDLModel
from ..nr import Carrier, PdschConfig
from .estimation import ls_at_pilots


@dataclass(frozen=True)
class ChannelPrior:
    """What the receiver assumes about the channel."""

    profile: str = "exponential"      # "exponential", "uniform", or "TDL-A" / "TDL-C" (genie)
    delay_spread_s: float = 100e-9    # rms delay spread (exponential, TDL) or maximum delay (uniform)
    max_doppler_hz: float = 10.0
    delay_offset_s: float = 0.0       # known bulk delay (timing) added to every path

    def freq_correlation(self, df_hz: np.ndarray) -> np.ndarray:
        df = np.asarray(df_hz, dtype=float)
        if self.profile == "uniform":
            T = self.delay_spread_s
            r = np.exp(-1j * np.pi * df * T) * np.sinc(df * T)
        elif self.profile == "exponential":
            r = 1.0 / (1.0 + 2j * np.pi * df * self.delay_spread_s)
        else:
            m = TDLModel(self.profile, self.delay_spread_s, 0.0)
            r = np.exp(-2j * np.pi * df[..., None] * m.delays_s) @ m.powers
        return r * np.exp(-2j * np.pi * df * self.delay_offset_s)

    def time_correlation(self, dt_s: np.ndarray) -> np.ndarray:
        return j0(2 * np.pi * self.max_doppler_hz * np.asarray(dt_s, dtype=float))


@lru_cache(maxsize=256)
def frequency_filter(prior: ChannelPrior, k_pilot: tuple, n_sc: int, scs_hz: float, sigma2: float):
    """(W, mse_per_subcarrier): pilots (len k_pilot) -> all n_sc subcarriers."""
    kp = np.asarray(k_pilot)
    ka = np.arange(n_sc)
    R_pp = prior.freq_correlation((kp[:, None] - kp[None, :]) * scs_hz)
    R_ap = prior.freq_correlation((ka[:, None] - kp[None, :]) * scs_hz)
    A = R_pp + (sigma2 + 1e-12) * np.eye(kp.size)
    W = np.linalg.solve(A.T, R_ap.T).T                       # R_ap A^-1 (A is Hermitian)
    mse = 1.0 - np.real(np.sum(W * np.conj(R_ap), axis=1))
    W.setflags(write=False)
    return W, np.maximum(mse, 0.0)


@lru_cache(maxsize=256)
def time_filter(prior: ChannelPrior, t_dmrs: tuple, t_all: tuple, noise: float) -> np.ndarray:
    """(n_symbols, n_dmrs) Wiener weights from the DM-RS symbols to every symbol."""
    td, ta = np.asarray(t_dmrs), np.asarray(t_all)
    R_dd = prior.time_correlation(td[:, None] - td[None, :])
    r_ad = prior.time_correlation(ta[:, None] - td[None, :])
    return np.linalg.solve(R_dd + (noise + 1e-12) * np.eye(td.size), r_ad.T).T


def symbol_times(carrier: Carrier, slot: int) -> np.ndarray:
    """Centre of each symbol's FFT window, in seconds from the start of the slot."""
    centres = carrier.symbol_starts(slot) + carrier.cp_lengths(slot) + carrier.fft_size / 2
    return centres / carrier.sample_rate


def estimate_lmmse(Y: np.ndarray, carrier: Carrier, pdsch: PdschConfig, slot: int, n0: float,
                   prior: ChannelPrior) -> np.ndarray:
    k, symbols, H_ls = ls_at_pilots(Y, carrier, pdsch, slot)
    sigma2 = float(n0) / pdsch.dmrs.amplitude ** 2
    W_f, mse_f = frequency_filter(prior, tuple(int(x) for x in k), carrier.n_sc, carrier.scs_hz,
                                  round(sigma2, 15))
    H_f = W_f @ H_ls                                                     # (n_sc, n_dmrs)
    t = symbol_times(carrier, slot)
    W_t = time_filter(prior, tuple(t[symbols]), tuple(t), round(float(np.mean(mse_f)), 15))
    return H_f @ W_t.T                                                   # (n_sc, 14)


def predicted_mse(carrier: Carrier, pdsch: PdschConfig, n0: float, prior: ChannelPrior) -> float:
    """Frequency-step MSE averaged over subcarriers, as the estimator itself predicts it."""
    k = np.arange(0, carrier.n_sc, 2)    # port 1000 comb (Delta = 0)
    _, mse = frequency_filter(prior, tuple(int(x) for x in k), carrier.n_sc, carrier.scs_hz,
                              round(float(n0) / pdsch.dmrs.amplitude ** 2, 15))
    return float(np.mean(mse))
