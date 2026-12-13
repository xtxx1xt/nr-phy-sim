"""Carrier numerology and OFDM timing, 3GPP TS 38.211 Sections 4.2, 4.3 and 5.3.1.

Normal cyclic prefix only (14 symbols per slot). In units of Tc = 1 / (480 kHz * 4096)
the CP of symbol l is

    N_CP,l = 144 * kappa * 2^-mu + 16 * kappa    if l = 0 or l = 7 * 2^mu
           = 144 * kappa * 2^-mu                 otherwise,        kappa = 64,

where l counts symbols within a 1 ms subframe. Sampling at fs = N_FFT * SCS turns this into
144 * N_FFT / 2048 samples, plus 2^mu * N_FFT / 128 samples for the two "long" symbols of each
subframe. For mu >= 1 that means only the first symbol of every 0.5 ms has the longer CP, so slot
lengths in samples can differ between slots (mu >= 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

SYMBOLS_PER_SLOT = 14
SC_PER_RB = 12


def _default_fft_size(n_sc: int) -> int:
    """Smallest power of two with at most ~80% of bins occupied (e.g. 612 -> 1024, 3276 -> 4096)."""
    n = 128
    while n * 0.8 < n_sc:
        n *= 2
    return n


@dataclass(frozen=True)
class Carrier:
    """One carrier / bandwidth part.

    mu        numerology: subcarrier spacing = 15 kHz * 2^mu (0..4)
    n_rb      resource blocks (e.g. 51 RB at 30 kHz = 20 MHz channel, 38.101-1 Table 5.3.2-1)
    n_fft     FFT size; default picks the usual power of two (1024 for 51 RB)
    """

    mu: int = 1
    n_rb: int = 51
    n_fft: int | None = None
    _fft: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.mu not in range(5):
            raise ValueError("mu must be 0..4")
        if not 1 <= self.n_rb <= 275:
            raise ValueError("n_rb must be 1..275")
        fft = self.n_fft or _default_fft_size(self.n_sc)
        if fft < self.n_sc or fft & (fft - 1) or fft < 128:
            raise ValueError(f"n_fft must be a power of two >= max(128, n_sc={self.n_sc})")
        object.__setattr__(self, "_fft", fft)

    # -- frequency -------------------------------------------------------------------------
    @property
    def fft_size(self) -> int:
        return self._fft

    @property
    def scs_hz(self) -> float:
        return 15e3 * 2**self.mu

    @property
    def n_sc(self) -> int:
        return SC_PER_RB * self.n_rb

    @property
    def sample_rate(self) -> float:
        return self.fft_size * self.scs_hz

    @property
    def occupied_bw_hz(self) -> float:
        return self.n_sc * self.scs_hz

    @cached_property
    def fft_bins(self) -> np.ndarray:
        """FFT bin of each grid subcarrier k = 0..n_sc-1.

        38.211 Section 5.3.1 places subcarrier k at frequency (k - n_sc/2) * SCS (k0 = 0), so the
        middle subcarrier sits on DC. NR does not null the DC subcarrier.
        """
        k = np.arange(self.n_sc)
        return (k - self.n_sc // 2) % self.fft_size

    # -- time ------------------------------------------------------------------------------
    @property
    def slots_per_subframe(self) -> int:
        return 2**self.mu

    @property
    def slots_per_frame(self) -> int:
        return 10 * 2**self.mu

    def cp_lengths(self, slot: int = 0) -> np.ndarray:
        """CP length in samples of each of the 14 symbols of ``slot`` (slot number in the frame)."""
        short = 144 * self.fft_size // 2048
        extra = 2**self.mu * self.fft_size // 128
        first_in_subframe = (slot % self.slots_per_subframe) * SYMBOLS_PER_SLOT
        l_sf = first_in_subframe + np.arange(SYMBOLS_PER_SLOT)
        return short + extra * (l_sf % (7 * 2**self.mu) == 0)

    def slot_samples(self, slot: int = 0) -> int:
        return int(self.cp_lengths(slot).sum() + SYMBOLS_PER_SLOT * self.fft_size)

    def symbol_starts(self, slot: int = 0) -> np.ndarray:
        """Sample index (within the slot) where each symbol's CP begins."""
        lengths = self.cp_lengths(slot) + self.fft_size
        return np.concatenate(([0], np.cumsum(lengths)[:-1]))
