"""Initial synchronisation from the SS/PBCH block: timing, carrier frequency offset (CFO) and cell identity.

The receiver knows the subcarrier spacing and where in the band the block lies, but not when it comes, which cell sent it or
how far its own oscillator is off. ``synchronize`` finds that out in this order:

  1. Search. Correlate the received samples with the three PSS waveforms, each shifted to frequency offsets half a
     subcarrier apart. The largest |correlation|^2 gives the timing, N2 and the CFO to within a quarter of a subcarrier.
     Without the frequency grid the PSS is lost: an offset of e subcarriers scales the peak by sinc^2(e).
  2. Fractional CFO. Each cyclic prefix is a copy of samples N = n_fft later, so a CFO of e subcarriers turns the copy by
     2 pi e (van de Beek, Sandell, Borjesson 1997):  e = arg( sum r*[n] r[n + N] ) / 2 pi,  modulo 1.
  3. Integer CFO. The candidates e + g, g integer, differ by whole subcarriers. Remove each and correlate with the PSS again:
     an m-sequence shifted by a subcarrier is nearly orthogonal to itself, so only the right g gives a peak.
  4. Fine timing. Correlate at neighbouring lags with the full CFO removed; a parabola through the peak gives the fraction
     of a sample.
  5. N1 from the SSS, by correlating its 127 subcarriers with the 336 sequences.

CFO is in subcarrier spacings throughout. Timing is the index of the first sample after the cyclic prefix of the PSS symbol.

Only the last ``cp_fraction`` of each prefix enters step 2: in a multipath channel its first samples still contain the
previous symbol. The samples are filtered to the 20 RB of the block first, because noise outside them only hurts.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..nr.numerology import Carrier
from ..nr.ssb import SSB_SC, SSB_SYMBOLS, SYNC_LENGTH, SYNC_START, pss_sequence, ssb_first_subcarrier, sss_sequence


@dataclass(frozen=True)
class SyncConfig:
    max_cfo: float = 3.0                 # largest offset searched, in subcarriers
    grid_step: float = 0.5               # spacing of the frequency hypotheses, in subcarriers
    cp_fraction: float = 0.75            # part of each cyclic prefix used, counted from its end
    filter_transition: float = 48.0      # width of each edge of the band filter, in subcarriers
    start_symbol: int = 2                # first symbol of the block in its slot (sets the CP lengths inside the block)
    rb_start: int | None = None          # first RB of the block; None: centred

    def __post_init__(self):
        if self.filter_transition < 0:
            raise ValueError("filter_transition must be >= 0")
        if self.max_cfo < 0 or self.grid_step <= 0 or not 0 < self.cp_fraction <= 1:
            raise ValueError("need max_cfo >= 0, grid_step > 0 and 0 < cp_fraction <= 1")

    @property
    def grid(self) -> np.ndarray:
        n = int(round(self.max_cfo / self.grid_step))
        return self.grid_step * np.arange(-n, n + 1)


@dataclass(frozen=True)
class SyncResult:
    timing: float                        # first sample after the CP of the PSS symbol, with its fraction
    cfo: float                           # subcarriers
    n2: int
    n1: int
    coarse_timing: int                   # after step 1
    coarse_cfo: float
    fractional_cfo: float                # after step 2, in [-0.5, 0.5)
    peak_ratio: float                    # search peak over the mean of all hypotheses at all lags

    @property
    def cell_id(self) -> int:
        return 3 * self.n1 + self.n2


def rotate(x: np.ndarray, cfo: float, n_fft: int, first: float = 0.0) -> np.ndarray:
    """Apply a CFO of ``cfo`` subcarriers; x[0] is at sample ``first`` of the time axis. ``-cfo`` removes it."""
    return x * np.exp(2j * np.pi * cfo / n_fft * (first + np.arange(x.shape[-1])))


def _sync_bins(carrier: Carrier, rb_start: int | None) -> np.ndarray:
    k0 = ssb_first_subcarrier(carrier, rb_start) + SYNC_START
    return carrier.fft_bins[k0:k0 + SYNC_LENGTH]


@lru_cache(maxsize=32)
def pss_waveform(n2: int, carrier: Carrier, rb_start: int | None = None) -> np.ndarray:
    """The PSS symbol without cyclic prefix: n_fft samples of total energy 127."""
    bins = np.zeros(carrier.fft_size, dtype=complex)
    bins[_sync_bins(carrier, rb_start)] = pss_sequence(n2)
    s = np.fft.ifft(bins, norm="ortho")
    s.setflags(write=False)
    return s


@lru_cache(maxsize=4)
def _search_replicas(carrier: Carrier, cfg: SyncConfig, nfft: int) -> np.ndarray:
    """Conjugate spectra (n_cfo, 3, nfft) of the frequency-shifted PSS waveforms."""
    s = np.stack([pss_waveform(n2, carrier, cfg.rb_start) for n2 in range(3)])
    return np.conj(np.fft.fft(np.stack([rotate(s, e, carrier.fft_size) for e in cfg.grid]), nfft, axis=-1))


def pss_search(r: np.ndarray, carrier: Carrier, cfg: SyncConfig = SyncConfig()) -> tuple[int, float, int, float]:
    """Step 1: (timing, CFO on the grid, N2, peak over mean) of the largest correlation."""
    r = np.asarray(r)
    if r.ndim != 1 or r.size < carrier.fft_size:
        raise ValueError("need a 1-D signal of at least one OFDM symbol")
    n_lags = r.size - carrier.fft_size + 1
    nfft = 1 << int(np.ceil(np.log2(r.size)))                    # lags 0 .. n_lags-1 are free of wrap-around
    spectrum = np.fft.fft(r, nfft)
    best, total = (-1.0, 0, 0, 0), 0.0
    replicas = _search_replicas(carrier, cfg, nfft)
    for i in range(replicas.shape[0]):
        power = np.abs(np.fft.ifft(spectrum * replicas[i], axis=-1)[:, :n_lags]) ** 2
        total += float(power.sum())
        n2, lag = np.unravel_index(int(np.argmax(power)), power.shape)
        if power[n2, lag] > best[0]:
            best = (float(power[n2, lag]), int(lag), i, int(n2))
    peak, lag, i, n2 = best
    return lag, float(cfg.grid[i]), n2, peak / (total / (3 * replicas.shape[0] * n_lags))


def _block_layout(carrier: Carrier, start_symbol: int) -> tuple[np.ndarray, np.ndarray]:
    """CP lengths of the block's symbols, and where each symbol starts after its CP, relative to the PSS symbol."""
    cps = carrier.cp_lengths(0)[start_symbol:start_symbol + SSB_SYMBOLS]
    return cps, np.concatenate(([0], np.cumsum(cps[1:] + carrier.fft_size)))


def filter_gain(distance: np.ndarray, transition: float) -> np.ndarray:
    """Amplitude of the band filter at ``distance`` subcarriers outside the block (negative: inside).

    The block passes unchanged, then the gain falls to zero as a raised cosine. A hard edge would ring for many samples and
    mix neighbouring symbols into the prefix, which leaves an error even without noise.
    """
    d = np.asarray(distance, dtype=float)
    if transition == 0:
        return np.where(d <= 0, 1.0, 0.0)
    return 0.5 + 0.5 * np.cos(np.pi * np.clip(d / transition, 0.0, 1.0))


def _band_filter(x: np.ndarray, carrier: Carrier, cfg: SyncConfig) -> np.ndarray:
    """Keep the 240 subcarriers of the block (applied to the whole excerpt at once, zero phase)."""
    N = carrier.fft_size
    centre = ssb_first_subcarrier(carrier, cfg.rb_start) + (SSB_SC - 1) / 2 - carrier.n_sc // 2
    offset = (np.fft.fftfreq(x.size) * N - centre + N / 2) % N - N / 2           # subcarriers from the block's centre
    return np.fft.ifft(np.fft.fft(x) * filter_gain(np.abs(offset) - SSB_SC / 2, cfg.filter_transition))


def cp_correlation(r: np.ndarray, timing: int, carrier: Carrier, cfg: SyncConfig = SyncConfig(),
                   coarse_cfo: float = 0.0) -> complex:
    """Step 2: sum of r*[n] r[n + N] over the prefixes of the block. ``coarse_cfo`` only centres the band filter."""
    N = carrier.fft_size
    cps, starts = _block_layout(carrier, cfg.start_symbol)
    pad = N // 4
    lo, hi = max(0, timing - int(cps[0]) - pad), min(r.size, timing + int(starts[-1]) + N + pad)
    x = _band_filter(rotate(r[lo:hi], -coarse_cfo, N), carrier, cfg)
    acc = 0j
    for cp, start in zip(cps, starts):
        used = max(1, int(round(cfg.cp_fraction * cp)))
        a, b = timing + int(start) - used - lo, timing + int(start) - lo
        a = max(a, 0)
        if b > a and b + N <= x.size:
            acc += np.vdot(x[a:b], x[a + N:b + N])
    return acc * np.exp(2j * np.pi * coarse_cfo)


def fractional_cfo(r: np.ndarray, timing: int, carrier: Carrier, cfg: SyncConfig = SyncConfig(),
                   coarse_cfo: float = 0.0) -> float:
    """CFO modulo one subcarrier, in [-0.5, 0.5)."""
    e = np.angle(cp_correlation(r, timing, carrier, cfg, coarse_cfo)) / (2 * np.pi)
    return float((e + 0.5) % 1.0 - 0.5)


def integer_cfo(r: np.ndarray, timing: int, fractional: float, n2: int, carrier: Carrier,
                cfg: SyncConfig = SyncConfig()) -> int:
    """Step 3: the integer g for which removing ``fractional + g`` subcarriers gives the largest PSS correlation."""
    N = carrier.fft_size
    x = r[timing:timing + N]
    g = np.arange(-int(np.ceil(cfg.max_cfo)), int(np.ceil(cfg.max_cfo)) + 1)
    product = np.conj(pss_waveform(n2, carrier, cfg.rb_start)) * rotate(x, -fractional, N)
    power = np.abs(np.fft.fft(product)[g % N]) ** 2              # bin g = correlation with the PSS shifted by g subcarriers
    return int(g[np.argmax(power)])


def fine_timing(r: np.ndarray, timing: int, cfo: float, n2: int, carrier: Carrier, cfg: SyncConfig = SyncConfig(),
                reach: int = 4) -> float:
    """Step 4: the peak of |correlation|^2 within ``reach`` samples, interpolated by a parabola."""
    N = carrier.fft_size
    lags = np.arange(max(0, timing - reach), min(r.size - N, timing + reach) + 1)
    x = rotate(r[lags[0]:lags[-1] + N], -cfo, N)
    s = pss_waveform(n2, carrier, cfg.rb_start)
    power = np.abs([np.vdot(s, x[i:i + N]) for i in range(lags.size)]) ** 2
    i = int(np.argmax(power))
    if 0 < i < lags.size - 1:
        left, mid, right = power[i - 1:i + 2]
        curvature = left - 2 * mid + right
        return float(lags[i] + (0.5 * (left - right) / curvature if curvature < 0 else 0.0))
    return float(lags[i])


@lru_cache(maxsize=3)
def _sss_table(n2: int) -> np.ndarray:
    return np.stack([sss_sequence(n1, n2) for n1 in range(336)])


def detect_n1(r: np.ndarray, timing: int, cfo: float, n2: int, carrier: Carrier, cfg: SyncConfig = SyncConfig()) -> int:
    """Step 5: N1 with the largest |correlation| on the SSS subcarriers, the PSS serving as channel estimate."""
    N = carrier.fft_size
    _, starts = _block_layout(carrier, cfg.start_symbol)
    bins = _sync_bins(carrier, cfg.rb_start)
    first = timing + int(starts[2])
    if first + N > r.size:
        raise ValueError("the SSS lies outside the received samples")
    pss = np.fft.fft(rotate(r[timing:timing + N], -cfo, N))[bins] * pss_sequence(n2)
    sss = np.fft.fft(rotate(r[first:first + N], -cfo, N, first=starts[2]))[bins]
    width = 13                                                    # average the channel over 13 subcarriers
    h = np.convolve(pss, np.ones(width), "same") / np.convolve(np.ones(SYNC_LENGTH), np.ones(width), "same")
    return int(np.argmax((_sss_table(n2) @ (sss * np.conj(h))).real))


def synchronize(r: np.ndarray, carrier: Carrier, cfg: SyncConfig = SyncConfig()) -> SyncResult:
    """All steps. ``r`` must contain the whole block; the strongest candidate is returned, right or wrong."""
    r = np.asarray(r)
    _, starts = _block_layout(carrier, cfg.start_symbol)
    last = r.size - int(starts[-1]) - carrier.fft_size            # latest PSS that leaves room for the block
    if last < 0:
        raise ValueError("the signal is shorter than an SS/PBCH block")
    lag, coarse, n2, ratio = pss_search(r[:last + carrier.fft_size], carrier, cfg)
    frac = fractional_cfo(r, lag, carrier, cfg, coarse)
    cfo = frac + integer_cfo(r, lag, frac, n2, carrier, cfg)
    timing = fine_timing(r, lag, cfo, n2, carrier, cfg)
    n1 = detect_n1(r, min(int(round(timing)), last), cfo, n2, carrier, cfg)
    return SyncResult(timing, cfo, n2, n1, lag, coarse, frac, ratio)
