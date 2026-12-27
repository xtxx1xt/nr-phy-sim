"""Tapped-delay-line fading channels, 3GPP TR 38.901 Section 7.7.2 (TDL-A and TDL-C).

Model
-----
Tap p has a normalised delay tau_p and power P_p (Tables 7.7.2-1 and 7.7.2-3). Delays are scaled
to a desired rms delay spread DS (Section 7.7.3): tau_p,scaled = tau_p * DS. Every tap of TDL-A
and TDL-C is Rayleigh fading with a classical (Jakes) Doppler spectrum of maximum shift f_D.

Fading generator (sum of sinusoids, Monte-Carlo variant)
    g_p(t) = sqrt(P_p / M) * sum_m exp(j (2 pi f_D cos(alpha_pm) t + phi_pm)),
    alpha_pm, phi_pm ~ U[0, 2 pi) drawn once per channel realisation.
Its ensemble autocorrelation is exactly P_p * J0(2 pi f_D tau) for any M; with M = 16 the
amplitude is close to Rayleigh (E|g|^4 / (E|g|^2)^2 = 2 - 1/M).

Discrete-time channel
---------------------
Tap delays rarely fall on the sample grid (Ts = 32.6 ns at 30.72 MHz), so each tap is a
fractional-delay filter: a Blackman-windowed sinc with half-length K samples. It is deliberately
NOT normalised to unit energy: the windowed sinc already has unit gain where the signal is (the
occupied band is +/-30% of the sample rate; in-band error < 1e-3, tested), and normalising its
energy would raise the in-band gain by up to 0.6 dB, making fading results look better than
theory. To keep the filters causal every tap is delayed by K samples (``filter_delay``); this
bulk delay is part of the channel, sits well inside the cyclic prefix and shows up as a linear
phase in the frequency response, as an unknown propagation delay would.

The output is   y[n] = sum_p g_p(n Ts) * (s_p * x)[n],
i.e. a static convolution per tap followed by the time-varying tap gain, which is exactly the
time-varying convolution with h[n, l] = sum_p g_p(n Ts) s_p[l].

Power is normalised so that sum_p P_p = 1, i.e. E|H(f)|^2 = 1 and average SNR per RE = 1/N0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..nr.numerology import Carrier

# (normalised delay, power in dB). TR 38.901 V16.1.0, Tables 7.7.2-1 and 7.7.2-3.
# Self-check: each table has an rms delay spread of exactly 1 (tested).
TDL_TABLES: dict[str, np.ndarray] = {
    "TDL-A": np.array([
        [0.0000, -13.4], [0.3819, 0.0], [0.4025, -2.2], [0.5868, -4.0], [0.4610, -6.0],
        [0.5375, -8.2], [0.6708, -9.9], [0.5750, -10.5], [0.7618, -7.5], [1.5375, -15.9],
        [1.8978, -6.6], [2.2242, -16.7], [2.1718, -12.4], [2.4942, -15.2], [2.5119, -10.8],
        [3.0582, -11.3], [4.0810, -12.7], [4.4579, -16.2], [4.5695, -18.3], [4.7966, -18.9],
        [5.0066, -16.6], [5.3043, -19.9], [9.6586, -29.7],
    ]),
    "TDL-C": np.array([
        [0.0000, -4.4], [0.2099, -1.2], [0.2219, -3.5], [0.2329, -5.2], [0.2176, -2.5],
        [0.6366, 0.0], [0.6448, -2.2], [0.6560, -3.9], [0.6584, -7.4], [0.7935, -7.1],
        [0.8213, -10.7], [0.9336, -11.1], [1.2285, -5.1], [1.3083, -6.8], [2.1704, -8.7],
        [2.7105, -13.2], [4.2589, -13.9], [4.6003, -13.9], [5.4902, -15.8], [5.6077, -17.1],
        [6.3065, -16.0], [6.6374, -15.7], [7.0427, -21.6], [8.6523, -22.8],
    ]),
}

# Example delay spreads, TR 38.901 Table 7.7.3-1 (seconds)
DELAY_SPREADS = {"very_short": 10e-9, "short": 30e-9, "nominal": 100e-9, "long": 300e-9, "very_long": 1000e-9}

SPEED_OF_LIGHT = 299_792_458.0


def doppler_from_speed(speed_kmh: float, carrier_hz: float) -> float:
    """Maximum Doppler shift f_D = v f_c / c."""
    return speed_kmh / 3.6 * carrier_hz / SPEED_OF_LIGHT


def rms_delay_spread(delays: np.ndarray, powers_lin: np.ndarray) -> float:
    p = powers_lin / powers_lin.sum()
    mean = np.sum(p * delays)
    return float(np.sqrt(np.sum(p * (delays - mean) ** 2)))


@dataclass(frozen=True)
class TDLModel:
    profile: str = "TDL-C"
    delay_spread_s: float = 100e-9
    max_doppler_hz: float = 10.0
    n_sinusoids: int = 16

    def __post_init__(self):
        if self.profile not in TDL_TABLES:
            raise ValueError(f"profile must be one of {sorted(TDL_TABLES)}")
        if self.delay_spread_s < 0 or self.max_doppler_hz < 0 or self.n_sinusoids < 1:
            raise ValueError("delay spread and Doppler must be >= 0, n_sinusoids >= 1")

    @property
    def delays_s(self) -> np.ndarray:
        return TDL_TABLES[self.profile][:, 0] * self.delay_spread_s

    @property
    def powers(self) -> np.ndarray:
        """Linear tap powers normalised to sum 1."""
        p = 10 ** (TDL_TABLES[self.profile][:, 1] / 10)
        return p / p.sum()

    @property
    def n_taps(self) -> int:
        return TDL_TABLES[self.profile].shape[0]


def fractional_delay_filters(delays_samples: np.ndarray, half_length: int) -> np.ndarray:
    """(P, L) windowed-sinc filters; tap p is centred at lag ``half_length + delays_samples[p]``."""
    K = half_length
    n_lags = int(np.ceil(delays_samples.max())) + 2 * K + 1
    x = np.arange(n_lags)[None, :] - K - delays_samples[:, None]
    window = np.where(np.abs(x) < K, 0.42 + 0.5 * np.cos(np.pi * x / K) + 0.08 * np.cos(2 * np.pi * x / K), 0.0)
    return np.sinc(x) * window


@dataclass
class ChannelOutput:
    y: np.ndarray        # received samples, same length as the input
    gains: np.ndarray    # (N, P) tap gains at each output sample


class TDLChannel:
    """One random realisation of a TDL channel at a given sample rate."""

    def __init__(self, model: TDLModel, sample_rate: float, rng: np.random.Generator,
                 filter_half_length: int = 8):
        self.model = model
        self.fs = float(sample_rate)
        self.filter_delay = filter_half_length
        self.filters = fractional_delay_filters(model.delays_s * self.fs, filter_half_length)
        P, M = model.n_taps, model.n_sinusoids
        self._amp = np.sqrt(model.powers / M)[:, None]                         # (P, 1)
        self._freq = model.max_doppler_hz * np.cos(rng.uniform(0, 2 * np.pi, (P, M)))
        self._phase = rng.uniform(0, 2 * np.pi, (P, M))

    # -- fading -----------------------------------------------------------------------------
    def gains_at(self, t: np.ndarray) -> np.ndarray:
        """Exact tap gains (len(t), P) at times t (seconds)."""
        t = np.asarray(t, dtype=float)
        out = np.empty((t.size, self.model.n_taps), dtype=complex)
        for p in range(self.model.n_taps):                                     # (N, M) per tap
            arg = 2 * np.pi * t[:, None] * self._freq[p][None, :] + self._phase[p][None, :]
            out[:, p] = self._amp[p, 0] * np.exp(1j * arg).sum(axis=1)
        return out

    def sample_gains(self, n_samples: int, t0: float = 0.0) -> np.ndarray:
        """Tap gains (n_samples, P) at t0 + n / fs.

        Evaluated on a grid where the fastest sinusoid turns by at most 0.05 rad, then linearly
        interpolated (relative error < 4e-4). With f_D = 0 the gains are constant.
        """
        fd = self.model.max_doppler_hz
        t = t0 + np.arange(n_samples) / self.fs
        if fd == 0:
            return np.repeat(self.gains_at(np.array([t0])), n_samples, axis=0)
        step = min(max(1, int(0.05 / (2 * np.pi * fd) * self.fs)), n_samples)
        grid_idx = np.arange(0, n_samples + step, step)
        g = self.gains_at(t0 + grid_idx / self.fs)                             # (G, P)
        pos = np.arange(n_samples) / step
        i0 = np.minimum(pos.astype(int), len(grid_idx) - 2)
        w = (pos - i0)[:, None]
        return (1 - w) * g[i0] + w * g[i0 + 1]

    # -- applying the channel ---------------------------------------------------------------
    def __call__(self, x: np.ndarray, t0: float = 0.0) -> ChannelOutput:
        """Pass a 1-D waveform through this realisation, starting at time t0."""
        x = np.asarray(x)
        if x.ndim != 1:
            raise ValueError("SISO channel: x must be 1-D (several antennas: MimoTDLChannel)")
        n = x.size
        gains = self.sample_gains(n, t0)
        nfft = 1 << int(np.ceil(np.log2(n + self.filters.shape[1])))
        per_tap = np.fft.ifft(np.fft.fft(x, nfft)[None, :] * np.fft.fft(self.filters, nfft, axis=1),
                              axis=1)[:, :n]                                    # (P, n)
        y = np.einsum("np,pn->n", gains, per_tap)
        return ChannelOutput(y=y, gains=gains)

    def frequency_response(self, gains: np.ndarray, carrier: Carrier, slot: int = 0) -> np.ndarray:
        """Ideal CSI H[k, l] (n_sc, 14) for a slot that was sent through ``__call__``.

        For each OFDM symbol: the tap gains averaged over its FFT window (the diagonal of the
        time-varying channel matrix), times each tap filter's DFT at the subcarrier's bin.
        Inter-carrier interference from Doppler is not part of H; it acts as extra noise.
        """
        N = carrier.fft_size
        if self.filters.shape[1] > N:
            raise ValueError("channel longer than the FFT size")
        starts = carrier.symbol_starts(slot) + carrier.cp_lengths(slot)
        g_mean = np.stack([gains[s:s + N].mean(axis=0) for s in starts])     # (14, P)
        S = np.fft.fft(self.filters, N, axis=1)[:, carrier.fft_bins]          # (P, n_sc)
        return (g_mean @ S).T                                                 # (n_sc, 14)

    @property
    def max_lag(self) -> int:
        """Last non-zero lag of the discrete channel, in samples (compare with the CP)."""
        return int(np.nonzero(np.any(self.filters != 0, axis=0))[0].max())
