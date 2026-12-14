import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import j0

from nrsim.channel import TDL_TABLES, TDLChannel, TDLModel, doppler_from_speed
from nrsim.channel.tdl import fractional_delay_filters, rms_delay_spread
from nrsim.cli import main
from nrsim.experiments import ofdm_fading, tdl_channel
from nrsim.nr import Carrier
from nrsim.sim import StopRule, run_point
from nrsim.theory import ber_qam_rayleigh, ebn0_for_ber

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FS = 30.72e6


@pytest.mark.parametrize("name,n_taps", [("TDL-A", 23), ("TDL-C", 24)])
def test_tables_are_normalised_to_unit_delay_spread(name, n_taps):
    tab = TDL_TABLES[name]
    assert tab.shape == (n_taps, 2)
    assert rms_delay_spread(tab[:, 0], 10 ** (tab[:, 1] / 10)) == pytest.approx(1.0, abs=1e-3)
    assert tab[:, 1].max() == 0.0                       # strongest tap is the 0 dB reference


def test_model_scaling_and_power_normalisation():
    m = TDLModel("TDL-C", 300e-9, 0.0)
    assert m.delays_s.max() == pytest.approx(8.6523 * 300e-9)
    assert m.powers.sum() == pytest.approx(1.0)
    assert rms_delay_spread(m.delays_s, m.powers) == pytest.approx(300e-9, rel=1e-3)


def test_doppler_from_speed():
    assert doppler_from_speed(120, 3.5e9) == pytest.approx(389.1, abs=0.1)


def test_fractional_delay_filters_are_exact_in_band():
    # Regression: energy-normalising these filters once raised the in-band gain by up to 0.6 dB.
    d = np.linspace(0, 3, 13)
    S = np.fft.fft(fractional_delay_filters(d, 8), 1024, axis=1)
    bins = Carrier(mu=1, n_rb=51).fft_bins
    f = np.fft.fftfreq(1024)[bins]
    ideal = np.exp(-2j * np.pi * f[None, :] * (d[:, None] + 8))
    assert np.max(np.abs(S[:, bins] - ideal)) < 1e-3


def test_interpolated_gains_match_exact_sum_of_sinusoids():
    ch = TDLChannel(TDLModel("TDL-A", 100e-9, 500.0), FS, np.random.default_rng(0))
    n = 20000
    exact = ch.gains_at(0.37 + np.arange(n) / FS)
    approx = ch.sample_gains(n, 0.37)
    assert np.max(np.abs(approx - exact)) / np.sqrt(np.mean(np.abs(exact) ** 2)) < 1e-3


def test_static_channel_has_constant_gains():
    ch = TDLChannel(TDLModel("TDL-C", 100e-9, 0.0), FS, np.random.default_rng(1))
    g = ch.sample_gains(500)
    np.testing.assert_allclose(g, np.repeat(g[:1], 500, axis=0))


def test_static_short_channel_gives_exact_y_equals_hx():
    assert tdl_channel.static_exactness(Carrier(mu=1, n_rb=51), seed=3) < -200


def test_average_tap_powers_follow_the_table():
    m = TDLModel("TDL-C", 100e-9, 0.0)
    meas = tdl_channel.measured_pdp(m, FS, 3000, seed=4)
    assert rms_delay_spread(m.delays_s, meas) == pytest.approx(100e-9, rel=0.05)
    np.testing.assert_allclose(meas, m.powers, rtol=0.12)


def test_time_correlation_is_jakes():
    m = TDLModel("TDL-C", 100e-9, 100.0)
    lags = np.linspace(0, 0.02, 21)
    rho = tdl_channel.time_autocorrelation(m, FS, lags, 300, seed=5)
    assert np.max(np.abs(rho - j0(2 * np.pi * 100.0 * lags))) < 0.06


@pytest.mark.parametrize("name", ["TDL-A", "TDL-C"])
def test_frequency_correlation_is_transform_of_pdp(name):
    c = Carrier(mu=1, n_rb=51)
    m = TDLModel(name, 300e-9, 0.0)
    sim = tdl_channel.frequency_correlation(m, c, 60, 300, seed=6)
    th = tdl_channel.frequency_correlation_theory(m, np.arange(61) * c.scs_hz)
    assert np.max(np.abs(sim - th)) < 0.06


def test_deep_fade_tail_is_rayleigh():
    tail = tdl_channel.rayleigh_tail(TDLModel("TDL-C", 100e-9, 0.0), Carrier(), 4000, seed=7,
                                     xs=(1e-2, 1e-1, 1.0))
    assert max(abs(t["z"]) for t in tail) < 4


def test_fading_link_matches_expected_errors_for_drawn_channels():
    params = {"modulation": "QPSK", "mu": 1, "n_rb": 51,
              "channel": {"profile": "TDL-C", "delay_spread_ns": 100, "max_doppler_hz": 10}}
    r = run_point(ofdm_fading.trial, params, 10.0, StopRule(target_errors=3000, max_trials=200, min_trials=40), 8)
    expected = r.extra["expected_bit_errors"] / r.bits
    gap = ebn0_for_ber(expected, "QPSK", ber_qam_rayleigh) - ebn0_for_ber(r.ber, "QPSK", ber_qam_rayleigh)
    assert abs(gap) < 0.25


def test_estimated_csi_not_yet_available():
    params = {"modulation": "QPSK", "receiver": {"csi": "ls"}}
    with pytest.raises(ValueError):
        ofdm_fading.trial(params, 10.0, np.random.default_rng(0))


def test_cli_quick_runs(tmp_path):
    assert main(["run", str(CONFIGS / "tdl_channel.yaml"), "--quick", "--out", str(tmp_path / "tdl")]) == 0
    for f in ("pdp.png", "time_correlation.png", "frequency_correlation.png", "channel_time_frequency.png",
              "checks.csv"):
        assert (tmp_path / "tdl" / f).exists(), f
    assert main(["run", str(CONFIGS / "ofdm_fading.yaml"), "--quick", "--out", str(tmp_path / "fad"),
                 "--set", "params.modulations={QPSK: {ebn0_db: [10]}}",
                 "--set", "stop.min_trials=20"]) == 0
    s = json.loads((tmp_path / "fad" / "summary.json").read_text())
    assert s["link_checked_points"] == 1


@pytest.mark.slow
def test_full_tdl_characterisation_passes(tmp_path):
    assert main(["run", str(CONFIGS / "tdl_channel.yaml"), "--out", str(tmp_path), "--check"]) == 0


@pytest.mark.slow
def test_full_fading_sweep_passes(tmp_path):
    assert main(["run", str(CONFIGS / "ofdm_fading.yaml"), "--out", str(tmp_path), "-j", "0", "--check"]) == 0
