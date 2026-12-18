import json
from pathlib import Path

import numpy as np
import pytest

from nrsim.channel import TDLModel
from nrsim.cli import main
from nrsim.experiments import tdl_channel
from nrsim.experiments.ofdm_fading import estimate_channel, make_prior, transmit_slot
from nrsim.nr import Carrier, PdschConfig
from nrsim.receiver import ChannelPrior, frequency_filter, predicted_mse, time_filter
from nrsim.utils import esn0_db_to_n0

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
C = Carrier(mu=1, n_rb=51)
K_PILOT = tuple(range(0, C.n_sc, 2))


@pytest.mark.parametrize("prior", [ChannelPrior("exponential", 100e-9, 0, 0), ChannelPrior("uniform", 1e-6, 0, 0),
                                   ChannelPrior("TDL-C", 100e-9, 0, 2.6e-7)])
def test_frequency_correlation_is_a_valid_correlation(prior):
    df = np.arange(-50, 51) * C.scs_hz
    r = prior.freq_correlation(df)
    assert r[50] == pytest.approx(1.0)                                  # unit power
    np.testing.assert_allclose(r[::-1], np.conj(r), atol=1e-12)         # Hermitian symmetry
    assert np.all(np.abs(r) <= 1 + 1e-12)


def test_tdl_prior_matches_channel_frequency_correlation():
    m = TDLModel("TDL-A", 300e-9, 0.0)
    df = np.arange(0, 200) * C.scs_hz
    np.testing.assert_allclose(np.abs(ChannelPrior("TDL-A", 300e-9, 0, 0).freq_correlation(df)),
                               tdl_channel.frequency_correlation_theory(m, df), atol=1e-12)


def test_exponential_and_uniform_closed_forms():
    df = np.array([0.0, 1e6, 3e6])
    np.testing.assert_allclose(ChannelPrior("exponential", 1e-7, 0, 0).freq_correlation(df),
                               1 / (1 + 2j * np.pi * df * 1e-7))
    np.testing.assert_allclose(np.abs(ChannelPrior("uniform", 1e-6, 0, 0).freq_correlation(np.array([1e6]))), 0,
                               atol=1e-12)                              # first null at 1/T


@pytest.mark.parametrize("snr_db", [0.0, 15.0, 30.0])
def test_lmmse_achieves_its_predicted_mse_when_the_prior_is_true(snr_db):
    """Draw channels from the prior's own covariance: the empirical MSE must equal the formula."""
    prior = ChannelPrior("exponential", 300e-9, 0, 0)
    sigma2 = float(esn0_db_to_n0(snr_db)) / 2.0                         # 3 dB DM-RS boost
    W, mse = frequency_filter(prior, K_PILOT, C.n_sc, C.scs_hz, sigma2)
    k = np.arange(C.n_sc)
    R = prior.freq_correlation((k[:, None] - k[None, :]) * C.scs_hz)
    L = np.linalg.cholesky(R + 1e-10 * np.eye(C.n_sc))
    rng = np.random.default_rng(int(snr_db))
    n = 400
    H = L @ ((rng.standard_normal((C.n_sc, n)) + 1j * rng.standard_normal((C.n_sc, n))) / np.sqrt(2))
    noise = np.sqrt(sigma2 / 2) * (rng.standard_normal((len(K_PILOT), n)) + 1j * rng.standard_normal((len(K_PILOT), n)))
    H_hat = W @ (H[list(K_PILOT)] + noise)
    assert np.mean(np.abs(H_hat - H) ** 2) == pytest.approx(np.mean(mse), rel=0.08)
    assert np.mean(mse) < sigma2                                        # better than LS at the pilots


def test_predicted_mse_falls_with_snr():
    prior = ChannelPrior("exponential", 100e-9, 10.0, 0)
    mses = [predicted_mse(C, PdschConfig(), float(esn0_db_to_n0(s)), prior) for s in (0, 10, 20, 30)]
    assert all(a > b for a, b in zip(mses, mses[1:]))


def test_time_filter_limits():
    t = tuple(np.arange(14) * 35.7e-6)
    slow = time_filter(ChannelPrior("exponential", 1e-7, 0.0, 0), (t[2], t[11]), t, 0.01)
    np.testing.assert_allclose(slow, 1 / 2.01, rtol=1e-6)            # static channel: (shrunk) average
    fast = time_filter(ChannelPrior("exponential", 1e-7, 500.0, 0), (t[2], t[11]), t, 1e-6)
    np.testing.assert_allclose(fast[2], [1, 0], atol=1e-4)            # at a DM-RS symbol: that symbol
    np.testing.assert_allclose(fast[11], [0, 1], atol=1e-4)


def test_make_prior_variants():
    link = transmit_slot({"modulation": "QPSK", "channel": {"profile": "TDL-A", "delay_spread_ns": 30,
                                                           "max_doppler_hz": 70}}, 0.1, np.random.default_rng(0))
    g = make_prior(link, "true")
    assert (g.profile, g.max_doppler_hz) == ("TDL-A", 70.0) and g.delay_spread_s == pytest.approx(30e-9)
    assert g.delay_offset_s == pytest.approx(8 / C.sample_rate)
    e = make_prior(link, "matched_exponential")
    assert e.profile == "exponential" and e.delay_spread_s == pytest.approx(30e-9)
    d = make_prior(link, {"delay_spread_ns": 200, "max_doppler_hz": 5, "delay_offset_ns": 0})
    assert (d.profile, d.delay_offset_s) == ("exponential", 0.0) and d.delay_spread_s == pytest.approx(200e-9)
    with pytest.raises(ValueError):
        estimate_channel(link, {"csi": "lmmse"})                       # needs n0


def test_lmmse_beats_ls_on_the_simulated_link():
    params = {"modulation": "16QAM", "channel": {"profile": "TDL-C", "delay_spread_ns": 100, "max_doppler_hz": 10}}
    rng = np.random.default_rng(1)
    n0 = float(esn0_db_to_n0(10.0))
    err = {"ls": 0.0, "lmmse": 0.0, "exp": 0.0}
    for _ in range(10):
        link = transmit_slot(params, n0, rng)
        for name, rx in (("ls", {"csi": "ls"}), ("lmmse", {"csi": "lmmse"}),
                         ("exp", {"csi": "lmmse", "prior": "matched_exponential"})):
            err[name] += np.mean(np.abs(estimate_channel(link, rx, n0) - link["H"]) ** 2)
    assert err["lmmse"] < err["exp"] < err["ls"] / 4                  # genie < practical << LS


def test_cli_quick_runs(tmp_path):
    for cfg, fig in (("ce_compare.yaml", "nmse_channel_estimation.png"), ("lmmse_mismatch.yaml", "nmse_lmmse_mismatch.png")):
        out = tmp_path / cfg
        assert main(["run", str(CONFIGS / cfg), "--quick", "--out", str(out),
                     "--set", "params.snr_db=[10, 30]", "--set", "stop.min_trials=20"]) == 0
        assert (out / fig).exists()
        s = json.loads((out / "summary.json").read_text())
        assert s["ideal_csi_never_beaten"]


@pytest.mark.slow
def test_full_mismatch_study_passes(tmp_path):
    assert main(["run", str(CONFIGS / "lmmse_mismatch.yaml"), "--out", str(tmp_path), "-j", "0", "--check"]) == 0
