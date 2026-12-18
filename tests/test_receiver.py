import json
from pathlib import Path

import numpy as np
import pytest

from nrsim.channel import TDLChannel, TDLModel
from nrsim.cli import main
from nrsim.experiments import ce_compare, ofdm_fading
from nrsim.metrics import nmse_db
from nrsim.nr import Carrier, DmrsConfig, PdschConfig, dmrs_grid
from nrsim.receiver import estimate_ls, interpolate_frequency, ls_at_pilots, mmse, mmse_biased, time_weights, zf

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
C = Carrier(mu=1, n_rb=51)
CFG = PdschConfig()


def _rx_grid(H, n0=0.0, seed=0, slot=0, cfg=CFG):
    """Y = H X + W on the resource grid (DM-RS only matters for estimation)."""
    rng = np.random.default_rng(seed)
    X = dmrs_grid(C, cfg, slot)
    W = np.sqrt(n0 / 2) * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
    return H * X + W


# --- time interpolation weights --------------------------------------------------------------

@pytest.mark.parametrize("mode", ["nearest", "average", "linear"])
def test_time_weights_rows_sum_to_one(mode):
    for d in [(2,), (2, 11), (2, 7, 11), (2, 5, 8, 11)]:
        np.testing.assert_allclose(time_weights(d, 14, mode).sum(axis=1), 1.0)


def test_time_weights_values():
    np.testing.assert_allclose(time_weights((2, 11), 14, "average"), 0.5)
    W = time_weights((2, 11), 14, "nearest")
    assert W[6].tolist() == [1, 0] and W[7].tolist() == [0, 1]
    L = time_weights((2, 11), 14, "linear")
    np.testing.assert_allclose(L[2], [1, 0])
    np.testing.assert_allclose(L[11], [0, 1])
    np.testing.assert_allclose(L[0], [11 / 9, -2 / 9])          # extrapolated before the first DM-RS


def test_single_dmrs_symbol_is_constant_in_time():
    for mode in ("nearest", "average", "linear"):
        np.testing.assert_allclose(time_weights((2,), 14, mode), 1.0)


def test_bad_time_mode():
    with pytest.raises(ValueError):
        time_weights((2, 11), 14, "cubic")


# --- LS estimation ---------------------------------------------------------------------------

def test_frequency_interpolation_is_exact_for_linear_channels():
    k_p = np.arange(0, 612, 2)
    h = (0.3 + 0.1j) + (0.002 - 0.001j) * np.arange(612)
    np.testing.assert_allclose(interpolate_frequency(k_p, h[k_p], 612)[:611], h[:611], atol=1e-12)


def test_ls_is_exact_for_noiseless_flat_channel():
    H = np.full((C.n_sc, 14), 0.7 - 0.2j)
    np.testing.assert_allclose(estimate_ls(_rx_grid(H), C, CFG, 0), H, atol=1e-12)


def test_linear_time_interpolation_tracks_a_linearly_changing_channel():
    l = np.arange(14)
    H = np.ones((C.n_sc, 1)) * (1.0 + 0.05j * l)[None, :]
    Y = _rx_grid(H)
    assert nmse_db(H, estimate_ls(Y, C, CFG, 0, "linear")) < -250
    assert nmse_db(H, estimate_ls(Y, C, CFG, 0, "average")) > -30


def test_ls_pilot_error_variance_is_n0_over_pilot_power():
    rng = np.random.default_rng(1)
    H = (rng.standard_normal((C.n_sc, 14)) + 1j * rng.standard_normal((C.n_sc, 14))) / np.sqrt(2)
    for groups, pilot_power in [(2, 2.0), (1, 1.0)]:
        cfg = PdschConfig(dmrs=DmrsConfig(cdm_groups_without_data=groups))
        errs = []
        for seed in range(40):
            k, sym, H_ls = ls_at_pilots(_rx_grid(H, n0=0.1, seed=seed, cfg=cfg), C, cfg, 0)
            errs.append(H_ls - H[np.ix_(k, sym)])
        assert np.mean(np.abs(np.concatenate(errs)) ** 2) == pytest.approx(0.1 / pilot_power, rel=0.03)


def test_ls_on_static_tdl_channel_is_limited_only_by_interpolation():
    rng = np.random.default_rng(2)
    ch = TDLChannel(TDLModel("TDL-C", 100e-9, 0.0), C.sample_rate, rng)
    H = ch.frequency_response(ch.sample_gains(C.slot_samples(0)), C, 0)
    assert nmse_db(H, estimate_ls(_rx_grid(H), C, CFG, 0, "average")) < -30


# --- equalisers ------------------------------------------------------------------------------

def test_siso_mmse_after_bias_removal_equals_zf():
    rng = np.random.default_rng(3)
    h = rng.standard_normal(500) + 1j * rng.standard_normal(500)
    y = rng.standard_normal(500) + 1j * rng.standard_normal(500)
    for a, b in zip(zf(y, h, 0.3), mmse(y, h, 0.3)):
        np.testing.assert_allclose(a, b)


def test_biased_mmse_has_lower_mse_than_zf():
    rng = np.random.default_rng(4)
    n, n0 = 200_000, 0.5
    x = (rng.choice([-1, 1], n) + 1j * rng.choice([-1, 1], n)) / np.sqrt(2)
    h = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    y = h * x + np.sqrt(n0 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    z, _ = mmse_biased(y, h, n0)
    assert np.mean(np.abs(z - x) ** 2) < 0.5 * np.mean(np.abs(y / h - x) ** 2)


# --- links -----------------------------------------------------------------------------------

def test_fading_trial_runs_with_estimated_csi_and_rejects_unknown_csi():
    for rx in ({"csi": "ls", "time_interp": "linear", "equalizer": "mmse"}, {"csi": "lmmse"},
               {"csi": "lmmse", "prior": "matched_exponential"}):
        out = ofdm_fading.trial({"modulation": "QPSK", "receiver": rx}, 15.0, np.random.default_rng(5))
        assert out["bits"] > 0 and out["bit_errors"] >= 0
    with pytest.raises(ValueError):
        ofdm_fading.trial({"modulation": "QPSK", "receiver": {"csi": "ml"}}, 15.0, np.random.default_rng(5))


def test_compare_trial_shares_one_link_between_receivers():
    params = {"modulation": "16QAM", "channel": {"profile": "TDL-C", "delay_spread_ns": 100, "max_doppler_hz": 10}}
    out = ce_compare.trial(params, 20.0, np.random.default_rng(6))
    assert out["bit_errors"] == out["errors|ideal CSI"]
    assert out["se|ideal CSI"] == 0.0
    for name in ce_compare.RECEIVERS:
        assert f"errors|{name}" in out and f"se|{name}" in out


def test_cli_quick_run(tmp_path):
    assert main(["run", str(CONFIGS / "ce_compare.yaml"), "--quick", "--out", str(tmp_path),
                 "--set", "params.snr_db=[10, 30]", "--set", "stop.min_trials=20"]) == 0
    for f in ("results.csv", "ber_channel_estimation.png", "nmse_channel_estimation.png"):
        assert (tmp_path / f).exists(), f
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["ideal_csi_never_beaten"] and s["pilot_nmse_worst_error_db"] < 0.2


@pytest.mark.slow
def test_full_comparison_passes(tmp_path):
    assert main(["run", str(CONFIGS / "ce_compare.yaml"), "--out", str(tmp_path), "-j", "0", "--check"]) == 0
