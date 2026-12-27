"""Spatial multiplexing: antenna correlation, the MIMO TDL channel, ZF / MMSE detection and its soft output."""

import copy
import csv
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from nrsim.channel import MimoTDLChannel, TDLChannel, TDLModel, antenna_correlation, matrix_sqrt, spatial_correlation
from nrsim.config import load_config
from nrsim.experiments import mimo_detection as md
from nrsim.modulation import constellation, demodulate, modulate
from nrsim.nr import Carrier, layer_demap, layer_map
from nrsim.receiver import mimo_mmse, mimo_mmse_biased, mimo_sinr, mimo_zf, zf
from nrsim.theory import ber_qam_rayleigh

ROOT = Path(__file__).resolve().parents[1]
C = Carrier(mu=1, n_rb=20)


def _cn(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


@pytest.fixture(scope="module")
def params():
    return load_config(ROOT / "configs" / "mimo_detection.yaml")["params"]


# --- antenna correlation ---------------------------------------------------------------------

def test_antenna_correlation_matrices():
    np.testing.assert_allclose(antenna_correlation(2, 0.3), [[1, 0.3], [0.3, 1]])
    a, b, c = 0.9 ** (1 / 9), 0.9 ** (4 / 9), 0.9
    np.testing.assert_allclose(antenna_correlation(4, 0.9), [[1, a, b, c], [a, 1, a, b], [b, a, 1, a], [c, b, a, 1]])
    np.testing.assert_array_equal(antenna_correlation(4, 0.0), np.eye(4))
    np.testing.assert_array_equal(antenna_correlation(1, 0.9), [[1]])
    with pytest.raises(ValueError):
        antenna_correlation(2, 1.0)


def test_spatial_correlation_is_the_kronecker_product_with_the_gnb_first():
    R = spatial_correlation("medium", 2, 2)
    np.testing.assert_allclose(R, [[1, 0.9, 0.3, 0.27], [0.9, 1, 0.27, 0.3], [0.3, 0.27, 1, 0.9], [0.27, 0.3, 0.9, 1]])
    np.testing.assert_array_equal(spatial_correlation("low", 4, 4), np.eye(16))
    with pytest.raises(ValueError):
        spatial_correlation("extreme", 2, 2)


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_tabulated_matrices_are_valid_correlations(level):
    for n_tx, n_rx in product((1, 2, 4), repeat=2):
        R = spatial_correlation(level, n_tx, n_rx)
        np.testing.assert_allclose(np.diag(R), 1.0)
        assert np.linalg.eigvalsh(R)[0] > -1e-12, (n_tx, n_rx)


def test_the_4x4_matrices_need_the_correction_of_the_specification():
    """With 4 digits a = 0.00012 works and 0.00011 does not: agrees with the value in TS 36.101 B.2.3."""
    for alpha, beta in ((0.3, 0.9), (0.9, 0.9)):
        R = np.kron(antenna_correlation(4, alpha), antenna_correlation(4, beta))
        smallest = {a: np.linalg.eigvalsh(np.round((R + a * np.eye(16)) / (1 + a), 4))[0] for a in (0.0, 1.1e-4, 1.2e-4)}
        assert smallest[0.0] < 0 and smallest[1.1e-4] < 0 < smallest[1.2e-4]


def test_matrix_sqrt():
    R = spatial_correlation("high", 2, 2)
    root = matrix_sqrt(R)
    np.testing.assert_allclose(root @ root.conj().T, R, atol=1e-12)
    with pytest.raises(ValueError):
        matrix_sqrt(np.array([[1, 2], [2, 1]]))


# --- MIMO TDL channel ------------------------------------------------------------------------

@pytest.mark.parametrize("fd", [0.0, 10.0, 500.0])
def test_one_antenna_pair_is_the_siso_channel(fd):
    model, x = TDLModel("TDL-C", 100e-9, fd), _cn(np.random.default_rng(0), C.slot_samples(0))
    siso = TDLChannel(model, C.sample_rate, np.random.default_rng(1))
    mimo = MimoTDLChannel(model, C.sample_rate, np.random.default_rng(1), 1, 1)
    out, (y, gains) = siso(x, t0=0.3), mimo(x[None], t0=0.3)
    np.testing.assert_allclose(y[0], out.y, atol=1e-10)
    np.testing.assert_allclose(mimo.frequency_response(gains, C)[..., 0, 0], siso.frequency_response(out.gains, C),
                               atol=1e-10)


def test_output_is_the_sum_over_the_transmit_antennas():
    ch = MimoTDLChannel(TDLModel("TDL-A", 100e-9, 200.0), C.sample_rate, np.random.default_rng(2), 2, 3,
                        np.kron(antenna_correlation(3, 0.5), antenna_correlation(2, 0.7)))
    x = _cn(np.random.default_rng(3), 3, C.slot_samples(0))
    parts = sum(ch(x * (np.arange(3) == t)[:, None])[0] for t in range(3))
    np.testing.assert_allclose(ch(x)[0], parts, atol=1e-10)
    with pytest.raises(ValueError):
        ch(x[:2])


def test_channel_has_the_requested_correlation_and_power():
    R = spatial_correlation("medium", 2, 2)
    rng, vecs = np.random.default_rng(4), []
    for _ in range(600):
        ch = MimoTDLChannel(TDLModel("TDL-C", 300e-9, 10.0), C.sample_rate, rng, 2, 2, R)
        g = ch.gains_at(np.array([0.0]))[0]                                   # (P, Nr, Nt)
        vecs.append((g / np.sqrt(ch.model.powers)[:, None, None]).swapaxes(1, 2).reshape(-1, 4))   # vec(): columns first
    v = np.concatenate(vecs)
    np.testing.assert_allclose(v.T @ v.conj() / len(v), R, atol=0.04)


@pytest.mark.parametrize("n", [2, 4])
def test_slot_obeys_y_equals_hx(params, n):
    link = md.transmit_mimo_slot({**params, "modulation": "64QAM"}, 1e-30, np.random.default_rng(5), n, n, "low")
    d = layer_map(modulate(link["bits"], "64QAM"), n)
    err = link["y"] - np.einsum("krt,tk->kr", link["H"], d)
    assert np.mean(np.abs(err) ** 2) < 1e-5 * np.mean(np.abs(link["y"]) ** 2)         # what is left is Doppler ICI


# --- layer mapping ---------------------------------------------------------------------------

def test_layer_mapping():
    d = np.arange(12)
    np.testing.assert_array_equal(layer_map(d, 4), [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11]])   # Table 7.3.1.3-1
    for v in (1, 2, 3, 4):
        np.testing.assert_array_equal(layer_demap(layer_map(d, v)), d)
    for bad in ((d, 5), (d[:5], 2)):
        with pytest.raises(ValueError):
            layer_map(*bad)


# --- detectors -------------------------------------------------------------------------------

def test_without_noise_both_detectors_return_the_symbols():
    rng = np.random.default_rng(6)
    H, x = _cn(rng, 50, 4, 3), _cn(rng, 50, 3)
    y = (H @ x[..., None])[..., 0]
    np.testing.assert_allclose(mimo_zf(y, H, 0.1)[0], x, atol=1e-9)
    np.testing.assert_allclose(mimo_mmse(y, H, 1e-13)[0], x, atol=1e-6)


def test_one_antenna_reduces_to_the_one_tap_equaliser():
    rng = np.random.default_rng(7)
    h, y = _cn(rng, 100), _cn(rng, 100)
    for f in (mimo_zf, mimo_mmse):
        x, v = f(y[:, None], h[:, None, None], 0.2)
        np.testing.assert_allclose(x[:, 0], zf(y, h, 0.2)[0])
        np.testing.assert_allclose(v[:, 0], zf(y, h, 0.2)[1])


def test_mmse_matches_the_covariance_form_of_the_textbook():
    """Tse & Viswanath eq. 8.66-8.67: SINR_k = h_k^H (N0 I + sum_{i != k} h_i h_i^H)^-1 h_k, filter along K^-1 h_k."""
    rng, n0 = np.random.default_rng(8), 0.3
    H, y = _cn(rng, 4, 4), _cn(rng, 4)
    x, v = mimo_mmse(y, H, n0)
    for k in range(4):
        rest = np.delete(H, k, axis=1)
        f = np.linalg.solve(n0 * np.eye(4) + rest @ rest.conj().T, H[:, k])
        sinr = np.real(np.vdot(f, H[:, k]))
        assert 1 / v[k] == pytest.approx(sinr) and mimo_sinr(H, n0, "mmse")[k] == pytest.approx(sinr)
        assert x[k] == pytest.approx(np.vdot(f, y) / sinr)


def test_reported_noise_is_the_measured_error():
    rng, n0, n = np.random.default_rng(9), 0.1, 200_000
    H = _cn(rng, 3, 3)
    x = modulate(rng.integers(0, 2, 3 * n * 4), "16QAM").reshape(n, 3)
    y = x @ H.T + np.sqrt(n0) * _cn(rng, n, 3)
    batch = np.broadcast_to(H, (n, 3, 3))
    for f in (mimo_zf, mimo_mmse):
        x_hat, v = f(y, batch, n0)
        np.testing.assert_allclose(np.mean(np.abs(x_hat - x) ** 2, axis=0), v[0], rtol=0.02)
        np.testing.assert_allclose(np.mean(x_hat * x.conj(), axis=0), 1.0, atol=0.02)               # unbiased
    z, beta = mimo_mmse_biased(y, batch, n0)
    np.testing.assert_allclose(np.mean(np.abs(z - x) ** 2, axis=0), 1 - beta[0], rtol=0.02)


def test_mmse_sinr_is_never_below_zf():
    H = _cn(np.random.default_rng(10), 2000, 4, 4)
    for n0 in (1e-3, 0.1, 10.0):
        assert np.all(mimo_sinr(H, n0, "mmse") >= mimo_sinr(H, n0, "zf") * (1 - 1e-9))


def test_more_layers_than_receive_antennas_are_refused():
    with pytest.raises(ValueError):
        mimo_zf(np.ones(2), np.ones((2, 3)), 0.1)
    with pytest.raises(ValueError):
        mimo_sinr(np.eye(2), 0.1, "ml")


def test_orthogonal_channel_gives_the_optimal_llrs():
    """With orthogonal columns the streams do not interfere: linear detection equals joint maximum likelihood."""
    rng, n0 = np.random.default_rng(11), 0.4
    H = np.linalg.qr(_cn(rng, 2, 2))[0] * np.array([1.0, 0.6])
    points, labels = constellation("16QAM")
    y = H @ points[[3, 9]] + np.sqrt(n0) * _cn(rng, 2)
    pairs = np.array(list(product(range(16), repeat=2)))
    metric = -np.sum(np.abs(y - points[pairs] @ H.T) ** 2, axis=1) / n0
    bits = labels[pairs].reshape(-1, 8)
    ml = [np.logaddexp.reduce(metric[bits[:, b] == 0]) - np.logaddexp.reduce(metric[bits[:, b] == 1]) for b in range(8)]
    for f in (mimo_zf, mimo_mmse):
        np.testing.assert_allclose(demodulate(*(lambda x, v: (x, "16QAM", v))(*f(y, H, n0)), "logmap"), ml, rtol=1e-9)


# --- statistics ------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 4])
def test_square_zf_performs_like_one_rayleigh_link(n):
    """Nr = Nt leaves one squared Rayleigh variable per stream: no diversity, whatever the number of antennas."""
    snr = np.array([5.0, 15.0, 25.0])
    got = md.ensemble_ber("low", n, n, snr, "QPSK", "zf", n_draws=100_000)
    np.testing.assert_allclose(got, ber_qam_rayleigh(snr - 10 * np.log10(2 * n), "QPSK"), rtol=0.06)


def test_transmit_correlation_scales_the_zf_snr():
    """R_UE = I: the SNR of stream k keeps its distribution and is divided by [R_gNB^-1]_kk."""
    rng, R = np.random.default_rng(12), antenna_correlation(2, 0.9)
    H = _cn(rng, 100_000, 2, 2) @ matrix_sqrt(R).T
    s = mimo_sinr(H, 1.0, "zf")
    assert np.median(s) == pytest.approx(np.log(2) * (1 - 0.9**2), rel=0.02)


def test_trial_and_bad_calibration_point(params):
    points = md.build_points(params)
    ber = next(p for p, x, t in points if t["kind"] == "ber" and t["antennas"] == (2, 2))
    out = md.trial(ber, 15.0, np.random.default_rng(13))
    for det in md.DETECTORS:
        e = [out[f"errors|{lv}|{det}"] for lv in params["correlations"]]
        assert e[0] < e[2] and out[f"expected|high|{det}"] == pytest.approx(e[2], rel=0.1)
    assert out == md.trial(ber, 15.0, np.random.default_rng(13))
    bad = copy.deepcopy(params)
    bad["llr"]["calibration_snr_db"] = 21
    with pytest.raises(ValueError):
        md.build_points(bad)


def _tables(params, zf_shift=0.0, mmse=0.5, high=3.0, claim=1.0, biased=0.8):
    rows = []
    for ant, (i, lv), det, x in product(("2x2", "4x4"), enumerate(params["correlations"]), md.DETECTORS, (20.0, 30.0)):
        ber = 0.01 * [1.0, 2.0, high][i] * (mmse if det == "mmse" else 1.0) * 10 ** ((20 - x) / 10)
        rows.append({"antennas": ant, "correlation": lv, "detector": det, "snr_db": x, "bit_errors": int(1e8 * ber),
                     "ber": ber * 10 ** (zf_shift / 10), "ber_expected": ber})
    rates = [{"receiver": n, "snr_db": 20.0, "bit_per_coded_bit": 0.9 if n in ("ZF", "MMSE") else biased}
             for n in md.LLR_VARIANTS]
    cal = [{"receiver": n, "snr_db": 20.0, "bit_errors": 1000, "error_rate": 0.1 * claim, "error_rate_claimed": 0.1}
           for n in md.LLR_VARIANTS]
    return rows, rates, cal, params


def test_summary_accepts_and_rejects(params):
    assert md.summarize(*_tables(params))["passed"]
    assert not md.summarize(*_tables(params, zf_shift=0.5))["passed"]        # link worse than the drawn channels allow
    assert not md.summarize(*_tables(params, mmse=1.1))["passed"]            # MMSE worse than ZF
    assert not md.summarize(*_tables(params, high=1.5))["passed"]            # high correlation better than medium
    assert not md.summarize(*_tables(params, claim=1.15))["passed"]           # LLRs over-confident
    assert not md.summarize(*_tables(params, biased=0.95))["passed"]         # a scaling mistake that pays


def test_run_writes_tables_and_figures(params, tmp_path):
    p = copy.deepcopy(params)
    p.update(n_rb=20, slots=2, snr_db=[10, 30])
    p["llr"].update(snr_db=[20], calibration_snr_db=20)
    s = md.run({"params": p, "seed": 1}, tmp_path, quick=True, log=lambda *a: None)
    assert len(list(csv.DictReader((tmp_path / "results.csv").open()))) == 2 * 2 * 3 * 2
    for f in ("llr_rate.csv", "llr_calibration.csv", "ber_mimo.png", "mimo_llr.png"):
        assert (tmp_path / f).exists(), f
    assert set(s["snr_db_at_ber_0.01"]) == {"2x2", "4x4"}


@pytest.mark.slow
def test_full_sweep_passes(tmp_path):
    from nrsim.cli import main

    assert main(["run", str(ROOT / "configs" / "mimo_detection.yaml"), "-j", "0", "--check", "--out", str(tmp_path)]) == 0
