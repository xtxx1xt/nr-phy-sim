"""Synchronisation: PSS / SSS sequences, SS/PBCH block mapping, timing, CFO and cell identity."""

import copy
from pathlib import Path

import numpy as np
import pytest

from nrsim import ofdm
from nrsim.config import load_config
from nrsim.experiments import synchronization as ex
from nrsim.nr import Carrier, map_ssb, pss_sequence, ssb_first_subcarrier, ssb_grid, sss_sequence
from nrsim.receiver import SyncConfig, rotate, synchronize
from nrsim.receiver import sync
from nrsim.theory import cfo_cp_std, timing_crb

ROOT = Path(__file__).resolve().parents[1]
C = Carrier(mu=1, n_rb=51)


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs" / "synchronization.yaml")


def _signal(carrier, cell, cfo, delay, rng, start_symbol=2, rb_start=None, load=True):
    """One slot with a block, after ``delay`` samples of nothing; returns the samples and the true timing."""
    shape = (carrier.n_sc, 14)
    grid = (1 - 2 * rng.integers(0, 2, shape)).astype(complex) if load else np.zeros(shape, dtype=complex)
    x = ofdm.modulate(map_ssb(grid, ssb_grid(cell, rng), carrier, start_symbol, rb_start), carrier, 0)
    x = rotate(np.concatenate([np.zeros(delay), x, np.zeros(50)]), cfo, carrier.fft_size)
    return x, delay + int(carrier.symbol_starts(0)[start_symbol] + carrier.cp_lengths(0)[start_symbol])


# --- sequences and mapping --------------------------------------------------------------------

def test_sequences_equal_an_independent_implementation():
    ref = np.load(ROOT / "tests" / "data" / "py3gpp_sync_vectors.npz")
    signs = lambda b: 1 - 2.0 * np.unpackbits(b, axis=-1, count=127)  # noqa: E731
    np.testing.assert_array_equal([pss_sequence(i) for i in range(3)], signs(ref["pss"]))
    np.testing.assert_array_equal([sss_sequence(c // 3, c % 3) for c in range(1008)], signs(ref["sss"]))


def test_pss_is_an_m_sequence_in_three_shifts():
    d = pss_sequence(0)
    for shift in range(1, 127):
        assert d @ np.roll(d, shift) == -1                          # ideal periodic autocorrelation
    for n2 in (1, 2):
        np.testing.assert_array_equal(pss_sequence(n2), np.roll(d, -43 * n2))
    with pytest.raises(ValueError):
        pss_sequence(3)


def test_the_1008_sss_differ_clearly():
    table = np.stack([sss_sequence(c // 3, c % 3) for c in range(1008)])
    g = np.abs(table @ table.T)
    np.fill_diagonal(g, 0)
    assert g.max() < 127 / 2


def test_block_mapping_table():
    b = ssb_grid(3 * 100 + 1, np.random.default_rng(0))
    np.testing.assert_array_equal(b[56:183, 0], pss_sequence(1))
    np.testing.assert_array_equal(b[56:183, 2], sss_sequence(100, 1))
    used = [np.flatnonzero(b[:, i]) for i in range(4)]
    np.testing.assert_array_equal(used[0], np.arange(56, 183))
    np.testing.assert_array_equal(used[2], np.r_[0:48, 56:183, 192:240])
    assert used[1].size == used[3].size == 240
    np.testing.assert_allclose(np.abs(b[b != 0]), 1.0)


def test_block_position_in_the_carrier():
    assert ssb_first_subcarrier(C) == 15 * 12
    grid = map_ssb(np.zeros((C.n_sc, 14)), np.ones((240, 4)), C, start_symbol=8, rb_start=3)
    rows, cols = np.nonzero(grid)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (36, 275, 8, 11)
    for bad in (dict(start_symbol=11), dict(rb_start=32)):
        with pytest.raises(ValueError):
            map_ssb(np.zeros((C.n_sc, 14)), np.ones((240, 4)), C, **bad)


# --- the steps --------------------------------------------------------------------------------

@pytest.mark.parametrize("cfo", [0.25, 0.5, 0.75])
def test_an_offset_scales_the_peak_by_sinc_squared(cfo):
    s = sync.pss_waveform(0, C)
    peak = np.abs(np.vdot(s, rotate(s, cfo, C.fft_size))) ** 2 / np.vdot(s, s).real ** 2
    assert peak == pytest.approx(np.sinc(cfo) ** 2, abs=0.005)       # exact only for a waveform of constant envelope


def test_the_cyclic_prefix_sees_only_the_fraction():
    rng = np.random.default_rng(1)
    for cfo in (-2.3, -0.3, 0.2, 1.2):
        r, t = _signal(C, 5, cfo, 300, rng, load=False)
        assert sync.fractional_cfo(r, t, C, coarse_cfo=round(2 * cfo) / 2) == pytest.approx((cfo + 0.5) % 1 - 0.5, abs=0.02)


@pytest.mark.parametrize("cfo", [-2.9, -1.0, -0.5, 0.0, 0.49, 1.5, 2.6])
def test_noiseless_synchronisation(cfo):
    rng = np.random.default_rng(2)
    for cell in (0, 500, 1007):
        r, t = _signal(C, cell, cfo, 777, rng)
        res = synchronize(r, C)
        assert res.timing == pytest.approx(t, abs=0.05)
        assert res.cfo == pytest.approx(cfo, abs=0.02)
        assert res.cell_id == cell


@pytest.mark.parametrize("carrier, start_symbol, rb_start", [
    (Carrier(mu=0, n_rb=25), 2, 0), (Carrier(mu=1, n_rb=20, n_fft=256), 8, None), (Carrier(mu=1, n_rb=106), 2, 80),
    (Carrier(mu=3, n_rb=66), 4, 5)])
def test_other_numerologies_fft_sizes_and_positions(carrier, start_symbol, rb_start):
    r, t = _signal(carrier, 321, 1.3, 400, np.random.default_rng(3), start_symbol, rb_start)
    res = synchronize(r, carrier, SyncConfig(start_symbol=start_symbol, rb_start=rb_start))
    assert res.timing == pytest.approx(t, abs=0.1)
    assert res.cfo == pytest.approx(1.3, abs=0.03)
    assert res.cell_id == 321


def test_a_fraction_of_a_sample_is_recovered():
    r, t = _signal(C, 10, 0.4, 500, np.random.default_rng(4))
    f = np.fft.fftfreq(r.size)
    for fraction in (-0.4, 0.1, 0.45):
        late = np.fft.ifft(np.fft.fft(r) * np.exp(-2j * np.pi * f * fraction))
        assert synchronize(late, C).timing == pytest.approx(t + fraction, abs=0.05)


def test_without_the_grid_a_whole_subcarrier_hides_the_pss():
    rng = np.random.default_rng(5)
    r, t = _signal(C, 1, 1.0, 600, rng)
    assert sync.pss_search(r, C)[0] == t
    assert abs(sync.pss_search(r, C, SyncConfig(max_cfo=0.0))[0] - t) > 2


def test_invalid_input():
    with pytest.raises(ValueError):
        synchronize(np.zeros(3000, dtype=complex), C)
    for bad in (dict(max_cfo=-1), dict(grid_step=0), dict(cp_fraction=0), dict(cp_fraction=1.5), dict(filter_transition=-1)):
        with pytest.raises(ValueError):
            SyncConfig(**bad)


# --- theory -----------------------------------------------------------------------------------

def test_cfo_theory_reduces_to_the_textbook_form_for_white_signals():
    L, n_fft = 72, 1024
    for g in (0.5, 1.0, 10.0):
        got = cfo_cp_std([(L, np.ones(n_fft))] * 3, np.ones(n_fft), n_fft, 1 / g)
        assert got == pytest.approx(np.sqrt(1 / (3 * L * g) + 1 / (6 * L * g**2)) / (2 * np.pi), rel=1e-9)


def test_timing_bound_equals_the_numerical_fisher_information():
    k, snr, n_fft = np.arange(127) - 63.0, 2.0, 1024
    derivative = -2j * np.pi * k / n_fft * pss_sequence(0)            # d/dtau of the spectrum
    s = pss_sequence(0) + 0j
    own = derivative - s * np.vdot(s, derivative) / np.vdot(s, s)     # the unknown phase removes the part along s
    fisher = 2 * snr * np.vdot(own, own).real
    assert n_fft * timing_crb(k, 127 * snr) == pytest.approx(1 / np.sqrt(fisher), rel=1e-9)


# --- the experiment ---------------------------------------------------------------------------

def test_awgn_errors_follow_the_theory(cfg):
    p = {**cfg["params"], "kind": "snr", "channel": "AWGN"}
    rng = np.random.default_rng(6)
    out = [ex.trial(p, 6.0, rng) for _ in range(150)]
    assert sum(o["block_errors"] for o in out) == 0
    carrier = ex.make_carrier(p)
    timing, cfo = (np.sqrt(np.mean([o[k] for o in out])) for k in ("timing_sq", "cfo_sq"))
    assert timing == pytest.approx(ex.timing_bound(6.0, carrier), rel=0.25)
    assert cfo == pytest.approx(ex.cfo_reference(6.0, carrier, ex.make_sync(p)), rel=0.25)
    assert np.mean([o["cell"] for o in out]) == 1.0


def test_fading_truth_is_the_first_path(cfg):
    p = {**cfg["params"], "kind": "snr", "channel": {"profile": "TDL-C", "delay_spread_ns": 1, "max_doppler_hz": 0}}
    rng = np.random.default_rng(7)
    out = [ex.trial(p, 40.0, rng) for _ in range(10)]                 # hardly any delay spread: like a single path
    assert max(abs(o["timing"]) for o in out) < 0.3


def test_acceptance_logic(cfg):
    params = cfg["params"]
    carrier, sc = ex.make_carrier(params), ex.make_sync(params)
    rows = []
    for name in ("AWGN", "TDL"):
        for x in (-10, -5, 0, 5, 10, 20):
            rows.append({"channel": name, "snr_db": float(x), "detection_rate": 1.0 if x >= -5 else 0.2, "timing_mean": 0.0,
                         "timing_rmse": 1.05 * float(ex.timing_bound(x, carrier)),
                         "timing_bound": float(ex.timing_bound(x, carrier)),
                         "cfo_rmse_hz": 1.05 * ex.cfo_reference(x, carrier, sc) * 3e4,
                         "cfo_theory_hz": ex.cfo_reference(x, carrier, sc) * 3e4})
    scan = [{"cfo": e, "with_grid": 1.0, "without_grid": float(e < 0.7)} for e in (0, 0.5, 1, 2)]
    good = ex.summarize(rows, scan, params)
    assert good["passed"] and good["snr_db_for_90_percent_detection"]["AWGN"] == pytest.approx(-5.62, abs=0.01)
    for i, key, value in ((2, "timing_rmse", 1.0), (3, "cfo_rmse_hz", 5.0), (2, "detection_rate", 0.99),
                          (11, "cfo_rmse_hz", 1.0)):
        bad = copy.deepcopy(rows)
        bad[i][key] = value
        assert not ex.summarize(bad, scan, params)["passed"], key
    assert not ex.summarize(rows, [{**s, "without_grid": 1.0} for s in scan], params)["passed"]


@pytest.mark.slow
def test_full_experiment_passes(cfg, tmp_path):
    assert ex.run(cfg, tmp_path, workers=0, log=lambda *a: None)["passed"]
