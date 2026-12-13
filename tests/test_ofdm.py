import json
from pathlib import Path

import numpy as np
import pytest

from nrsim import ofdm
from nrsim.cli import main
from nrsim.experiments.ofdm_awgn import trial
from nrsim.metrics import evm_db, evm_rms
from nrsim.modulation import modulate
from nrsim.nr import Carrier, PdschConfig, extract_data, map_to_grid, n_data_re
from nrsim.sim import StopRule, run_point
from nrsim.theory import snr_gap_db


def _slot(c, cfg, slot, rng, mod="256QAM"):
    m = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8}[mod]
    data = modulate(rng.integers(0, 2, n_data_re(c, cfg) * m, dtype=np.int8), mod)
    return data, map_to_grid(data, c, cfg, slot)


@pytest.mark.parametrize("mu,n_rb", [(0, 52), (1, 51), (1, 273), (2, 66)])
def test_loopback_is_lossless(mu, n_rb):
    c, cfg, rng = Carrier(mu=mu, n_rb=n_rb), PdschConfig(), np.random.default_rng(0)
    for slot in range(c.slots_per_subframe):
        data, grid = _slot(c, cfg, slot, rng)
        back = ofdm.demodulate(ofdm.modulate(grid, c, slot), c, slot)
        assert evm_db(grid[grid != 0], back[grid != 0]) < -250     # numerically exact
        np.testing.assert_allclose(extract_data(back, c, cfg), data, atol=1e-12)


def test_cp_is_copy_of_symbol_tail():
    c, rng = Carrier(), np.random.default_rng(1)
    _, grid = _slot(c, PdschConfig(), 0, rng)
    x = ofdm.modulate(grid, c, 0)
    for start, cp in zip(c.symbol_starts(0), c.cp_lengths(0)):
        np.testing.assert_allclose(x[start:start + cp], x[start + c.fft_size:start + c.fft_size + cp])


def test_unitary_fft_preserves_energy_per_symbol():
    c, rng = Carrier(), np.random.default_rng(2)
    _, grid = _slot(c, PdschConfig(), 0, rng)
    x = ofdm.modulate(grid, c, 0)
    for l, (start, cp) in enumerate(zip(c.symbol_starts(0), c.cp_lengths(0))):
        body = x[start + cp:start + cp + c.fft_size]
        assert np.sum(np.abs(body) ** 2) == pytest.approx(np.sum(np.abs(grid[:, l]) ** 2))


def test_single_subcarrier_lands_on_expected_frequency():
    c = Carrier()
    grid = np.zeros((c.n_sc, 14), complex)
    k = c.n_sc // 2 + 10                      # 10 subcarriers above DC
    grid[k, 5] = 1.0
    x = ofdm.modulate(grid, c, 0)
    start = c.symbol_starts(0)[5] + c.cp_lengths(0)[5]
    body = x[start:start + c.fft_size]
    phase_step = np.angle(body[1:] / body[:-1])
    np.testing.assert_allclose(phase_step, 2 * np.pi * 10 / c.fft_size, atol=1e-9)


def test_noise_variance_per_re_equals_per_sample():
    c, rng = Carrier(), np.random.default_rng(3)
    n0 = 0.3
    noise = np.sqrt(n0 / 2) * (rng.standard_normal(c.slot_samples(0) * 20)
                               + 1j * rng.standard_normal(c.slot_samples(0) * 20))
    grids = ofdm.demodulate(noise.reshape(20, -1), c, 0)        # leading axis = 20 slots
    assert np.mean(np.abs(grids) ** 2) == pytest.approx(n0, rel=0.01)


def test_leading_dimensions_are_supported():
    c, rng = Carrier(n_rb=24), np.random.default_rng(4)
    grids = rng.standard_normal((2, 3, c.n_sc, 14)) + 1j * rng.standard_normal((2, 3, c.n_sc, 14))
    x = ofdm.modulate(grids, c, 1)
    assert x.shape == (2, 3, c.slot_samples(1))
    np.testing.assert_allclose(ofdm.demodulate(x, c, 1), grids, atol=1e-12)


def test_evm_metric():
    ref = np.array([1, -1, 1j, -1j])
    assert evm_rms(ref, ref * 1.1) == pytest.approx(0.1)
    assert evm_db(ref, ref * 1.1) == pytest.approx(-20.0)


@pytest.mark.parametrize("name,ebn0", [("QPSK", 6.0), ("16QAM", 10.0), ("64QAM", 14.0), ("256QAM", 18.0)])
def test_ofdm_link_matches_theory_in_awgn(name, ebn0):
    params = {"modulation": name, "mu": 1, "n_rb": 51}
    r = run_point(trial, params, ebn0, StopRule(target_errors=400, max_trials=300, min_trials=10), seed=7)
    gap = snr_gap_db(r.ber, ebn0, name)
    assert r.bit_errors >= 400 and abs(gap) < 0.2, f"{name} @ {ebn0} dB: gap {gap:+.3f} dB"


def test_cli_quick_run(tmp_path):
    cfg = Path(__file__).resolve().parents[1] / "configs" / "ofdm_awgn.yaml"
    assert main(["run", str(cfg), "--quick", "--out", str(tmp_path),
                 "--set", "params.modulations={16QAM: {ebn0_db: [6, 10]}}"]) == 0
    for f in ("results.csv", "ber_ofdm_awgn.png", "resource_grid.png", "summary.json"):
        assert (tmp_path / f).exists(), f
    assert json.loads((tmp_path / "summary.json").read_text())["checked_points"] >= 1


@pytest.mark.slow
def test_full_ofdm_sweep_passes(tmp_path):
    cfg = Path(__file__).resolve().parents[1] / "configs" / "ofdm_awgn.yaml"
    assert main(["run", str(cfg), "--out", str(tmp_path), "-j", "0", "--check"]) == 0
