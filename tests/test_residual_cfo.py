"""Residual CFO: ICI theory, common phase, CFO from the DM-RS, and the experiment built on them."""

import copy
from pathlib import Path

import numpy as np
import pytest

from nrsim import ofdm
from nrsim.config import load_config
from nrsim.experiments import residual_cfo as ex
from nrsim.nr import Carrier, DmrsConfig, PdschConfig, data_mask, map_to_grid
from nrsim.receiver import common_phase, dmrs_cfo, dmrs_cfo_range, remove_common_phase, rotate
from nrsim.theory import cfo_coefficient, cfo_pilot_std, ici_gains, ici_power

ROOT = Path(__file__).resolve().parents[1]
C = Carrier(mu=1, n_rb=51)
P = PdschConfig(modulation="QPSK")


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs" / "residual_cfo.yaml")


def _slot(rng, carrier=C, pdsch=P, slot=1):
    n = int(data_mask(carrier, pdsch).sum())
    data = ((1 - 2 * rng.integers(0, 2, n)) + 1j * (1 - 2 * rng.integers(0, 2, n))) / np.sqrt(2)
    X = map_to_grid(data, carrier, pdsch, slot)
    return X, ofdm.modulate(X, carrier, slot)


# --- theory -----------------------------------------------------------------------------------

@pytest.mark.parametrize("cfo", [0.0, 0.01, 0.3, -0.7, 1.0])
def test_coefficients_are_the_dft_of_the_rotation(cfo):
    n = np.arange(64)
    q = np.array([0, 1, -1, 5, 31, 64])
    direct = np.exp(2j * np.pi * np.outer(q + cfo, n) / 64).mean(axis=1)
    np.testing.assert_allclose(cfo_coefficient(q, cfo, 64), direct, atol=1e-12)


def test_ici_power_conserves_energy_and_has_the_textbook_limit():
    for cfo in (0.01, 0.1, 0.5):
        total = (np.abs(cfo_coefficient(np.arange(256), cfo, 256)) ** 2).sum()
        assert total == pytest.approx(1.0, abs=1e-12)                    # Parseval: what the signal loses is the ICI
        assert ici_power(cfo, 256, 256)[128] == pytest.approx(ici_power(cfo), rel=0.01)
    assert ici_power(0.01) == pytest.approx(np.pi**2 * 0.01**2 / 3, rel=1e-3)


def test_edge_subcarriers_see_half_the_ici():
    p = ici_power(0.05, 1024, 612)
    assert 10 * np.log10(p[306] / p[0]) == pytest.approx(3.3, abs=0.2)
    assert ici_gains(0.0, 1024, 612).max() < 1e-25


# --- a CFO in the received grid ---------------------------------------------------------------

@pytest.mark.parametrize("carrier, slot", [(C, 1), (Carrier(mu=0, n_rb=25), 3), (Carrier(mu=2, n_rb=24), 1)])
def test_grid_is_phase_attenuation_and_ici(carrier, slot):
    """Y = S(0) exp(j phase_l) X + ICI exactly, with the ICI written out as a sum over the other subcarriers."""
    X, x = _slot(np.random.default_rng(1), carrier, slot=slot)
    cfo, N = 0.13, carrier.fft_size
    Y = ofdm.demodulate(rotate(x, cfo, N), carrier, slot)
    k = np.arange(carrier.n_sc)
    S = cfo_coefficient(k[None, :] - k[:, None], cfo, N)                 # from column to row
    first = carrier.symbol_starts(slot) + carrier.cp_lengths(slot)
    np.testing.assert_allclose(Y, (S @ X) * np.exp(2j * np.pi * cfo * first / N), atol=1e-10)
    back = remove_common_phase(Y, cfo, carrier, slot)
    ici = back - abs(cfo_coefficient(0, cfo, N)) * X
    full = data_mask(carrier, P).all(axis=0)
    assert np.mean(np.abs(ici[:, full]) ** 2) == pytest.approx(ici_power(cfo, N, carrier.n_sc).mean(), rel=0.1)


def test_common_phase_grows_by_the_symbol_length():
    step = np.diff(common_phase(0.01, C, 1))
    np.testing.assert_allclose(step[1:], 2 * np.pi * 0.01 * (1024 + 72) / 1024)


@pytest.mark.parametrize("additional, limit", [(1, 0.0519), (2, 0.1168), (3, 0.1557)])
def test_dmrs_measure_any_cfo_in_their_range(additional, limit):
    pdsch = PdschConfig(modulation="QPSK", dmrs=DmrsConfig(additional_position=additional))
    assert dmrs_cfo_range(C, pdsch, 1) == pytest.approx(limit, abs=1e-4)
    _, x = _slot(np.random.default_rng(2), pdsch=pdsch)
    for cfo in (-0.95 * limit, -0.01, 0.0, 0.004, 0.95 * limit):
        Y = ofdm.demodulate(rotate(x, cfo, C.fft_size), C, 1)
        assert dmrs_cfo(Y, C, pdsch, 1) == pytest.approx(cfo, abs=2e-3)   # the ICI on the pilots is the only error
        again = ofdm.demodulate(rotate(rotate(x, cfo, C.fft_size), -cfo, C.fft_size), C, 1)
        assert dmrs_cfo(again, C, pdsch, 1) == pytest.approx(0.0, abs=1e-12)
    wrapped = dmrs_cfo(ofdm.demodulate(rotate(x, 1.2 * limit, C.fft_size), C, 1), C, pdsch, 1)
    assert abs(wrapped - 1.2 * limit) > limit


def test_one_dmrs_symbol_cannot_measure_a_cfo():
    pdsch = PdschConfig(modulation="QPSK", dmrs=DmrsConfig(additional_position=0))
    with pytest.raises(ValueError):
        dmrs_cfo(np.zeros((C.n_sc, 14), dtype=complex), C, pdsch, 0)


def test_dmrs_cfo_error_follows_theory():
    rng = np.random.default_rng(3)
    X, _ = _slot(rng)
    snr, distance = 10 ** (5 / 10), 9 * 1096 / 1024
    noise = lambda: (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)) * np.sqrt(0.5 / snr)  # noqa: E731
    est = [dmrs_cfo(X + noise(), C, P, 1) for _ in range(600)]
    assert np.std(est) == pytest.approx(cfo_pilot_std(306, 2 * snr, distance), rel=0.1)      # DM-RS are 3 dB stronger


# --- the experiment ---------------------------------------------------------------------------

def _sweep_params(cfg, cfo):
    s = cfg["params"]["sweep"][0]
    return {**cfg["params"], "kind": "sweep", "modulation": s["modulation"], "tb": s["tb"], "cfo": cfo,
            "reference_loss_db": s["reference_loss_db"]}


def test_measured_ici_follows_theory(cfg):
    p = copy.deepcopy(cfg["params"])
    p["ici"].update(cfo=[0.01, 0.1], profile_cfo=0.1)
    rows, profile = ex.ici_study(p, 6, 0)
    assert len(rows) == 4 and len(profile) == C.n_sc
    for r in rows:
        assert r["ici_db"] == pytest.approx(r["theory_db"], abs=0.15)


def test_tracking_undoes_what_breaks_the_plain_receiver(cfg):
    p = _sweep_params(cfg, {"uncorrected": [0, 0.02], "ici_only": [0, 0.02], "tracked": [0, 0.02, 0.05]})
    rng = np.random.default_rng(4)
    out = [ex.sweep_trial(p, 20.0, rng) for _ in range(4)]
    total = lambda name, c: sum(o[f"errors|{name}|{c:g}"] for o in out)  # noqa: E731
    assert total(ex.NONE, 0.02) == 4                                     # the ICI is only -29 dB: the phase does this
    assert total(ex.PHASE, 0.02) == total(ex.TRACK, 0.02) == total(ex.TRACK, 0.05) == total(ex.NONE, 0) == 0
    assert np.sqrt(np.mean([o["cfo_sq|0.05"] for o in out])) < 1e-3


def test_link_from_unknown_time_and_cfo(cfg):
    par = cfg["params"]
    s, l = par["sweep"][0], par["link"]
    for ch in l["channels"]:
        p = {**par, **l, "kind": "link", "modulation": s["modulation"], "tb": s["tb"], "channel": ch}
        rng = np.random.default_rng(5)
        out = [ex.link_trial(p, 30.0, rng) for _ in range(4)]
        assert all(o["found"] for o in out)
        for name, errors in ((ex.KNOWN, 0), (ex.SSB_TRACK, 0), (ex.LEFT, 4)):
            assert sum(o[f"errors|{name}"] for o in out) == errors, name
        assert max(o["dmrs_sq"] for o in out) < (30 / 30e3) ** 2         # below 30 Hz


def _fake_rows(loss, loss_reference=lambda c: 1.0 if c else 0.0):
    """Sweep rows with BLER curves of one decade per 2 dB, moved by loss(receiver, cfo)."""
    rows = []
    for name, cfos in ((ex.NONE, (0, 0.01167)), (ex.INTERP, (0, 0.01167)), (ex.PHASE, (0, 0.05)), (ex.TRACK, (0, 0.01167))):
        for c in cfos:
            for x in range(8, 24, 2):
                y = min(1.0, 10 ** (-(x - 10 - loss(name, c)) / 2))
                rows.append({"modulation": "16QAM", "snr_db": float(x), "receiver": name, "cfo": float(c), "bler": y,
                             "block_errors": 1000, "bler_reference": min(1.0, 10 ** (-(x - 10 - loss_reference(c)) / 2))})
    return rows


def test_acceptance_logic(cfg):
    params = cfg["params"]
    ici = [{"ici_db": -20.0, "theory_db": -20.05}]

    def loss(name, c):
        return 0.0 if c == 0 or name == ex.TRACK else {ex.NONE: 4.0, ex.INTERP: 0.5, ex.PHASE: 1.0}[name]

    shift = {ex.KNOWN: 0.0, ex.LEFT: 99.0, ex.SSB: 2.0, ex.SSB_INTERP: 0.3, ex.SSB_TRACK: 0.1}
    link = [{"channel": "c", "snr_db": float(x), "receiver": n, "bler": min(1.0, 10 ** (-(x - 10 - d) / 2)), "block_errors": 1000,
             "found": 1.0, "cfo_rmse_after_ssb": 0.01, "cfo_rmse_after_dmrs": 0.0002, "beyond_dmrs_range": 0.0}
            for n, d in shift.items() for x in range(8, 20, 2)]
    good = ex.summarize(ici, _fake_rows(loss), link, 0, params)
    assert good["passed"]
    assert good["sweep"]["16QAM"]["at_headline_cfo"]["recovered_db"] == pytest.approx(4.0)
    assert good["link"]["c"]["loss_vs_known_db"][ex.SSB] == pytest.approx(2.0)
    never = ex.summarize(ici, _fake_rows(lambda n, c: 99.0 if n == ex.NONE and c else loss(n, c)), link, 0, params)
    assert never["passed"] and never["sweep"]["16QAM"]["at_headline_cfo"]["recovered_db"] is None
    assert not ex.summarize([{"ici_db": -20.0, "theory_db": -20.5}], _fake_rows(loss), link, 0, params)["passed"]
    assert not ex.summarize(ici, _fake_rows(loss), link, 1, params)["passed"]
    assert not ex.summarize(ici, _fake_rows(lambda n, c: 1.0 if n == ex.TRACK and c else loss(n, c)), link, 0, params)["passed"]
    assert not ex.summarize(ici, _fake_rows(lambda n, c: 0.0 if n == ex.NONE else loss(n, c)), link, 0, params)["passed"]
    for wrong in (lambda c: 2.0 if c else 0.0, lambda c: 1.0 if c else -1.0):     # the loss, or the start without CFO
        assert not ex.summarize(ici, _fake_rows(loss, wrong), link, 0, params)["passed"]
    worse = [{**r, "bler": min(1.0, 2 * r["bler"])} if r["receiver"] == ex.SSB_TRACK else r for r in link]
    assert not ex.summarize(ici, _fake_rows(loss), worse, 0, params)["passed"]


@pytest.mark.slow
def test_full_experiment_passes(cfg, tmp_path):
    assert ex.run(cfg, tmp_path, workers=0, log=lambda *a: None)["passed"]
