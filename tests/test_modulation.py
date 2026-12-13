import numpy as np
import pytest
from scipy.special import logsumexp

from nrsim.modulation import (
    BITS_PER_SYMBOL,
    bits_per_symbol,
    constellation,
    demodulate,
    hard_decision,
    modulate,
)

MODS = list(BITS_PER_SYMBOL)


def _ref_38211(bits, name):
    """Direct transcription of the TS 38.211 Section 5.1 formulas, symbol by symbol."""
    b = 1 - 2 * np.asarray(bits)  # (1 - 2 b_i)
    if name == "QPSK":
        return (b[0] + 1j * b[1]) / np.sqrt(2)
    if name == "16QAM":
        return (b[0] * (2 - b[2]) + 1j * b[1] * (2 - b[3])) / np.sqrt(10)
    if name == "64QAM":
        return (b[0] * (4 - b[2] * (2 - b[4])) + 1j * b[1] * (4 - b[3] * (2 - b[5]))) / np.sqrt(42)
    if name == "256QAM":
        re = b[0] * (8 - b[2] * (4 - b[4] * (2 - b[6])))
        im = b[1] * (8 - b[3] * (4 - b[5] * (2 - b[7])))
        return (re + 1j * im) / np.sqrt(170)
    raise ValueError(name)


@pytest.mark.parametrize("name", MODS)
def test_matches_38211_formula_for_every_label(name):
    points, labels = constellation(name)
    ref = np.array([_ref_38211(lab, name) for lab in labels])
    np.testing.assert_allclose(points, ref, atol=1e-12)


@pytest.mark.parametrize("name", MODS)
def test_unit_average_energy_and_distinct_points(name):
    points, _ = constellation(name)
    assert np.mean(np.abs(points) ** 2) == pytest.approx(1.0, abs=1e-12)
    assert len(np.unique(np.round(points, 12))) == len(points)


@pytest.mark.parametrize("name", MODS)
def test_gray_nearest_neighbours_differ_in_one_bit(name):
    points, labels = constellation(name)
    d = np.abs(points[:, None] - points[None, :])
    dmin = np.min(d[d > 1e-12])
    for i, j in zip(*np.where(np.isclose(d, dmin))):
        assert np.sum(labels[i] != labels[j]) == 1


@pytest.mark.parametrize("name", MODS)
def test_noiseless_roundtrip(name):
    rng = np.random.default_rng(0)
    m = bits_per_symbol(name)
    bits = rng.integers(0, 2, 600 * m, dtype=np.int8)
    llr = demodulate(modulate(bits, name), name, n0=1e-2)
    np.testing.assert_array_equal(hard_decision(llr), bits)
    assert np.all(np.abs(llr) > 0)


def _bruteforce_llr(y, name, n0, method):
    """Reference demapper over the full 2-D constellation (no separability assumption)."""
    points, labels = constellation(name)
    metric = -np.abs(y[:, None] - points[None, :]) ** 2 / n0
    out = []
    for k in range(labels.shape[1]):
        z = labels[:, k] == 0
        if method == "maxlog":
            out.append(metric[:, z].max(1) - metric[:, ~z].max(1))
        else:
            out.append(logsumexp(metric[:, z], 1) - logsumexp(metric[:, ~z], 1))
    return np.stack(out, axis=1).reshape(-1)


@pytest.mark.parametrize("name", MODS)
@pytest.mark.parametrize("method", ["maxlog", "logmap"])
def test_separable_demapper_equals_full_2d_demapper(name, method):
    rng = np.random.default_rng(1)
    y = (rng.standard_normal(400) + 1j * rng.standard_normal(400)) * 0.8
    n0 = 0.3
    np.testing.assert_allclose(
        demodulate(y, name, n0, method), _bruteforce_llr(y, name, n0, method), rtol=1e-9, atol=1e-9
    )


def test_per_symbol_noise_variance_scales_llr():
    y = np.array([0.3 + 0.2j, -0.5 + 0.9j])
    a = demodulate(y, "QPSK", n0=np.array([0.5, 0.5]))
    b = demodulate(y, "QPSK", n0=np.array([0.5, 1.0]))
    np.testing.assert_allclose(a[:2], b[:2])
    np.testing.assert_allclose(a[2:], 2 * b[2:])


def test_qpsk_llr_closed_form():
    # For QPSK: LLR(b0) = 4 Re(y) / (sqrt(2) N0) exactly (max-log = log-MAP here).
    y = np.array([0.4 - 1.1j])
    n0 = 0.7
    llr = demodulate(y, "QPSK", n0, "logmap")
    np.testing.assert_allclose(llr, [4 * 0.4 / (np.sqrt(2) * n0), 4 * -1.1 / (np.sqrt(2) * n0)])


def test_bad_inputs():
    with pytest.raises(ValueError):
        bits_per_symbol("8PSK")
    with pytest.raises(ValueError):
        modulate(np.zeros(5, dtype=np.int8), "16QAM")
    with pytest.raises(ValueError):
        demodulate(np.zeros(2), "QPSK", 1.0, method="exact")
