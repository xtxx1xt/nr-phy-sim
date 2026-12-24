import numpy as np
import pytest
from scipy.special import erfc

from nrsim.theory import ber_qam_awgn, ebn0_for_ber, snr_gap_db
from nrsim.utils import db2lin


def test_qpsk_matches_textbook():
    x = np.arange(0, 12)
    np.testing.assert_allclose(ber_qam_awgn(x, "QPSK"), 0.5 * erfc(np.sqrt(db2lin(x))), rtol=1e-12)


def test_16qam_matches_closed_form():
    # Gray 16QAM: Pb = 3/8 erfc(sqrt(2g/5)) + 1/4 erfc(3 sqrt(2g/5)) - 1/8 erfc(5 sqrt(2g/5))
    g = db2lin(np.arange(0, 15))
    a = np.sqrt(2 * g / 5)
    ref = 3 / 8 * erfc(a) + 1 / 4 * erfc(3 * a) - 1 / 8 * erfc(5 * a)
    np.testing.assert_allclose(ber_qam_awgn(np.arange(0, 15), "16QAM"), ref, rtol=1e-12)


@pytest.mark.parametrize("name", ["QPSK", "16QAM", "64QAM", "256QAM"])
def test_monotone_and_inverse(name):
    x = np.linspace(0, 25, 60)
    ber = ber_qam_awgn(x, name)
    assert np.all(np.diff(ber) < 0)
    assert ebn0_for_ber(float(ber_qam_awgn(10.0, name)), name) == pytest.approx(10.0, abs=1e-5)


def test_higher_order_needs_more_snr():
    at = [ebn0_for_ber(1e-4, n) for n in ["QPSK", "16QAM", "64QAM", "256QAM"]]
    assert at == sorted(at)
    assert at[0] == pytest.approx(8.4, abs=0.1)  # well-known QPSK figure


def test_gap_sign():
    ber = float(ber_qam_awgn(8.0, "16QAM"))
    assert snr_gap_db(ber, 8.5, "16QAM") == pytest.approx(0.5, abs=1e-5)  # sim worse -> positive
    assert np.isnan(snr_gap_db(0.0, 8.0, "16QAM"))


# ------------------------------------------------------------- finite-blocklength reference


def test_biawgn_capacity_at_the_rate_half_shannon_limit():
    """Binary-input AWGN: rate 1/2 needs Eb/N0 = 0.187 dB, i.e. per-bit SNR 1/sigma^2 = 0.187 dB."""
    from nrsim.theory import biawgn_capacity_dispersion

    c, v = biawgn_capacity_dispersion(0.187)
    assert abs(c - 0.5) < 1e-4 and v > 0
    c, v = biawgn_capacity_dispersion(np.array([-30.0, 30.0]))
    assert c[0] < 0.01 and abs(c[1] - 1) < 1e-12 and v[1] < 1e-9


def test_biawgn_dispersion_against_direct_integration():
    from scipy.integrate import quad

    from nrsim.theory import biawgn_capacity_dispersion

    snr_db = 1.5
    sigma = 10 ** (-snr_db / 20)
    dens = lambda z: 1 - np.logaddexp(0, -2 * (1 + sigma * z) / sigma**2) / np.log(2)  # noqa: E731
    pdf = lambda z: np.exp(-z * z / 2) / np.sqrt(2 * np.pi)                          # noqa: E731
    c_ref = quad(lambda z: dens(z) * pdf(z), -np.inf, np.inf)[0]
    v_ref = quad(lambda z: (dens(z) - c_ref) ** 2 * pdf(z), -np.inf, np.inf)[0]
    c, v = biawgn_capacity_dispersion(snr_db)
    assert abs(c - c_ref) < 1e-10 and abs(v - v_ref) < 1e-9


def test_normal_approximation_behaves():
    from nrsim.theory import bler_normal_approx, esn0_for_bler_normal_approx

    x = np.linspace(-3, 3, 13)
    p = bler_normal_approx(x, 2048, 1024)
    assert np.all(np.diff(p) <= 0) and np.all(np.diff(p[5:]) < 0) and p[0] > 0.99
    es = esn0_for_bler_normal_approx(1e-2, 2048, 1024)
    assert abs(bler_normal_approx(es, 2048, 1024) - 1e-2) < 1e-8
    # QPSK at rate 1/2: Eb/N0 = Es/N0. Longer codes approach the 0.187 dB limit from above.
    gaps = [esn0_for_bler_normal_approx(1e-2, 2 * k, k) - 0.187 for k in (256, 1024, 8192, 10**6)]
    assert all(g > 0 for g in gaps) and np.all(np.diff(gaps) < 0) and gaps[-1] < 0.02
    with pytest.raises(ValueError):
        bler_normal_approx(0.0, 100, 50, "16QAM")


def test_bicm_values_for_qpsk_are_two_binary_channels():
    from nrsim.theory import biawgn_capacity_dispersion, bicm_capacity_dispersion

    x = np.array([-5.0, 0.0, 5.0])
    for got, ref in zip(bicm_capacity_dispersion(x, "QPSK"), biawgn_capacity_dispersion(x)):
        np.testing.assert_allclose(got, 2 * np.asarray(ref), atol=1e-9)


@pytest.mark.parametrize("name,snr_db", [("16QAM", 6.0), ("64QAM", 12.0)])
def test_bicm_capacity_and_dispersion_against_the_demapper(name, snr_db):
    """Mean and variance of sum_k 1 - log2(1 + exp(-+LLR_k)) over simulated symbols."""
    from nrsim.modulation import bits_per_symbol, demodulate, modulate
    from nrsim.theory import bicm_capacity_dispersion

    rng, m, n = np.random.default_rng(3), bits_per_symbol(name), 200_000
    bits, n0 = rng.integers(0, 2, n * m, dtype=np.int8), 10 ** (-snr_db / 10)
    y = modulate(bits, name) + np.sqrt(n0 / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
    llr = demodulate(y, name, n0, "logmap")
    dens = (1 - np.logaddexp(0, -(1 - 2.0 * bits) * llr) / np.log(2)).reshape(n, m).sum(axis=1)
    c, v = bicm_capacity_dispersion(snr_db, name)
    assert abs(c - dens.mean()) < 5 * dens.std() / np.sqrt(n)
    assert abs(v / dens.var() - 1) < 0.03


def test_parallel_channels_reduce_to_the_awgn_formula():
    from nrsim.theory import bler_normal_approx, bler_parallel_channels

    snr_db, k = -0.3, 1000
    snr = np.full(1000, 10 ** (snr_db / 10))
    one = bler_parallel_channels(snr, [2000], k, "QPSK")
    assert 0.01 < one < 0.99
    np.testing.assert_allclose(one, bler_normal_approx(snr_db, 2000, k), rtol=2e-3)     # table interpolation
    two = bler_parallel_channels(np.tile(snr, 2), [2000, 2000], k, "QPSK")
    np.testing.assert_allclose(two, 1 - (1 - one) ** 2, rtol=1e-9)
    faded = snr.copy()
    faded[:300] = 1e-6                                                                  # 30 % of the symbols lost
    assert bler_parallel_channels(faded, [2000], k, "QPSK") > 0.999
    with pytest.raises(ValueError):
        bler_parallel_channels(snr, [1000], k, "QPSK")
