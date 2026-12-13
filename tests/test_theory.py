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
