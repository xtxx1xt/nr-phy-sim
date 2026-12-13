import numpy as np
import pytest

from nrsim.nr import Carrier


@pytest.mark.parametrize("mu,n_rb,fft", [(0, 52, 1024), (0, 106, 2048), (1, 51, 1024), (1, 106, 2048),
                                         (2, 66, 1024), (3, 66, 1024), (4, 33, 512)])
def test_subframe_is_exactly_1ms(mu, n_rb, fft):
    c = Carrier(mu=mu, n_rb=n_rb, n_fft=fft)
    total = sum(c.slot_samples(s) for s in range(c.slots_per_subframe))
    assert total == pytest.approx(1e-3 * c.sample_rate)


def test_30khz_1024_cp_lengths():
    c = Carrier(mu=1, n_rb=51)
    assert c.fft_size == 1024 and c.sample_rate == 30.72e6
    # 38.211 5.3.1: every 0.5 ms the first symbol gets 16*kappa Tc more = 16 samples here
    for slot in (0, 1, 7):
        np.testing.assert_array_equal(c.cp_lengths(slot), [88] + [72] * 13)
    assert c.slot_samples(0) == 15360          # 0.5 ms at 30.72 MHz


def test_15khz_long_cp_on_symbols_0_and_7():
    c = Carrier(mu=0, n_rb=106, n_fft=2048)
    cp = c.cp_lengths(0)
    assert cp[0] == cp[7] == 160 and set(cp[[1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]]) == {144}


def test_60khz_only_every_other_slot_has_long_cp():
    c = Carrier(mu=2, n_rb=66, n_fft=1024)
    firsts = [c.cp_lengths(s)[0] for s in range(4)]
    assert firsts == [72 + 32, 72, 72 + 32, 72]


@pytest.mark.parametrize("n_rb,fft", [(51, 1024), (106, 2048), (273, 4096), (24, 512)])
def test_default_fft_size(n_rb, fft):
    assert Carrier(mu=1, n_rb=n_rb).fft_size == fft


def test_dc_is_middle_subcarrier_and_bins_unique():
    c = Carrier(mu=1, n_rb=51)
    assert c.fft_bins[c.n_sc // 2] == 0
    assert len(np.unique(c.fft_bins)) == c.n_sc


def test_invalid():
    with pytest.raises(ValueError):
        Carrier(mu=5)
    with pytest.raises(ValueError):
        Carrier(n_rb=300)
    with pytest.raises(ValueError):
        Carrier(n_rb=51, n_fft=512)       # fewer bins than subcarriers
