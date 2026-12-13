import numpy as np
import pytest

from nrsim.nr import Carrier, DmrsConfig, PdschConfig, data_mask, dmrs_grid, n_data_re
from nrsim.nr import dmrs
from nrsim.nr.sequences import gold_sequence


def _gold_reference(c_init, length):
    """Bit-by-bit transcription of 38.211 5.2.1, independent of the vectorised version."""
    x1 = [1] + [0] * 30
    x2 = [(c_init >> i) & 1 for i in range(31)]
    for n in range(1600 + length):
        x1.append((x1[n + 3] + x1[n]) % 2)
        x2.append((x2[n + 3] + x2[n + 2] + x2[n + 1] + x2[n]) % 2)
    return np.array([(x1[n + 1600] + x2[n + 1600]) % 2 for n in range(length)])


@pytest.mark.parametrize("c_init", [0, 1, 0x5A5A5A5, 2**31 - 1])
@pytest.mark.parametrize("length", [1, 28, 29, 1000])
def test_gold_sequence_matches_reference(c_init, length):
    np.testing.assert_array_equal(gold_sequence(c_init, length), _gold_reference(c_init, length))


def test_c_init_formula():
    # slot 3, symbol 2, N_ID 100, n_SCID 1:  2^17 (14*3 + 2 + 1)(201) + 200 + 1
    assert dmrs.c_init(3, 2, 100, 1) == (2**17 * 45 * 201 + 201) % 2**31


@pytest.mark.parametrize("pos,expected", [(0, (2,)), (1, (2, 11)), (2, (2, 7, 11)), (3, (2, 5, 8, 11))])
def test_type_a_positions_l0_2(pos, expected):
    assert DmrsConfig(type_a_position=2, additional_position=pos).symbols == expected


def test_type_a_position_3_and_pos3_rule():
    assert DmrsConfig(type_a_position=3, additional_position=2).symbols == (3, 7, 11)
    with pytest.raises(ValueError):
        DmrsConfig(type_a_position=3, additional_position=3)


@pytest.mark.parametrize("port,offset", [(1000, 0), (1001, 0), (1002, 1), (1003, 1)])
def test_comb_subcarriers(port, offset):
    k, idx = dmrs.subcarriers(port, prb_start=0, n_prb=2)
    np.testing.assert_array_equal(k, np.arange(offset, 24, 2))     # k = 4n + 2k' + Delta
    np.testing.assert_array_equal(idx, np.arange(12))             # sequence index 2n + k'


def test_sequence_index_is_absolute_from_crb0():
    k0, idx0 = dmrs.subcarriers(1000, prb_start=0, n_prb=5)
    k3, idx3 = dmrs.subcarriers(1000, prb_start=3, n_prb=2)
    np.testing.assert_array_equal(k3, k0[18:])
    np.testing.assert_array_equal(idx3, idx0[18:])


def test_values_are_scaled_qpsk_and_change_per_symbol_and_slot():
    cfg = DmrsConfig(cdm_groups_without_data=1)
    _, a = dmrs.symbol_values(1000, slot=0, symbol=2, cfg=cfg, prb_start=0, n_prb=51)
    np.testing.assert_allclose(np.abs(a), 1.0)
    np.testing.assert_allclose(np.abs(a.real), 1 / np.sqrt(2))
    _, b = dmrs.symbol_values(1000, slot=0, symbol=11, cfg=cfg, prb_start=0, n_prb=51)
    _, c = dmrs.symbol_values(1000, slot=1, symbol=2, cfg=cfg, prb_start=0, n_prb=51)
    assert not np.allclose(a, b) and not np.allclose(a, c)


def test_power_boost_with_two_cdm_groups_without_data():
    _, a = dmrs.symbol_values(1000, 0, 2, DmrsConfig(cdm_groups_without_data=2), 0, 4)
    np.testing.assert_allclose(np.abs(a) ** 2, 2.0)      # +3 dB, 38.214 Table 4.1-1


def test_occ_separates_ports_in_same_cdm_group():
    cfg = DmrsConfig()
    k0, a0 = dmrs.symbol_values(1000, 0, 2, cfg, 0, 51)
    k1, a1 = dmrs.symbol_values(1001, 0, 2, cfg, 0, 51)
    np.testing.assert_array_equal(k0, k1)
    pairs = (np.conj(a0) * a1).reshape(-1, 2).sum(axis=1)  # correlate over each k' pair
    np.testing.assert_allclose(pairs, 0, atol=1e-12)


def test_port_in_cdm_group_1_needs_two_groups_without_data():
    with pytest.raises(ValueError):
        PdschConfig(port=1002, dmrs=DmrsConfig(cdm_groups_without_data=1))
    PdschConfig(port=1002, dmrs=DmrsConfig(cdm_groups_without_data=2))


def test_data_re_counts():
    c = Carrier(mu=1, n_rb=51)
    # symbols 2..13 = 12, minus 2 DM-RS symbols that carry no data
    assert n_data_re(c, PdschConfig()) == 612 * 10
    # with one CDM group without data, the odd subcarriers of DM-RS symbols carry data
    assert n_data_re(c, PdschConfig(dmrs=DmrsConfig(cdm_groups_without_data=1))) == 612 * 10 + 2 * 306
    assert n_data_re(c, PdschConfig(dmrs=DmrsConfig(additional_position=3))) == 612 * 8


def test_data_and_dmrs_never_overlap_and_partial_allocation():
    c = Carrier(mu=1, n_rb=51)
    for groups in (1, 2):
        cfg = PdschConfig(prb_start=10, n_prb=5, dmrs=DmrsConfig(cdm_groups_without_data=groups))
        d, r = data_mask(c, cfg), np.abs(dmrs_grid(c, cfg, 0)) > 0
        assert not np.any(d & r)
        rows = np.where(d.any(axis=1) | r.any(axis=1))[0]
        assert rows.min() == 120 and rows.max() == 179
