"""MCS tables and transport block size (38.214 Section 5.1.3): against py3gpp, by hand, and as inputs of the coding chain."""

from pathlib import Path

import numpy as np
import pytest

from nrsim.coding import dlsch_coding
from nrsim.coding.segmentation import CB_CRC
from nrsim.coding.crc import crc_length
from nrsim.nr import MCS_TABLES, Carrier, DmrsConfig, PdschConfig, mcs, n_data_re, pdsch_tbs, tbs_lbrm, transport_block_size
from nrsim.nr.tbs import SMALL_TBS, tbs_re_per_prb

VECTORS = Path(__file__).parent / "data" / "py3gpp_tbs_vectors.npz"


@pytest.fixture(scope="module")
def vectors():
    with np.load(VECTORS) as f:
        return dict(f)


def test_mcs_table_1_equals_py3gpp(vectors):
    assert [q for q, _ in MCS_TABLES[1]] == vectors["qm"].tolist()
    assert [r for _, r in MCS_TABLES[1]] == vectors["rate_x1024"].tolist()


def test_tbs_equals_py3gpp(vectors):
    """Every MCS of table 1 on 18 allocation sizes, 5 numbers of REs per PRB and 1 to 4 layers."""
    checked = 0
    for i, p, r, v in np.argwhere(vectors["tbs"] > 0):
        n_re = min(156, int(vectors["res_per_prb"][r])) * int(vectors["prbs"][p])
        assert transport_block_size(n_re, *MCS_TABLES[1][i], int(vectors["layers"][v])) == vectors["tbs"][i, p, r, v], (i, p, r, v)
        checked += 1
    assert checked > 10000


@pytest.mark.parametrize("table, size, top", [(1, 29, 5.5547), (2, 28, 7.4063), (3, 29, 4.5234)])
def test_table_shape(table, size, top):
    """Numbers of entries and highest spectral efficiency as printed in the specification; efficiency hardly ever falls with the index."""
    entries = [mcs(i, table) for i in range(len(MCS_TABLES[table]))]
    efficiency = np.array([m.qm * m.rate for m in entries])
    assert len(entries) == size and efficiency[-1] == pytest.approx(top, abs=5e-5)
    assert np.all(np.diff(efficiency) > -0.005) and np.all(np.diff([m.qm for m in entries]) >= 0)
    for bad in (-1, size):
        with pytest.raises(ValueError):
            mcs(bad, table)


def test_worked_example():
    """MCS 13 on 51 PRBs, symbols 2 to 13 with two DM-RS symbols, step by step."""
    carrier, pdsch = Carrier(mu=1, n_rb=51), PdschConfig(modulation="16QAM", dmrs=DmrsConfig(additional_position=1, cdm_groups_without_data=2))
    assert tbs_re_per_prb(pdsch) == 12 * 12 - 24 == n_data_re(carrier, pdsch) // 51
    n_info = 6120 * 490 / 1024 * 4                                      # 11713.9 > 3824
    n_info_q = 256 * round((n_info - 24) / 256)                         # n = floor(log2(11689.9)) - 5 = 8
    assert n_info_q == 11776 and -(-(n_info_q + 24) // 8424) == 2       # two code blocks
    assert pdsch_tbs(carrier, pdsch, mcs(13)) == 16 * -(-(n_info_q + 24) // 16) - 24 == 11784
    with pytest.raises(ValueError):
        pdsch_tbs(carrier, pdsch, mcs(4))                               # QPSK entry on a 16QAM PDSCH


def test_edges_of_the_rule():
    assert transport_block_size(1, 2, 120) == 24                        # never below the smallest entry
    assert transport_block_size(956, 4, 1024) == 3824                   # N_info = 3824 still uses the table ...
    assert transport_block_size(957, 4, 1024) == 3840                   # ... and just above it the formula, which starts at 3840
    with pytest.raises(ValueError):
        transport_block_size(0, 2, 120)
    # ties round up: N_info - 24 = 64 x 60.5, step 64
    assert transport_block_size(1, 1, 1024 * (64 * 60.5 + 24)) == transport_block_size(1, 1, 1024 * (64 * 61 + 24))


def test_size_grows_with_the_allocation():
    for qm, rate in MCS_TABLES[1]:
        sizes = [transport_block_size(120 * n, qm, rate) for n in range(1, 274)]
        assert np.all(np.diff(sizes) >= 0)


@pytest.mark.parametrize("n_layers", [1, 4])
def test_segmentation_needs_no_padding(n_layers):
    """Step 4 exists so that the blocks come out equal: with C > 1 the transport block plus CRCs splits without remainder."""
    for qm, rate in MCS_TABLES[1]:
        for n_prb in (20, 51, 106, 273):
            a = transport_block_size(120 * n_prb, qm, rate, n_layers)
            seg = dlsch_coding(a, rate / 1024).seg
            assert a % 8 == 0
            if seg.c > 1:
                assert (a + 24) % seg.c == 0 and seg.k_prime == (a + 24) // seg.c + crc_length(CB_CRC)
            else:
                assert a + 24 <= 8448


def test_small_sizes_are_multiples_of_eight():
    assert len(SMALL_TBS) == 93 and all(t % 8 == 0 for t in SMALL_TBS) and list(SMALL_TBS) == sorted(set(SMALL_TBS))


def test_lbrm_size():
    """The largest block of the carrier: 156 REs per PRB at rate 948/1024, n_PRB rounded up to a value of 38.212 Table 5.4.2.1-1."""
    assert tbs_lbrm(51) == tbs_lbrm(66) == transport_block_size(156 * 66, 6, 948)
    assert tbs_lbrm(273, max_qm=8, max_layers=4) == transport_block_size(156 * 273, 8, 948, 4)
    assert tbs_lbrm(67) == tbs_lbrm(107) > tbs_lbrm(66)
    for bad in ({"n_prb": 0}, {"n_prb": 274}, {"n_prb": 51, "max_qm": 4}, {"n_prb": 51, "max_layers": 5}):
        with pytest.raises(ValueError):
            tbs_lbrm(**bad)
