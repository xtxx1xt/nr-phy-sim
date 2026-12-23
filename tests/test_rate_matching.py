"""LDPC rate matching and rate recovery (38.212 Section 5.4.2), checked against the spec's procedure."""

import numpy as np
import pytest

from nrsim.coding import encode, k0, ldpc_code, limited_buffer_size, rate_match, rate_recover
from nrsim.coding.ldpc import KNOWN_LLR

NULL = -1


def _spec_rate_match(code, cw, e, rv, qm, n_cb=None):
    """38.212 5.4.2.1 and 5.4.2.2 written as the spec's loops (one code block)."""
    z = code.zc
    n_cb = code.n if n_cb is None else n_cb
    num, den = {1: ((0, 17, 33, 56), 66), 2: ((0, 13, 25, 43), 50)}[code.bg]
    d = cw[2 * z:].astype(int)                                     # d_k = c_{k + 2 Z_c}
    d[code.k_info - 2 * z:code.k - 2 * z] = NULL                   # filler bits are <NULL>
    start = (num[rv] * n_cb // (den * z)) * z
    out, k, j = [], 0, 0
    while k < e:
        if d[(start + j) % n_cb] != NULL:
            out.append(d[(start + j) % n_cb])
            k += 1
        j += 1
    f = np.empty(e, dtype=int)
    for jj in range(e // qm):
        for i in range(qm):
            f[i + jj * qm] = out[i * (e // qm) + jj]
    return f


def test_k0_table_5_4_2_1_2():
    code = ldpc_code(1024)                    # Z_c = 104, N_cb = N = 50 Z_c
    assert [k0(code, rv) for rv in range(4)] == [0, 13 * 104, 25 * 104, 43 * 104]
    assert k0(code, 2, n_cb=1000) == (25 * 1000 // (50 * 104)) * 104   # the formula with a limited buffer
    with pytest.raises(ValueError):
        k0(code, 4)


def test_k0_for_bg1_and_limited_buffer_size():
    code = ldpc_code(8448, bg=1)                      # Z_c = 384, N = 66 Z_c = 25344
    assert [k0(code, rv) for rv in range(4)] == [0, 17 * 384, 33 * 384, 56 * 384]
    assert limited_buffer_size(code, 10**6) == code.n                       # large carrier: no limit
    assert limited_buffer_size(code, 42016, n_blocks=5) == 3 * 42016 // 10  # floor(TBS / (C 2/3))
    assert k0(code, 3, n_cb=12604) == (56 * 12604 // (66 * 384)) * 384


@pytest.mark.parametrize("bg, k_info", [(1, 700), (1, 5000), (2, 1000)])
@pytest.mark.parametrize("rv", [0, 1, 2, 3])
def test_bg1_and_limited_buffer_follow_the_spec_procedure(bg, k_info, rv):
    code = ldpc_code(k_info, bg=bg)
    cw = encode(code, np.random.default_rng(rv).integers(0, 2, k_info))
    for n_cb in (None, code.n * 3 // 5 + 1):
        for e in (400, 4 * (code.n // 4), 4 * (code.n // 3)):
            assert np.array_equal(rate_match(code, cw, e, rv, 4, n_cb), _spec_rate_match(code, cw, e, rv, 4, n_cb))
    llr = np.ones((1, 4 * code.n))
    out = rate_recover(code, llr, rv, 4, n_cb=code.n // 2)
    beyond = out[0, 2 * code.zc + code.n // 2:]
    assert not beyond[beyond != KNOWN_LLR].any()          # nothing is received outside the buffer
    with pytest.raises(ValueError):
        rate_match(code, cw, 400, rv, 4, code.n + 1)


@pytest.mark.parametrize("k_info", [100, 1024, 2000])
@pytest.mark.parametrize("rv", [0, 1, 2, 3])
@pytest.mark.parametrize("qm", [1, 2, 4, 6, 8])
def test_rate_matching_follows_the_spec_procedure(k_info, rv, qm):
    code = ldpc_code(k_info)
    rng = np.random.default_rng(k_info + rv)
    cw = encode(code, rng.integers(0, 2, k_info))
    n_avail = code.n - code.n_filler
    for e in (qm * 50, qm * (n_avail // qm), qm * (n_avail // qm + 41)):  # short, full, with repetition
        assert np.array_equal(rate_match(code, cw, e, rv, qm), _spec_rate_match(code, cw, e, rv, qm))


def test_punctured_and_filler_bits_are_never_sent():
    code = ldpc_code(1000)                        # Z_c = 104, 40 filler bits
    tag = np.arange(code.n_full)                  # rate-match the positions themselves
    for rv in range(4):
        sent = rate_match(code, tag, 3 * code.n, rv, 2)
        assert sent.min() >= 2 * code.zc
        assert not np.isin(sent, np.arange(code.k_info, code.k)).any()


def test_rate_recovery_is_the_transpose_of_rate_matching():
    code = ldpc_code(700)
    rng = np.random.default_rng(8)
    e = 4 * 700
    llr = rng.normal(size=(3, e))
    out = rate_recover(code, llr, rv=1, qm=4)
    tag = np.arange(code.n_full)
    idx = rate_match(code, tag, e, rv=1, qm=4)
    expect = np.zeros((3, code.n_full))
    for t in range(e):
        expect[:, idx[t]] += llr[:, t]
    expect[:, code.filler_slice] = KNOWN_LLR
    assert np.allclose(out, expect)
    assert not out[:, :2 * code.zc].any()         # punctured bits: no information


def test_repetition_and_harq_soft_combining_add_llrs():
    code = ldpc_code(300)
    n_avail = code.n - code.n_filler
    once = rate_recover(code, np.ones((1, n_avail)), rv=0, qm=1)
    twice = rate_recover(code, np.ones((1, 2 * n_avail)), rv=0, qm=1)
    mask = np.ones(code.n_full, bool)              # transmittable positions
    mask[:2 * code.zc] = False
    mask[code.filler_slice] = False
    assert np.allclose(twice[0, mask], 2 * once[0, mask])
    rv0 = rate_recover(code, np.ones((1, 600)), rv=0, qm=2)
    rv2 = rate_recover(code, np.ones((1, 600)), rv=2, qm=2)
    both = rate_recover(code, np.ones((1, 600)), rv=2, qm=2, combine_with=rv0)
    assert np.allclose((both - rv0)[0, mask], rv2[0, mask])
    assert np.allclose(both[0, code.filler_slice], KNOWN_LLR)


def test_e_must_be_a_multiple_of_qm():
    code = ldpc_code(300)
    with pytest.raises(ValueError):
        rate_match(code, np.zeros(code.n_full, int), 601, 0, 2)
