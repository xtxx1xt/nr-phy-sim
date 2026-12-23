"""LDPC base graphs, encoder and layered decoder (38.212 Section 5.3.2)."""

import itertools

import numpy as np
import pytest

from nrsim.coding import check_node, decode, encode, ldpc_code, parity_check_matrix, syndrome
from nrsim.coding.ldpc import KNOWN_LLR, lifting_sizes, select_kb, set_index
from nrsim.coding.ldpc_tables import BG1, BG2, LIFTING_SETS

ALL_Z = [int(z) for z in lifting_sizes()]
SMALLEST_Z_PER_SET = [s[0] for s in LIFTING_SETS]


# ------------------------------------------------------------------------------------ tables


def test_lifting_sets_are_table_5_3_2_1():
    assert len(ALL_Z) == 51 and len(set(ALL_Z)) == 51
    assert [s[0] for s in LIFTING_SETS] == [2, 3, 5, 7, 9, 11, 13, 15]
    assert max(ALL_Z) == 384
    assert LIFTING_SETS[1] == (3, 6, 12, 24, 48, 96, 192, 384)
    assert set_index(104) == 6 and set_index(384) == 1
    with pytest.raises(ValueError):
        set_index(100)


@pytest.mark.parametrize("table, entries, rows, cols", [(BG1, 316, 46, 68), (BG2, 197, 42, 52)])
def test_table_shape_and_value_range(table, entries, rows, cols):
    assert len(table) == entries
    assert len({(i, j) for i, j, _ in table}) == entries                 # no duplicate entry
    assert {i for i, _, _ in table} == set(range(rows))
    assert {j for _, j, _ in table} == set(range(cols))
    for i_ls, sizes in enumerate(LIFTING_SETS):                          # V_ij < largest Z of the set
        assert all(0 <= v[i_ls] < max(sizes) for _, _, v in table)


def test_bg2_dual_diagonal_core_and_identity_extension():
    entry = {(i, j): v for i, j, v in BG2}
    # columns 11-13 (rows 0-3): the dual diagonal, all shifts 0
    core = {(i, j) for i, j, _ in BG2 if i < 4 and 11 <= j <= 13}
    assert core == {(0, 11), (1, 11), (1, 12), (2, 12), (2, 13), (3, 13)}
    assert all(entry[ij] == (0,) * 8 for ij in core)
    # column 10: rows 0, 2, 3 with rows 0 and 3 equal, so the sum of rows 0-3 leaves row 2's block
    assert sorted(i for i, j, _ in BG2 if j == 10 and i < 4) == [0, 2, 3]
    assert entry[(0, 10)] == entry[(3, 10)]
    # extension: row i >= 4 has exactly column 10 + i among columns >= 14, shift 0
    for i in range(4, 42):
        ext = [j for r, j, _ in BG2 if r == i and j >= 14]
        assert ext == [10 + i] and entry[(i, 10 + i)] == (0,) * 8
    assert not [1 for i, j, _ in BG2 if i < 4 and j >= 14]


def test_bg1_dual_diagonal_core_and_identity_extension():
    entry = {(i, j): v for i, j, v in BG1}
    core = {(i, j) for i, j, _ in BG1 if i < 4 and 23 <= j <= 25}
    assert core == {(0, 23), (1, 23), (1, 24), (2, 24), (2, 25), (3, 25)}
    assert all(entry[ij] == (0,) * 8 for ij in core)
    # column 22: rows 0, 1, 3 with rows 0 and 3 equal, so the sum of rows 0-3 leaves row 1's block
    assert sorted(i for i, j, _ in BG1 if j == 22 and i < 4) == [0, 1, 3]
    assert entry[(0, 22)] == entry[(3, 22)] == (1, 1, 1, 1, 1, 1, 0, 1)
    assert entry[(1, 22)] == (0, 0, 0, 0, 0, 0, 105, 0)
    for i in range(4, 46):
        assert [j for r, j, _ in BG1 if r == i and j >= 26] == [22 + i] and entry[(i, 22 + i)] == (0,) * 8
    assert not [1 for i, j, _ in BG1 if i < 4 and j >= 26]


def test_bg1_parameter_selection():
    for k_info, zc in ((8448, 384), (8216, 384), (7744, 352), (7745, 384), (300, 14), (44, 2)):
        code = ldpc_code(k_info, bg=1)
        assert (code.kb, code.zc) == (22, zc)
        assert (code.k, code.n, code.n_full, code.n_checks) == (22 * zc, 66 * zc, 68 * zc, 46 * zc)


@pytest.mark.parametrize("k_info, kb, zc", [
    (40, 6, 7), (192, 6, 32), (193, 8, 26), (560, 8, 72), (561, 9, 64), (640, 9, 72),
    (641, 10, 72), (1024, 10, 104), (3840, 10, 384),
])
def test_parameter_selection(k_info, kb, zc):
    code = ldpc_code(k_info)
    assert select_kb(k_info) == kb == code.kb
    assert code.zc == zc
    assert code.kb * code.zc >= k_info and not any(code.kb * z >= k_info for z in ALL_Z if z < zc)
    assert code.k == 10 * zc and code.n == 50 * zc and code.n_full == 52 * zc
    assert code.n_filler == 10 * zc - k_info


def test_blocks_above_k_cb_are_refused():
    with pytest.raises(ValueError):
        ldpc_code(3841)
    with pytest.raises(ValueError):
        ldpc_code(8449, bg=1)
    with pytest.raises(ValueError):
        ldpc_code(100, bg=3)
    with pytest.raises(ValueError):
        ldpc_code(100, zc=8)            # 10 Z < K'


def test_parity_check_matrix_follows_the_lifting_definition():
    code = ldpc_code(60, zc=7)
    h = parity_check_matrix(code).toarray()
    assert h.shape == (42 * 7, 52 * 7)
    assert h.sum() == 197 * 7                      # each block is a permutation
    i, j, v = BG2[1]
    p = v[code.i_ls] % 7
    block = h[i * 7:(i + 1) * 7, j * 7:(j + 1) * 7]
    assert np.array_equal(block, np.roll(np.eye(7, dtype=int), p, axis=1))   # identity shifted right


# ----------------------------------------------------------------------------------- encoder


@pytest.mark.parametrize("bg, cols", [(1, 68), (2, 52)])
@pytest.mark.parametrize("zc", ALL_Z)
def test_every_lifting_size_gives_valid_code_words(zc, bg, cols):
    rng = np.random.default_rng(zc)
    k_info = (22 if bg == 1 else 10) * zc - 3      # a few filler bits
    code = ldpc_code(k_info, zc=zc, bg=bg)
    info = rng.integers(0, 2, (3, k_info))
    cw = encode(code, info)
    assert cw.shape == (3, cols * zc)
    assert np.array_equal(cw[:, :k_info], info)                    # systematic
    assert not cw[:, code.filler_slice].any()                      # filler bits are zeros
    assert not (parity_check_matrix(code) @ cw.T.astype(int) % 2).any()
    assert not syndrome(code, cw).any()


def _gf2_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve a x = b over GF(2) by Gaussian elimination (a square and invertible)."""
    a, b = a.copy() % 2, b.copy() % 2
    n = a.shape[0]
    for col in range(n):
        piv = col + np.flatnonzero(a[col:, col])[0]
        a[[col, piv]], b[[col, piv]] = a[[piv, col]], b[[piv, col]]
        rows = np.flatnonzero(a[:, col])
        rows = rows[rows != col]
        a[rows] ^= a[col]
        b[rows] ^= b[col]
    return b


@pytest.mark.parametrize("bg", [1, 2])
@pytest.mark.parametrize("zc", SMALLEST_Z_PER_SET + [16, 24])
def test_encoder_matches_generic_gf2_solution(zc, bg):
    """An independent encoder: solve H_parity p = H_sys s directly from H, no structure used."""
    code = ldpc_code((22 if bg == 1 else 10) * zc - 1, zc=zc, bg=bg)
    h = parity_check_matrix(code).toarray().astype(np.uint8)
    rng = np.random.default_rng(1)
    info = rng.integers(0, 2, code.k_info).astype(np.uint8)
    s = np.concatenate([info, np.zeros(code.n_filler, np.uint8)])
    k = code.k
    p = _gf2_solve(h[:, k:], (h[:, :k].astype(int) @ s % 2).astype(np.uint8))
    assert np.array_equal(encode(code, info)[k:], p)


def test_encoder_is_linear():
    code = ldpc_code(500)
    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 2, (2, 500))
    assert np.array_equal(encode(code, a ^ b), encode(code, a) ^ encode(code, b))
    assert not encode(code, np.zeros(500, int)).any()


# ------------------------------------------------------------------------------- check nodes


def _spc_extrinsic(q: np.ndarray) -> np.ndarray:
    """Exact extrinsic LLR of each bit of a single parity check, by enumerating all words."""
    d = q.size
    out = np.empty(d)
    for v in range(d):
        num = den = 0.0
        for bits in itertools.product((0, 1), repeat=d - 1):
            others = [u for u in range(d) if u != v]
            p = np.prod([1 / (1 + np.exp(q[u])) if b else 1 / (1 + np.exp(-q[u])) for u, b in zip(others, bits)])
            if sum(bits) % 2 == 0:
                num += p            # bit v must be 0
            else:
                den += p
        out[v] = np.log(num / den)
    return out


@pytest.mark.parametrize("d", [2, 3, 4, 6, 10])
def test_bp_check_node_is_the_exact_parity_check_app(d):
    rng = np.random.default_rng(d)
    q = rng.normal(0, 3, (d, 5))
    r = check_node(q, "bp")
    for c in range(5):
        assert np.allclose(r[:, c], _spc_extrinsic(q[:, c]), atol=1e-9)


@pytest.mark.parametrize("d", [2, 3, 5, 10])
def test_min_sum_check_nodes_against_their_definition(d):
    rng = np.random.default_rng(10 + d)
    q = rng.normal(0, 2, (d, 7))
    q[0, 0] = q[1, 0] = 0.4                          # a tie for the minimum
    ms = np.empty_like(q)
    for v in range(d):
        o = np.delete(q, v, axis=0)
        ms[v] = np.prod(np.sign(o), axis=0) * np.min(np.abs(o), axis=0)
    assert np.allclose(check_node(q, "ms"), ms)
    assert np.allclose(check_node(q, "nms", alpha=0.8), 0.8 * ms)
    assert np.allclose(check_node(q, "oms", beta=0.5), np.sign(ms) * np.maximum(np.abs(ms) - 0.5, 0))
    with pytest.raises(ValueError):
        check_node(q, "turbo")


# ----------------------------------------------------------------------------------- decoder


def _llr_from_codeword(code, cw, amplitude=8.0):
    llr = amplitude * (1 - 2.0 * cw)
    llr[:, :2 * code.zc] = 0.0                        # punctured
    llr[:, code.filler_slice] = KNOWN_LLR
    return llr


@pytest.mark.parametrize("algorithm", ["bp", "nms", "oms", "ms"])
@pytest.mark.parametrize("bg", [1, 2])
def test_noiseless_word_decodes_in_one_iteration_despite_puncturing(algorithm, bg):
    code = ldpc_code(300, bg=bg)
    rng = np.random.default_rng(3)
    info = rng.integers(0, 2, (4, 300))
    res = decode(code, _llr_from_codeword(code, encode(code, info)), algorithm=algorithm)
    assert np.array_equal(res.info_bits, info)
    assert res.valid.all() and (res.iterations == 1).all()


@pytest.mark.parametrize("algorithm", ["bp", "nms", "oms"])
def test_decoder_corrects_channel_errors(algorithm):
    code = ldpc_code(400)
    rng = np.random.default_rng(4)
    info = rng.integers(0, 2, (20, 400))
    cw = encode(code, info)
    x = 1 - 2.0 * cw
    sigma = 0.7                                       # BPSK, about 7 % raw bit errors at rate 400/2000
    y = x + sigma * rng.standard_normal(x.shape)
    llr = 2 * y / sigma**2
    llr[:, :2 * code.zc] = 0.0
    llr[:, code.filler_slice] = KNOWN_LLR
    raw = np.mean((llr[:, :400] < 0) != info)
    assert raw > 0.03
    res = decode(code, llr, algorithm=algorithm, max_iter=30)
    assert np.array_equal(res.info_bits, info)
    assert res.valid.all() and res.iterations.max() < 30


def test_decoder_stops_per_code_word_and_reports_failures():
    code = ldpc_code(200)
    rng = np.random.default_rng(5)
    info = rng.integers(0, 2, (3, 200))
    llr = _llr_from_codeword(code, encode(code, info))
    llr[2, 2 * code.zc:] = rng.normal(0, 0.1, code.n)   # third word: no information at all
    llr[2, code.filler_slice] = KNOWN_LLR
    res = decode(code, llr, max_iter=7, algorithm="bp")
    assert res.valid.tolist() == [True, True, False]
    assert res.iterations.tolist() == [1, 1, 7]
    assert np.array_equal(res.info_bits[:2], info[:2])


def test_layered_decoder_reaches_bp_quality():
    """Sum-product beats every min-sum variant on the same noisy words (statistically robust margin)."""
    code = ldpc_code(500)
    rng = np.random.default_rng(6)
    info = rng.integers(0, 2, (100, 500))
    x = 1 - 2.0 * encode(code, info)
    sigma = 1.7                                       # waterfall of this rate-1/6 code (Z_c = 64, all 50 Z_c sent)
    llr = 2 * (x + sigma * rng.standard_normal(x.shape)) / sigma**2
    llr[:, :2 * code.zc] = 0.0
    llr[:, code.filler_slice] = KNOWN_LLR
    bler = {a: np.mean((decode(code, llr, algorithm=a).info_bits != info).any(axis=1)) for a in ("bp", "oms", "ms")}
    assert bler["bp"] < 0.1 < bler["oms"] < bler["ms"]      # measured 0.03, 0.31, 1.0


# ------------------------------------------------------------------------- the experiment


def test_cli_run_of_a_small_code(tmp_path):
    import json
    from pathlib import Path

    from nrsim.cli import main

    cfg = Path(__file__).resolve().parents[1] / "configs" / "ldpc_awgn.yaml"
    codes = ('[{name: "small", k_info: 120, e: 360, ebn0_db: [1.0, 3.0],'
             ' decoders: ["BP (sum-product)", "min-sum"]}]')
    out = tmp_path / "ldpc"
    assert main(["run", str(cfg), "--quick", "--out", str(out), "--set", f"params.codes={codes}",
                 "--set", "params.decoder_figure_code=small", "--set", "params.codewords_per_trial=20",
                 "--set", "stop.max_trials=20"]) == 0
    for f in ("results.csv", "summary.json", "bler_ldpc_awgn.png", "bler_ldpc_decoders.png"):
        assert (out / f).exists(), f
    s = json.loads((out / "summary.json").read_text())
    assert s["codes"]["small"]["zc"] == 20 and s["codes"]["small"]["undetected_errors"] >= 0


@pytest.mark.slow
def test_full_ldpc_sweep_passes(tmp_path):
    from pathlib import Path

    from nrsim.cli import main

    cfg = Path(__file__).resolve().parents[1] / "configs" / "ldpc_awgn.yaml"
    assert main(["run", str(cfg), "--out", str(tmp_path), "-j", "0", "--check"]) == 0
