"""Base graph selection, segmentation, concatenation and the DL-SCH chain (38.212 Sections 5.2.2, 5.5, 7.2)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from nrsim.channel import awgn
from nrsim.coding import (crc_attach, crc_check, crc_parity, desegment, dlsch_coding, dlsch_decode, dlsch_encode,
                          encode, rate_match, rate_matched_sizes, segment, segmentation, select_base_graph)
from nrsim.coding.transport import transport_block_crc
from nrsim.modulation import demodulate, modulate

ROOT = Path(__file__).resolve().parents[1]


def test_base_graph_rule_at_its_boundaries():
    assert select_base_graph(292, 0.95) == 2 and select_base_graph(293, 0.95) == 1
    assert select_base_graph(3824, 0.67) == 2 and select_base_graph(3824, 0.671) == 1
    assert select_base_graph(3825, 0.67) == 1
    assert select_base_graph(100000, 0.25) == 2 and select_base_graph(100000, 0.2501) == 1


def test_transport_block_crc_rule():
    assert transport_block_crc(3824) == "16" and transport_block_crc(3825) == "24A"


@pytest.mark.parametrize("bg, b, c, k_prime, zc", [
    (1, 8448, 1, 8448, 384),              # exactly K_cb: one block, no CRC24B
    (1, 8450, 2, 4249, 208),              # just above: ceil(8450 / 8424) = 2
    (1, 16848, 2, 8448, 384),             # two full blocks
    (1, 42040, 5, 8432, 384),
    (2, 3840, 1, 3840, 384),
    (2, 3842, 2, 1945, 208),              # the smallest K' of a segmented BG2 block: K_b = 10
    (2, 11448, 3, 3840, 384),
])
def test_segmentation_parameters(bg, b, c, k_prime, zc):
    s = segmentation(b, bg)
    assert (s.c, s.k_prime, s.code.zc, s.code.bg) == (c, k_prime, zc, bg)
    assert s.c * s.payload == b
    assert s.cb_crc_len == (24 if c > 1 else 0)


def test_segmentation_refuses_unequal_blocks():
    with pytest.raises(ValueError, match="equal code blocks"):
        segmentation(8449, 1)


def test_segment_follows_the_spec_loop():
    s = segmentation(11448, 2)
    b = np.random.default_rng(0).integers(0, 2, (2, s.b), dtype=np.uint8)
    blocks = segment(s, b)
    assert blocks.shape == (2, 3, 3840)
    for t in range(2):
        pos = 0
        for r in range(s.c):
            part = b[t, pos:pos + s.k_prime - 24]
            pos += s.k_prime - 24
            assert np.array_equal(blocks[t, r], np.concatenate([part, crc_parity(part, "24B")]))
        assert pos == s.b
    assert np.array_equal(desegment(s, blocks), b)
    one = segmentation(500, 2)                             # one block: nothing is added
    assert np.array_equal(segment(one, b[:, :500])[:, 0], b[:, :500])


@pytest.mark.parametrize("g, c, qm, nl", [(84032, 5, 2, 1), (45696, 3, 6, 1), (9600, 4, 4, 2), (1008, 5, 8, 2),
                                          (60, 1, 2, 1)])
def test_rate_matched_sizes_follow_the_spec_loop(g, c, qm, nl):
    expect, j = [], 0
    for _ in range(c):
        unit = nl * qm
        if j <= c - (g // unit) % c - 1:
            expect.append(unit * math.floor(g / (unit * c)))
        else:
            expect.append(unit * math.ceil(g / (unit * c)))
        j += 1
    e = rate_matched_sizes(g, c, qm, nl)
    assert e.tolist() == expect and e.sum() == g and not (e % (nl * qm)).any()


def test_rate_matched_sizes_reject_bad_g():
    with pytest.raises(ValueError):
        rate_matched_sizes(1001, 2, 2)
    with pytest.raises(ValueError):
        rate_matched_sizes(8, 5, 2)


def test_encoder_is_the_chain_of_its_parts():
    a, g, qm = 16392, 32004, 4                             # C = 2 and G / Q_m odd, so E_0 != E_1
    tb = dlsch_coding(a, 0.5)
    assert (tb.bg, tb.crc, tb.seg.c) == (1, "24A", 2)
    bits = np.random.default_rng(1).integers(0, 2, (1, a), dtype=np.uint8)
    blocks = segment(tb.seg, crc_attach(bits, "24A"))[0]
    sizes = rate_matched_sizes(g, 2, qm)
    assert sizes[1] == sizes[0] + qm
    expect = np.concatenate([rate_match(tb.seg.code, encode(tb.seg.code, blocks[r]), int(sizes[r]), 2, qm)
                             for r in range(2)])
    assert np.array_equal(dlsch_encode(tb, bits, g, qm, rv=2)[0], expect)


@pytest.mark.parametrize("a, rate, qm, nl, bg, c", [
    (24, 0.1, 2, 1, 2, 1),                                 # tiny, with repetition
    (3000, 0.8, 8, 1, 1, 1),                               # CRC16 on BG1
    (3824, 0.5, 4, 1, 2, 1),                               # B = 3840 = K_cb of BG2
    (16392, 0.85, 6, 2, 1, 2),
    (11424, 0.25, 2, 1, 2, 3),
])
def test_noiseless_round_trip(a, rate, qm, nl, bg, c):
    tb = dlsch_coding(a, rate)
    assert (tb.bg, tb.seg.c) == (bg, c)
    g = int(np.ceil(a / rate / (qm * nl))) * qm * nl
    bits = np.random.default_rng(a).integers(0, 2, (2, a), dtype=np.uint8)
    coded = dlsch_encode(tb, bits, g, qm, nl)
    assert coded.shape == (2, g)
    res = dlsch_decode(tb, 10.0 * (1 - 2.0 * coded), qm, nl, algorithm="oms")
    assert np.array_equal(res.bits, bits)
    assert res.ok.all() and res.cb_ok.all() and res.cb_valid.all() and res.cb_ok.shape == (2, c)


def test_a_lost_code_block_is_located_and_fails_the_transport_block():
    tb = dlsch_coding(11424, 0.25)
    g = 45696
    bits = np.random.default_rng(3).integers(0, 2, (2, tb.a), dtype=np.uint8)
    llr = 10.0 * (1 - 2.0 * dlsch_encode(tb, bits, g, 2))
    e = rate_matched_sizes(g, 3, 2)
    llr[1, e[0]:e[0] + e[1]] = np.random.default_rng(4).normal(0, 1, e[1])     # block 1 of the second TB
    res = dlsch_decode(tb, llr, 2, algorithm="oms", max_iter=5)
    assert res.cb_ok.tolist() == [[True] * 3, [True, False, True]]
    assert res.ok.tolist() == [True, False]
    assert np.array_equal(res.bits[0], bits[0])


def test_crc_catches_a_valid_but_wrong_code_word():
    """Strong LLRs of another code word: every parity check holds, only the CRC can tell."""
    tb = dlsch_coding(100, 0.3)
    code = tb.seg.code
    word = crc_attach(np.random.default_rng(5).integers(0, 2, 100, dtype=np.uint8), tb.crc)
    word[17] ^= 1                                          # information changed, CRC not
    coded = rate_match(code, encode(code, word), 400, 0, 2)
    res = dlsch_decode(tb, 10.0 * (1 - 2.0 * coded)[None], 2, algorithm="bp")
    assert res.cb_valid.all() and not res.ok.any()
    assert not crc_check(res.cb_bits, tb.crc).any()


def test_limited_buffer_round_trip():
    tb = dlsch_coding(16392, 0.6, tbs_lbrm=16392)          # N_cb = 3 * 16392 / (2 * 2)
    assert tb.n_cb == 12294 < tb.seg.code.n
    bits = np.random.default_rng(6).integers(0, 2, (1, tb.a), dtype=np.uint8)
    full = dlsch_coding(16392, 0.6)
    g = 27320
    assert not np.array_equal(dlsch_encode(tb, bits, g, 2), dlsch_encode(full, bits, g, 2))   # wraps earlier
    res = dlsch_decode(tb, 10.0 * (1 - 2.0 * dlsch_encode(tb, bits, g, 2)), 2, algorithm="oms")
    assert res.ok.all() and np.array_equal(res.bits, bits)


def test_noisy_link_acks_only_correct_blocks():
    tb, g = dlsch_coding(1000, 0.5), 2000
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, (200, 1000), dtype=np.uint8)
    n0 = 10 ** (-1.0 / 10)                                 # in the waterfall
    y = awgn(modulate(dlsch_encode(tb, bits, g, 2).reshape(-1), "QPSK"), n0, rng)
    res = dlsch_decode(tb, demodulate(y, "QPSK", n0, "logmap").reshape(200, g), 2, algorithm="bp")
    right = (res.bits == bits).all(axis=1)
    assert 0.05 < 1 - res.ok.mean() < 0.95
    assert right[res.ok].all()


# ------------------------------------------------------------------------ the experiments


def test_cli_run_of_a_small_transport_block(tmp_path):
    from nrsim.cli import main

    blocks = '[{name: "small", a: 200, rate: 0.5, ebn0_db: [1.0, 3.0]}]'
    detection = "{k_info: 40, e: 60, esn0_db: 3.0, codewords_per_trial: 100, trials: 10}"
    assert main(["run", str(ROOT / "configs" / "tb_awgn.yaml"), "--quick", "--out", str(tmp_path),
                 "--set", f"params.transport_blocks={blocks}", "--set", f"params.detection={detection}",
                 "--set", "stop.max_trials=20"]) == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["transport_blocks"]["small"]["bg"] == 2 and s["transport_blocks"]["small"]["tb_crc"] == "16"
    assert s["detection"]["missed"]["24A"] == 0
    assert (tmp_path / "bler_transport_block.png").exists()


def test_cli_run_of_a_small_base_graph_comparison(tmp_path):
    from nrsim.cli import main

    assert main(["run", str(ROOT / "configs" / "bg_compare.yaml"), "--quick", "--out", str(tmp_path),
                 "--set", "params.k_info=200", "--set", "params.rates=[0.5]",
                 "--set", "params.codewords_per_trial=20", "--set", "params.offsets_db=[0.5, 1.5]"]) == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["rates"]["0.500"]["zc"] == {"bg1": 10, "bg2": 26}


@pytest.mark.slow
@pytest.mark.parametrize("name", ["tb_awgn", "bg_compare"])
def test_full_sweep_passes(name, tmp_path):
    from nrsim.cli import main

    assert main(["run", str(ROOT / "configs" / f"{name}.yaml"), "--out", str(tmp_path), "-j", "0", "--check"]) == 0


@pytest.mark.parametrize("algorithm", ["bp", "nms", "oms", "ms"])
def test_very_reliable_channel_with_a_deep_fade(algorithm):
    """LLRs of up to 3e4 next to a few dozen wrong, weak ones: QPSK at high SNR, part of the band in a fade.

    Far beyond the limit for known bits the posterior clip used to cut off most of a channel LLR, and min-sum lost nearly every such block.
    """
    tb, g, n0 = dlsch_coding(7168, 602 / 1024), 12240, 10**-3.9
    for seed in range(5):
        rng = np.random.default_rng(seed)
        bits = rng.integers(0, 2, (1, tb.a), dtype=np.uint8)
        coded = dlsch_encode(tb, bits, g, 2)[0]
        fade = np.abs(1 + 0.995 * np.exp(1j * (2 * np.pi * (np.arange(g // 2) % 612) / 204 + rng.uniform(0, 6)))) ** 2 / 2
        gain = np.repeat(fade, 2)
        y = (1 - 2.0 * coded) * np.sqrt(gain / 2) + rng.normal(size=g) * np.sqrt(n0 / 2)
        llr = 4 * np.sqrt(gain / 2) * y / n0
        assert np.abs(llr).max() > 2e4 and np.count_nonzero((llr < 0) != (coded == 1)) > 10
        res = dlsch_decode(tb, llr[None], 2, algorithm=algorithm)
        assert res.ok[0] and np.array_equal(res.bits, bits)
