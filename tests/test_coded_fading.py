"""The coded link through OFDM and fading: scrambling, the chain end to end, and the summary logic."""

import copy
import csv
from pathlib import Path

import numpy as np
import pytest

from nrsim.coding import dlsch_decode, dlsch_encode
from nrsim.config import load_config
from nrsim.experiments import coded_fading as cf
from nrsim.experiments.ofdm_fading import soft_bits, transmit_slot
from nrsim.nr import scrambling_sequence
from nrsim.nr.sequences import gold_sequence

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def params():
    return load_config(ROOT / "configs" / "coded_fading.yaml")["params"]


@pytest.fixture(scope="module")
def small(params):
    """The configured link on 20 PRBs with one code block: fast to decode, and the CP still holds the channel."""
    p = copy.deepcopy(params)
    p.update(n_rb=20, tb={"a": 3368, "target_rate": 0.35})
    return p


def test_scrambling_sequence():
    c = scrambling_sequence(100, n_rnti=5, n_id=7, codeword=1)
    np.testing.assert_array_equal(c, gold_sequence(5 * 2**15 + 2**14 + 7, 100))      # 38.211 Section 7.3.1.1
    assert set(np.unique(c)) == {0, 1}
    for bad in ({"n_rnti": 65536}, {"n_id": 1024}, {"codeword": 2}):
        with pytest.raises(ValueError):
            scrambling_sequence(10, **bad)


def test_configured_allocation(params):
    tb, g, qm, sizes = cf.link_coding(params)
    assert (g, qm) == (51 * 12 * 10 * 4, 4)             # 12 PDSCH symbols, 2 of them DM-RS without data
    assert (tb.bg, tb.seg.c, tb.seg.k_prime) == (1, 2, 5928)
    assert sizes.sum() == g


def _link(small, snr_db, seed=1):
    tb, g, qm, _ = cf.link_coding(small)
    rng, n0 = np.random.default_rng(seed), 10 ** (-snr_db / 10)
    payload = rng.integers(0, 2, (1, tb.a), dtype=np.uint8)
    coded, scr = dlsch_encode(tb, payload, g, qm)[0], scrambling_sequence(g)
    p = {**small, "channel": small["scenarios"][1]["channel"]}
    return tb, qm, payload, scr, transmit_slot(p, n0, rng, coded ^ scr), n0


def test_payload_survives_the_link_only_with_descrambling(small):
    tb, qm, payload, scr, link, n0 = _link(small, 30.0)
    llr = soft_bits(link, link["H"], n0, "zf", "logmap")
    assert np.mean((llr < 0) == (link["bits"] == 1)) > 0.95                 # sign convention; deep fades still err
    res = dlsch_decode(tb, (llr * (1.0 - 2.0 * scr))[None], qm)
    assert res.ok[0] and np.array_equal(res.bits, payload)
    assert not dlsch_decode(tb, llr[None], qm).ok[0]


def test_trial_at_the_extremes(small):
    p = {**small, "channel": small["scenarios"][1]["channel"]}
    good = cf.trial(p, 35.0, np.random.default_rng(2))
    bad = cf.trial(p, -15.0, np.random.default_rng(2))
    names = list(cf.resolve_receivers(small["receivers"]))
    assert [good[f"errors|{n}"] for n in names] == [0, 0, 0] and good["expected_block_errors"] < 1e-6
    assert [bad[f"errors|{n}"] for n in names] == [1, 1, 1] and bad["expected_block_errors"] > 1 - 1e-6
    assert bad["block_errors"] == 1 and bad["undetected|" + names[0]] == 0


def test_snr_at():
    assert cf.snr_at([(4, 1e-2, 50), (0, 1.0, 50), (2, 1e-1, 50)], 0.1) == pytest.approx(2.0)
    assert cf.snr_at([(0, 1.0, 50), (2, 1e-2, 50)], 0.1) == pytest.approx(1.0)
    assert np.isnan(cf.snr_at([(0, 1.0, 50), (2, 1e-2, 3)], 0.1, min_errors=20))     # too few errors to trust
    assert np.isnan(cf.snr_at([(0, 1.0, 50), (2, 0.0, 0)], 0.1))


def _rows(params, shift=0.0, undetected=0):
    rows = []
    for i, sc in enumerate(params["scenarios"]):
        for j, name in enumerate(cf.resolve_receivers(params["receivers"])):
            for x in sc["snr_db"]:
                bler = min(1.0, 10 ** (-(x - 11 + 2 * i - 0.5 * j - shift) / 4))
                ref = min(1.0, 10 ** (-(x - 10.5 + 2 * i) / 4))
                rows.append({"scenario": sc["name"], "receiver": name, "snr_db": x, "bler": bler, "block_errors": 100,
                             "bler_reference": ref, "cb_bler": bler, "bler_if_independent": bler,
                             "undetected": undetected})
    return rows


def test_summary_accepts_and_rejects(params):
    good = cf.summarize(_rows(params), params)
    assert good["passed"] and good["scenarios"]["100 ns"]["gap_db"] == pytest.approx(0.5, abs=0.01)
    assert good["scenarios"]["100 ns"]["penalty_vs_first_db"]["LS, average in time"] == pytest.approx(1.0, abs=0.01)
    assert not cf.summarize(_rows(params, shift=-1.0), params)["passed"]              # better than the reference
    assert not cf.summarize(_rows(params, shift=1.0), params)["passed"]               # gap above the limit
    assert not cf.summarize(_rows(params, undetected=1), params)["passed"]


def test_run_writes_rows_and_figure(small, tmp_path):
    p = copy.deepcopy(small)
    for sc in p["scenarios"]:
        sc["snr_db"] = [2, 30]
    s = cf.run({"params": p, "stop": {"target_errors": 4, "max_trials": 4}, "seed": 1}, tmp_path, log=lambda *a: None)
    rows = list(csv.DictReader((tmp_path / "results.csv").open()))
    assert len(rows) == 3 * 2 * 3 and (tmp_path / "bler_coded_fading.png").exists()
    # receivers share the slots, so they share the reference
    assert all(len({r["bler_reference"] for r in rows if (r["scenario"], r["snr_db"]) == key}) == 1
               for key in {(r["scenario"], r["snr_db"]) for r in rows})
    assert s["undetected"] == 0 and set(s["scenarios"]) == {"10 ns", "100 ns", "300 ns"}


@pytest.mark.slow
def test_full_sweep_passes(tmp_path):
    from nrsim.cli import main

    assert main(["run", str(ROOT / "configs" / "coded_fading.yaml"), "-j", "0", "--check", "--out", str(tmp_path)]) == 0
