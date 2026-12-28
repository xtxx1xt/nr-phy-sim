"""Soft-output K-best detection: search, preprocessing, LLRs, complexity counts, the coded link and its study."""

import copy
import csv
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from nrsim.config import load_config
from nrsim.experiments import kbest_detection as kd
from nrsim.modulation import _axis_table, constellation, demodulate
from nrsim.receiver import KBest, linear_multiplications, mimo_zf, real_multiplications, visited_nodes
from nrsim.receiver import kbest as kb

ROOT = Path(__file__).resolve().parents[1]
VECTORS = np.load(Path(__file__).parent / "data" / "sionna_kbest_vectors.npz")
NO_CLIP = 1e9


def _cn(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def _received(name, nt, nr, s, n0, seed=0):
    rng, (points, _) = np.random.default_rng(seed), constellation(name)
    H, tx = _cn(rng, s, nr, nt) / np.sqrt(nt), rng.integers(0, len(points), (s, nt))
    return np.einsum("srt,st->sr", H, points[tx]) + np.sqrt(n0) * _cn(rng, s, nr), H, tx


@pytest.fixture(scope="module")
def params():
    return load_config(ROOT / "configs" / "kbest_detection.yaml")["params"]


# --- preprocessing ---------------------------------------------------------------------------

@pytest.mark.parametrize("n0, sort", list(product((0.0, 0.3), (False, True))))
def test_qr_factors_the_extended_channel(n0, sort):
    _, H, _ = _received("QPSK", 3, 4, 50, 0.1)
    Q, R, perm = kb.qr_decompose(H, n0, sort)
    Hp = np.take_along_axis(H, perm[:, None, :], axis=2)
    np.testing.assert_allclose(Q @ R, Hp, atol=1e-12)
    np.testing.assert_allclose(np.conj(np.swapaxes(R, 1, 2)) @ R,
                               np.conj(np.swapaxes(Hp, 1, 2)) @ Hp + n0 * np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.tril(R, -1), 0, atol=1e-15)
    d = np.diagonal(R, axis1=1, axis2=2)
    assert np.all(d.imag == 0) and np.all(d.real > 0)
    np.testing.assert_array_equal(np.sort(perm, axis=1), np.tile(np.arange(3), (50, 1)))
    if not sort:
        np.testing.assert_array_equal(perm, np.tile(np.arange(3), (50, 1)))


def test_sorting_starts_with_the_weakest_column_and_leaves_a_strong_one_for_the_top():
    _, H, _ = _received("QPSK", 4, 4, 4000, 0.1)
    _, R, perm = kb.qr_decompose(H, 0.0, True)
    np.testing.assert_array_equal(perm[:, 0], np.argmin(np.sum(np.abs(H) ** 2, axis=1), axis=1))
    plain = kb.qr_decompose(H, 0.0, False)[1]
    assert np.median(R[:, 3, 3].real) > 1.1 * np.median(plain[:, 3, 3].real)


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        kb.qr_decompose(np.ones((1, 2, 3)))
    for bad in ({"k": 0}, {"k": 4, "llr_clip": 0}):
        with pytest.raises(ValueError):
            KBest(**bad)


# --- search and LLRs -------------------------------------------------------------------------

@pytest.mark.parametrize("name, nt, nr", [("QPSK", 1, 1), ("QPSK", 4, 4), ("16QAM", 2, 2), ("16QAM", 2, 4),
                                          ("64QAM", 2, 2)])
def test_full_search_is_exhaustive_maximum_likelihood(name, nt, nr):
    n0 = 0.05
    y, H, _ = _received(name, nt, nr, 12, n0)
    points, labels = constellation(name)
    vectors = np.array(list(product(range(len(points)), repeat=nt)))
    bits = labels[vectors].reshape(len(vectors), -1)
    full = int(np.sqrt(len(points))) ** (2 * nt - 1)
    metric = np.stack([np.sum(np.abs(y[i] - points[vectors] @ H[i].T) ** 2, axis=1) for i in range(12)])
    expect = np.stack([(metric[:, bits[:, b] == 1].min(axis=1) - metric[:, bits[:, b] == 0].min(axis=1)) / n0
                       for b in range(bits.shape[1])], axis=1)
    for sort, mmse in product((False, True), repeat=2):              # preprocessing cannot change an exact answer
        llr = KBest(full, sort, mmse, NO_CLIP)(y, H, n0, name)
        np.testing.assert_allclose(llr.reshape(12, -1), expect, atol=1e-9)


@pytest.mark.parametrize("key", [f[4:] for f in VECTORS.files if f.startswith("llr_")])
def test_llrs_equal_sionna(key):
    """Same column order, plain QR, list cut to K and clip level as NVIDIA Sionna: see validation/sionna_kbest.py."""
    name, nt, k = key.split("_")[0], int(key.split("_")[1]), int(key.split("_")[2])
    y, H, n0, table = VECTORS["y_" + key], VECTORS["H_" + key], float(VECTORS["n0_" + key]), _axis_table(name)
    order = np.argsort(-np.sum(np.abs(H) ** 2, axis=1), axis=1)
    Q, R, _ = kb.qr_decompose(np.take_along_axis(H, order[:, None], axis=2), sort=False)
    labels, dist = kb.candidate_list(*kb._real_tree(np.einsum("srt,sr->st", Q.conj(), y), R), table.amp, k)
    if k < dist[0].size:                                                         # Sionna prunes the leaves as well
        worst = np.partition(dist.reshape(len(y), -1), k - 1, axis=1)[:, k - 1, None, None]
        dist = np.where(dist <= worst, dist, np.inf)
    with np.errstate(invalid="ignore"):
        llr = kb.list_llrs(labels, dist, table, n0, 20.0)
    llr = llr.reshape(-1, nt, 2, table.q).swapaxes(2, 3).reshape(-1, nt, 2 * table.q)
    out = np.empty_like(llr)
    np.put_along_axis(out, order[:, :, None], llr, axis=1)
    np.testing.assert_allclose(out, VECTORS["llr_" + key], atol=1e-9)


def test_worked_example_of_the_guide():
    """2x2, +-1 on each stream: distances 0.05, 0.45, 5.57, 7.73; K = 1 loses the 0.45 and becomes over-confident."""
    y, H, amp = np.array([[0.4, -0.1]]), np.array([[[1, 0.8], [0.8, 1]]]), np.array([1.0, -1.0])
    Q, R, _ = kb.qr_decompose(H, sort=False)
    z = np.einsum("srt,sr->st", Q.conj(), y).real
    np.testing.assert_allclose(np.sort(kb.candidate_list(z, R.real, amp, 2)[1].ravel()), [0.05, 0.45, 5.57, 7.73])
    np.testing.assert_allclose(np.sort(kb.candidate_list(z, R.real, amp, 1)[1].ravel()), [0.05, 7.73])


def test_metrics_of_the_list_are_true_distances_with_mmse_preprocessing():
    n0 = 0.2
    y, H, _ = _received("16QAM", 2, 2, 30, n0)
    table = _axis_table("16QAM")
    _, dist, _ = kb._search(y, H, n0, table, KBest(8))
    true = kb.search_metrics(y, H, n0, "16QAM", KBest(8))
    offset = dist.reshape(30, -1) - true                                          # one constant per received vector
    np.testing.assert_allclose(offset, np.broadcast_to(offset[:, :1], offset.shape), atol=1e-12)


def test_one_survivor_without_noise_is_successive_cancellation():
    y, H, tx = _received("64QAM", 4, 4, 200, 1e-14)
    labels = constellation("64QAM")[1]
    np.testing.assert_array_equal(KBest(1)(y, H, 1e-14, "64QAM") < 0, labels[tx] == 1)


def test_missing_counter_hypotheses_get_the_clip_level():
    y, H, _ = _received("16QAM", 4, 4, 200, 0.01)
    llr = KBest(1, llr_clip=NO_CLIP)(y, H, 0.01, "16QAM")
    assert np.mean(np.abs(llr) == NO_CLIP) > 0.5 and np.all(np.isfinite(llr))
    np.testing.assert_allclose(KBest(1, llr_clip=6.0)(y, H, 0.01, "16QAM"), np.clip(llr, -6, 6), atol=1e-9)


def test_single_stream_equals_the_scalar_demapper():
    y, H, _ = _received("64QAM", 1, 2, 100, 0.05)
    x, v = mimo_zf(y, H, 0.05)
    np.testing.assert_allclose(KBest(8, llr_clip=NO_CLIP)(y, H, 0.05, "64QAM").ravel(),
                               demodulate(x.ravel(), "64QAM", v.ravel()), atol=1e-9)


def test_better_preprocessing_finds_the_ml_vector_more_often():
    y, H, _ = _received("16QAM", 4, 4, 1000, 0.05)
    best = kb.search_metrics(y, H, 0.05, "16QAM", KBest(256)).min(axis=1)
    found = [np.mean(kb.search_metrics(y, H, 0.05, "16QAM", KBest(2, *p)).min(axis=1) <= best * (1 + 1e-9))
             for p in kd.PREPROCESSING.values()]
    assert found[0] < found[1] < found[2]


def test_chunks_do_not_change_the_result():
    y, H, _ = _received("16QAM", 2, 2, 50, 0.05)
    small = kb.kbest_llr(y, H, 0.05, "16QAM", KBest(4), chunk=7)
    np.testing.assert_allclose(small, KBest(4)(y, H, 0.05, "16QAM"), atol=1e-11)


# --- complexity ------------------------------------------------------------------------------

def test_complexity_counts():
    assert visited_nodes(10**9, 2, "QPSK") == 2 + 4 + 8 + 16
    assert visited_nodes(1, 4, "16QAM") == 8 * 4
    assert visited_nodes(16, 4, "16QAM") == 4 + 16 + 6 * 64
    # 2 real levels, 1 survivor: Q^H y (4), then level 1: 2 products + 2 squares, level 2: 2 + 1 cancellation + 2
    assert real_multiplications(1, 1, 1, "QPSK") == 4 + 4 + 5
    assert linear_multiplications(1, 1, "QPSK") == 4 + 8
    counts = [real_multiplications(k, 4, 4, "16QAM") for k in (1, 2, 4, 8, 16, 64)]
    assert counts == sorted(counts) and counts[0] > linear_multiplications(4, 4, "16QAM")


# --- link and study --------------------------------------------------------------------------

def _small(params):
    p = copy.deepcopy(params)
    tb = {"a": 5120, "target_rate": 0.33}                              # 10 RB, 2 layers: 9600 coded bits
    p.update(n_rb=10, k_best=[2, 8], scenarios=[{"name": "a", "antennas": [2, 2], "correlation": "low", "tb": tb,
                                                 "snr_db": [5, 25]}])
    p["design"].update(scenario="a", snr_db=8, slots=2, batches=1, k_preprocessing=[1, 8], k_clip=[8], clips=[2, 8],
                       ml_res_per_slot=4)
    return p


def test_the_block_survives_the_link_and_is_lost_without_signal(params):
    p = kd.build_points(_small(params))[0][0][0]
    for snr, failed in ((40.0, 0), (-15.0, 1)):
        out = kd.trial(p, snr, np.random.default_rng(1))
        assert [out[f"errors|{n}"] for n in ("MMSE", "K = 2", "K = 8")] == [failed] * 3 and out["undetected"] == 0
    assert out == kd.trial(p, -15.0, np.random.default_rng(1))


def test_config_errors_are_reported(params):
    for change in ({"k_best": [4, 2]}, {"design": {**params["design"], "scenario": "nowhere"}}):
        with pytest.raises(ValueError):
            kd.build_points({**params, **change})


def _tables(params, shift):
    """BLER curves 10^(-(snr - x) / 2) / 10 that cross 0.1 at x = 20 dB for MMSE and 20 - shift[i] for the i-th K."""
    rows = []
    for sc in params["scenarios"]:
        for name, g in zip(["MMSE"] + [kd.k_name(k) for k in params["k_best"]], [0.0, *shift]):
            for x in np.arange(10.0, 27.0):
                bler = min(1.0, 0.1 * 10 ** (-(x - 20 + g) / 2))
                rows.append({"scenario": sc["name"], "detector": name, "snr_db": x, "bler": bler,
                             "block_errors": 1e4 * bler})
    return kd.tradeoff(rows, params)


def test_summary_accepts_and_rejects(params):
    d = params["design"]
    prep = [{"preprocessing": p, "k": k, "slots": 10, "block_errors": e, "bler": 0.1, "bler_mmse": 0.2, "ml_found": 1.0}
            for p, e in zip(kd.PREPROCESSING, (9, 6, 3)) for k in d["k_preprocessing"]]
    clip = [{"k": k, "llr_clip": c, "bler": 0.1} for k in d["k_clip"] for c in d["clips"]]
    good = _tables(params, [-2, 0, 1, 1.5, 1.6, 1.6])
    s = kd.summarize(good, prep, clip, 0, params)
    assert s["passed"] and s["scenarios"]["4x4 low, R = 0.48"]["gain_over_mmse_db"]["K = 8"] == pytest.approx(1.5)
    assert not kd.summarize(good, prep, clip, 1, params)["passed"]                              # undetected error
    assert not kd.summarize(_tables(params, [-2, 0, 1, 1.5, 1.6, -0.1]), prep, clip, 0, params)["passed"]
    assert not kd.summarize(_tables(params, [-2, 0, 1.5, 1.0, 1.6, 1.6]), prep, clip, 0, params)["passed"]
    worse = [{**r, "block_errors": 12 if r["preprocessing"] == "sorted MMSE-QR" else r["block_errors"]} for r in prep]
    assert not kd.summarize(good, worse, clip, 0, params)["passed"]


def test_run_writes_tables_and_figures(params, tmp_path):
    cfg = {"params": _small(params), "seed": 1, "stop": {"target_errors": 2, "max_trials": 2, "min_trials": 2}}
    s = kd.run(cfg, tmp_path, log=lambda *a: None)
    assert len(list(csv.DictReader((tmp_path / "results.csv").open()))) == 2 * 3
    for f in ("tradeoff.csv", "preprocessing.csv", "llr_clip.csv"):
        assert (tmp_path / f).exists(), f
    for f in ("bler_kbest.png", "kbest_tradeoff.png", "kbest_design.png"):
        assert (tmp_path / f).exists(), f
    assert s["ml_vector_in_list"]["sorted MMSE-QR"]["K = 8"] <= 1.0


@pytest.mark.slow
def test_full_sweep_passes(tmp_path):
    from nrsim.cli import main

    assert main(["run", str(ROOT / "configs" / "kbest_detection.yaml"), "-j", "0", "--check", "--out", str(tmp_path)]) == 0
