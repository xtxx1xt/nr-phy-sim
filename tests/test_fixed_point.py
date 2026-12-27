"""The fixed-point min-sum decoder: number format, integer check node, C++ against NumPy, and the study built on it."""

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from nrsim.cli import main
from nrsim.coding import FixedPoint, cpp_available, decode, ldpc, ldpc_code
from nrsim.coding.fixed_point import check_node_fixed, integer_rule
from nrsim.config import load_config
from nrsim.experiments import fixed_point as study

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "fixed_point.yaml"
VARIANTS = [("nms", {"alpha": 0.75}), ("nms", {"alpha": 0.6875}), ("oms", {"beta": 0.5}), ("ms", {})]
FORMATS = [FixedPoint(4, 0.6), FixedPoint(5, 0.5), FixedPoint(6, 0.25), FixedPoint(8, 0.125), FixedPoint(4, 0.5, 0),
           FixedPoint(5, 0.5, llr_max=15), FixedPoint(12, 0.01, 3)]
needs_cpp = pytest.mark.skipif(not cpp_available(), reason="C++ core not built: pip install -e . --no-deps")


def noisy(code, n_words, seed, mean=1.0, std=1.5):
    rng = np.random.default_rng(seed)
    llr = rng.normal(mean * rng.uniform(0.3, 3.0, (n_words, 1)), std, (n_words, code.n_full))
    llr[:, :2 * code.zc] = 0.0
    llr[:, code.filler_slice] = ldpc.KNOWN_LLR
    return llr


def assert_identical(a, b):
    assert np.array_equal(a.llr, b.llr) and np.array_equal(a.info_bits, b.info_bits)
    assert np.array_equal(a.valid, b.valid) and np.array_equal(a.iterations, b.iterations)


def test_number_format():
    f = FixedPoint(4, 0.5)
    assert (f.msg_max, f.post_max) == (7, 31)
    x = f.quantize([0.0, 0.2, 0.3, -0.3, 1.0, 3.4, 3.6, 100.0, -100.0])
    assert x.tolist() == [0, 0, 1, -1, 2, 7, 7, 7, -7] and x.dtype == np.int16
    assert f.quantize([9.0, -9.0, 0.6], limit=4).tolist() == [4, -4, 1]
    # One step below the largest message: 0.75 * 7 -> 5, and 7 - 1 = 6. Never zero.
    assert (f.channel_limit(12, 0), f.channel_limit(16, 1), FixedPoint(2, 1.0).channel_limit(12, 0)) == (4, 5, 1)
    assert FixedPoint(4, 0.5, llr_max=7).channel_limit(12, 0) == 7
    for bad in ((1, 0.5), (13, 0.5), (4, 0.0), (4, np.nan), (4, 0.5, -1), (12, 0.5, 4), (4, 0.5, 2, 8), (4, 0.5, 2, 0)):
        with pytest.raises(ValueError):
            FixedPoint(*bad)


def test_integer_rule():
    assert integer_rule("nms", 0.75, 9, 0.5) == (12, 0)
    assert integer_rule("ms", 0.1, 9, 0.5) == (16, 0)
    assert [integer_rule("oms", 9, 0.5, s)[1] for s in (1.0, 0.7, 0.5, 0.25, 0.0625)] == [1, 1, 1, 2, 8]
    with pytest.raises(ValueError, match="1/16"):
        integer_rule("nms", 0.7, 0, 0.5)
    with pytest.raises(ValueError, match="plain min-sum"):
        integer_rule("oms", 0, 0.5, 1.01)


@pytest.mark.parametrize("alpha16, offset", [(12, 0), (11, 0), (16, 0), (16, 1), (16, 3)])
def test_check_node_is_its_definition_in_exact_arithmetic(alpha16, offset):
    m_max = 7
    q = np.random.default_rng(1).integers(-12, 13, (5, 400)).astype(np.int16)      # beyond msg_max, ties, zeros
    r = check_node_fixed(q, alpha16, offset, m_max)
    for k in range(q.shape[1]):
        for v in range(q.shape[0]):
            others = [int(x) for i, x in enumerate(q[:, k]) if i != v]
            exact = Fraction(alpha16, 16) * min([m_max] + [abs(x) for x in others])
            mag = max(math.ceil(exact - Fraction(1, 2)) - offset, 0)               # nearest, halves down
            assert r[v, k] == (-mag if sum(x < 0 for x in others) % 2 else mag)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cpp", marks=needs_cpp)])
@pytest.mark.parametrize("algorithm, kw", [("oms", {"beta": 0.5}), ("ms", {})])
def test_equals_floating_point_when_nothing_is_rounded_or_saturated(backend, algorithm, kw):
    """LLRs that are whole steps, an offset of whole steps and wide registers: both decoders are then exact."""
    code = ldpc_code(100, zc=10)                                                   # no filler bits
    llr = np.round(noisy(code, 20, seed=2) / 0.25) * 0.25
    ref = decode(code, llr, 6, algorithm, backend="numpy", **kw)
    assert ref.valid.any() and not ref.valid.all() and np.abs(ref.llr).max() < 500
    assert_identical(decode(code, llr, 6, algorithm, backend=backend, fixed=FixedPoint(12, 0.25, 3), **kw), ref)


@needs_cpp
@pytest.mark.parametrize("fixed", FORMATS, ids=str)
@pytest.mark.parametrize("algorithm, kw", VARIANTS)
def test_cpp_equals_numpy(algorithm, kw, fixed):
    for bg in (1, 2):
        code = ldpc_code(100, bg=bg)
        llr = noisy(code, 12, seed=bg)
        for limits in ({"max_iter": 20}, {"max_iter": 3, "early_stop": False}, {"max_iter": 0}):
            a, b = (decode(code, llr, algorithm=algorithm, fixed=fixed, backend=x, **limits, **kw)
                    for x in ("cpp", "numpy"))
            assert_identical(a, b)
            assert np.abs(a.llr).max() <= fixed.post_max * fixed.step


@needs_cpp
@pytest.mark.parametrize("bg", [1, 2])
def test_cpp_equals_numpy_on_every_lifting_size(bg):
    for zc in (int(z) for z in ldpc.lifting_sizes()):
        code = ldpc_code((22 if bg == 1 else 10) * zc - 1, zc=zc, bg=bg)
        llr = noisy(code, 2, seed=zc)
        a, b = (decode(code, llr, 3, backend=x, fixed=FixedPoint(5, 0.5)) for x in ("cpp", "numpy"))
        assert_identical(a, b)


@pytest.mark.parametrize("algorithm", ["nms", "oms"])
def test_a_wrong_parity_bit_in_a_single_check_is_corrected(algorithm):
    """Most parity bits have one check. Its largest message has to outweigh the largest channel LLR."""
    code = ldpc_code(40)
    llr = np.full((1, code.n_full), 50.0)                                          # the all-zero word, strong LLRs
    llr[:, :2 * code.zc] = 0.0
    llr[0, -1] *= -1                                                               # the last extension column
    res = decode(code, llr, 20, algorithm, fixed=FixedPoint(4, 0.5))
    assert res.valid.all() and res.iterations[0] < 5 and (res.llr > 0).all()
    stuck = decode(code, llr, 20, algorithm, fixed=FixedPoint(4, 0.5, llr_max=7))
    assert not stuck.valid.any() and stuck.llr[0, -1] < 0 and not stuck.info_bits.any()


def test_interface(monkeypatch):
    code, fixed = ldpc_code(40), FixedPoint(6, 0.25)
    llr = noisy(code, 3, seed=4, mean=2.0)
    before = llr.copy()
    ref = decode(code, llr, fixed=fixed)
    assert np.array_equal(llr, before)
    assert np.array_equal(ref.llr / fixed.step, np.round(ref.llr / fixed.step))
    assert ref.valid.all() and (ref.llr[:, code.filler_slice] > 0).all()
    for bad in ({"algorithm": "bp"}, {"backend": "python"}):
        with pytest.raises(ValueError, match="fixed point"):
            decode(code, llr, fixed=fixed, **bad)
    monkeypatch.setattr(ldpc, "_ldpc_core", None)                                  # no compiler: NumPy, same result
    assert_identical(decode(code, llr, fixed=fixed), ref)
    with pytest.raises(RuntimeError, match="pip install"):
        decode(code, llr, fixed=fixed, backend="cpp")
    monkeypatch.setattr(ldpc, "_ldpc_core", object())                              # a core built before this decoder
    with pytest.raises(RuntimeError, match="out of date"):
        decode(code, llr, fixed=fixed)


@needs_cpp
def test_cpp_core_rejects_formats_that_overflow():
    code = ldpc_code(40)
    llr = np.zeros((1, code.n_full), dtype=np.int16)
    graph = (*ldpc._edge_list(code), code.zc, 5)
    run = lambda x, *rule: ldpc._ldpc_core.decode_fixed(x, *graph, *rule, True)  # noqa: E731
    run(llr, 12, 0, 7, 31)
    for bad in ((17, 0, 7, 31), (-1, 0, 7, 31), (12, -1, 7, 31), (12, 0, 0, 31), (12, 0, 7, 6), (12, 0, 7, 32760)):
        with pytest.raises(ValueError):
            run(llr, *bad)
    with pytest.raises(ValueError, match="post_max"):
        run(llr + 32, 12, 0, 7, 31)


# ------------------------------------------------------------------------------------------------ the study


def _params():
    return load_config(CONFIG)["params"]


def test_the_step_with_the_lowest_geometric_mean_is_chosen():
    params = {**_params(), "steps": {4: [0.5, 1.0]}}
    scan = [{"code": c["name"], "algorithm": a["name"], "bits": 4, "step": s, "block_errors": e}
            for a in params["algorithms"] for c, per_step in zip(params["codes"], [(10, 80), (10, 1), (10, 1)])
            for s, e in zip((0.5, 1.0), per_step)]
    # Sums 30 and 82, but products 1000 and 80: one bad code does not decide alone.
    assert study.choose_steps(scan, params) == {a["name"]: {4: 1.0} for a in params["algorithms"]}


def _curves(params, loss_db):
    """Synthetic waterfalls: one decade per 0.25 dB, shifted by loss_db(bits, iterations)."""
    rows = []
    for a in params["algorithms"]:
        for c in params["codes"]:
            for b in (study.FLOAT, *params["steps"]):
                for n in params["iterations"]:
                    for x in c["ebn0_db"]:
                        bler = 10 ** (-(x - c["ebn0_db"][0] - 0.2 - loss_db(b, n)) / 0.25)    # a straight line
                        rows.append({"code": c["name"], "decoder": study.curve_name(a, b, n), "ebn0_db": x,
                                     "bler": bler, "block_errors": int(1e6 * bler)})
    return rows


def test_losses_and_acceptance():
    params = _params()
    steps = {a["name"]: {b: 0.5 for b in params["steps"]} for a in params["algorithms"]}
    by_iter = {5: 0.8, 10: 0.2, 20: 0.0}

    def result(by_bits, extra=lambda b, n: 0.0):
        losses = study.loss_table(_curves(params, lambda b, n: by_iter[n] + by_bits.get(b, 0.0) + extra(b, n)), params)
        return losses, study.summarize([], losses, steps, params)

    good = {4: 0.4, 5: 0.15, 6: 0.05, 8: 0.01}
    losses, s = result(good)
    assert s["passed"]
    for r in losses:
        q = good.get(r["bits"], 0.0)
        assert r["quantisation_loss_db"] == pytest.approx(q, abs=2e-3)
        assert r["total_loss_db"] == pytest.approx(q + by_iter[r["max_iter"]], abs=2e-3)
    assert not result({**good, 6: 0.12})[1]["quantisation_loss_within_limits"]
    assert not result({**good, 4: -0.15})[1]["quantisation_loss_within_limits"]
    assert not result(good, lambda b, n: 0.3 if (b, n) == (5, 20) else 0.0)[1]["more_iterations_never_hurt"]
    assert not result({**good, 4: 9.0})[1]["all_measured"]


def test_every_decoder_sees_the_same_words_and_the_chosen_format():
    params = _params()
    steps = {a["name"]: {4: 0.7, 6: 0.25} for a in params["algorithms"]}
    points = study.curve_points(params, steps)
    assert len(points) == sum(len(c["ebn0_db"]) for c in params["codes"])
    decoders = points[0][0]["decoders"]
    assert len(decoders) == 2 * 3 * 3
    first = next(iter(decoders.values()))
    assert first["fixed"] is None and first["max_iter"] == max(params["iterations"])
    d = decoders[study.curve_name(params["algorithms"][1], 6, 10)]
    assert d["algorithm"] == "oms" and d["max_iter"] == 10 and d["fixed"] == {"bits": 6, "step": 0.25, "extra_bits": 2}


@needs_cpp
def test_small_run(tmp_path):
    code = "[{name: small, k_info: 40, e: 120, ebn0_db: [1.0, 3.0], step_scan_ebn0_db: 2.0}]"
    assert main(["run", str(CONFIG), "--quick", "--out", str(tmp_path), "--set", f"params.codes={code}"]) == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert set(s["steps"]) == {a["name"] for a in _params()["algorithms"]}
    for name in ("fixed_point_loss.png", "fixed_point_bler.png", "fixed_point_step.png", "losses.csv",
                 "step_scan.csv", "design_scan.csv"):
        assert (tmp_path / name).exists()


@pytest.mark.slow
def test_full_sweep_passes(tmp_path):
    assert main(["run", str(CONFIG), "-j", "0", "--check", "--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "summary.json").read_text())["passed"]
