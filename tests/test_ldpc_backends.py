"""The plain Python, NumPy and C++ min-sum decoders return the same bits, LLRs and iteration counts."""

import json
from pathlib import Path

import numpy as np
import pytest

from nrsim.cli import main
from nrsim.coding import cpp_available, decode, dlsch_coding, dlsch_decode, ldpc_code
from nrsim.coding import ldpc
from nrsim.experiments import ldpc_benchmark

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ldpc_benchmark.yaml"
VARIANTS = [("nms", {"alpha": 0.75}), ("nms", {"alpha": 0.7}), ("oms", {"beta": 0.5}), ("ms", {})]

needs_cpp = pytest.mark.skipif(not cpp_available(), reason="C++ core not built: pip install -e . --no-deps")
backend = pytest.mark.parametrize("backend", ["python", pytest.param("cpp", marks=needs_cpp)])


def noisy(code, n_words, seed, mean=1.0, std=1.5):
    """Decoder input around the all-zero word: a mixture of words that converge and words that do not."""
    rng = np.random.default_rng(seed)
    llr = rng.normal(mean * rng.uniform(0.3, 3.0, (n_words, 1)), std, (n_words, code.n_full))
    llr[:, :2 * code.zc] = 0.0
    llr[:, code.filler_slice] = ldpc.KNOWN_LLR
    return llr


def assert_identical(a, b):
    # Raw bytes, stricter than ==: 0.0 and -0.0 count as different.
    assert a.llr.tobytes() == b.llr.tobytes()
    assert np.array_equal(a.info_bits, b.info_bits) and a.info_bits.dtype == b.info_bits.dtype
    assert np.array_equal(a.valid, b.valid) and a.valid.dtype == b.valid.dtype
    assert np.array_equal(a.iterations, b.iterations) and a.iterations.dtype == b.iterations.dtype


@backend
@pytest.mark.parametrize("bg", [1, 2])
@pytest.mark.parametrize("algorithm, kw", VARIANTS)
def test_same_result_as_numpy(backend, bg, algorithm, kw):
    code = ldpc_code(100, bg=bg)
    llr = noisy(code, 12, seed=bg)
    ref = decode(code, llr, algorithm=algorithm, backend="numpy", **kw)
    assert ref.valid.any() and not ref.valid.all()            # both outcomes are compared
    assert_identical(decode(code, llr, algorithm=algorithm, backend=backend, **kw), ref)


@needs_cpp
@pytest.mark.parametrize("bg", [1, 2])
@pytest.mark.parametrize("zc", [int(z) for z in ldpc.lifting_sizes()])
def test_cpp_on_every_lifting_size(zc, bg):
    code = ldpc_code((22 if bg == 1 else 10) * zc - 1, zc=zc, bg=bg)
    llr = noisy(code, 3, seed=zc)
    assert_identical(decode(code, llr, 5, backend="cpp"), decode(code, llr, 5, backend="numpy"))


@backend
@pytest.mark.parametrize("algorithm, kw", VARIANTS)
def test_ties_zeros_and_saturation(backend, algorithm, kw):
    """Whole-number LLRs make ties for the minimum and exact zeros (of both signs); huge ones hit the clip."""
    code = ldpc_code(60)
    rng = np.random.default_rng(3)
    llr = rng.integers(-2, 4, (8, code.n_full)).astype(float)
    llr[1::2] *= -0.0 + (rng.random((4, code.n_full)) < 0.7)
    llr[4:] *= 3e3
    for early_stop in (True, False):
        run = lambda b: decode(code, llr, 12, algorithm, early_stop=early_stop, backend=b, **kw)  # noqa: E731
        assert_identical(run(backend), run("numpy"))
    if algorithm == "ms":
        assert np.abs(run("numpy").llr).max() == ldpc._LLR_CLIP


@backend
@pytest.mark.parametrize("max_iter", [0, 1, 2])
def test_iteration_limits(backend, max_iter):
    code = ldpc_code(40)
    llr = noisy(code, 4, seed=5, mean=2.0)
    for early_stop in (True, False):
        a, b = (decode(code, llr, max_iter, early_stop=early_stop, backend=x) for x in (backend, "numpy"))
        assert_identical(a, b)


@pytest.mark.parametrize("n_words", [1, 3])
@pytest.mark.parametrize("backend, algorithm", [("numpy", "bp"), ("numpy", "nms"), ("python", "nms"),
                                                pytest.param("cpp", "nms", marks=needs_cpp)])
def test_decoding_does_not_change_its_input(backend, algorithm, n_words):
    """NumPy once decoded in place when given a single word, so a second decoder saw the first one's output."""
    llr = noisy(ldpc_code(40), n_words, seed=9)
    before = llr.copy()
    decode(ldpc_code(40), llr, algorithm=algorithm, backend=backend)
    assert np.array_equal(llr, before)


@needs_cpp
def test_cpp_accepts_any_array():
    code = ldpc_code(40)
    llr = np.round(noisy(code, 6, seed=6))
    ref = decode(code, llr, backend="numpy")
    for same in (llr, np.asfortranarray(llr), llr[::-1][::-1], llr.astype(np.float32), llr.tolist()):
        assert_identical(decode(code, same, backend="cpp"), ref)
    one = decode(code, llr[2], backend="cpp")                  # a single word without batch axis
    assert np.array_equal(one.llr[0], ref.llr[2])
    assert decode(code, llr[:0], backend="cpp").llr.shape == (0, code.n_full)


def test_backend_selection(monkeypatch):
    code = ldpc_code(40)
    llr = noisy(code, 2, seed=7)
    for bad in ({"backend": "fortran"}, {"backend": "cpp", "algorithm": "bp"}, {"backend": "python", "algorithm": "bp"},
                {"algorithm": "turbo"}):
        with pytest.raises(ValueError):
            decode(code, llr, **bad)
    with pytest.raises(ValueError, match="finite"):
        decode(code, np.where(llr > 2, np.nan, llr))
    ref = decode(code, llr)
    monkeypatch.setattr(ldpc, "_ldpc_core", None)              # as on a machine without a compiler
    assert not cpp_available()
    assert_identical(decode(code, llr), ref)
    with pytest.raises(RuntimeError, match="pip install"):
        decode(code, llr, backend="cpp")


@needs_cpp
def test_cpp_core_rejects_indices_outside_the_code():
    code = ldpc_code(40)
    llr = np.zeros((1, code.n_full))
    ptr, col, shift = ldpc._edge_list(code)
    rest = (code.zc, 5, 0.75, 0.0, 1e4, True)
    ldpc._ldpc_core.decode_min_sum(llr, ptr, col, shift, *rest)
    for bad in ((ptr, col + 1, shift), (ptr, col, shift + 1), (ptr, col, shift - 1), (ptr + 1, col, shift),
                (ptr[::-1].copy(), col, shift), (ptr, col[:-1], shift)):
        with pytest.raises(ValueError):
            ldpc._ldpc_core.decode_min_sum(llr, *bad, *rest)
    with pytest.raises(ValueError):
        ldpc._ldpc_core.decode_min_sum(llr[:, :-1], ptr, col, shift, *rest)


@needs_cpp
def test_transport_chain_uses_the_same_decoder():
    tb = dlsch_coding(5000, 0.5)
    llr = np.random.default_rng(8).normal(1.0, 1.0, (2, 10000))
    a, b = (dlsch_decode(tb, llr, qm=2, algorithm="nms", backend=x) for x in ("cpp", "numpy"))
    assert np.array_equal(a.bits, b.bits) and np.array_equal(a.iterations, b.iterations)


@needs_cpp
def test_benchmark_run_and_acceptance(tmp_path):
    codes = "[{bg: 2, k_info: 40, ebn0_db: 3.0}, {bg: 1, k_info: 60, ebn0_db: 3.0}]"
    assert main(["run", str(CONFIG), "--quick", "--out", str(tmp_path), "--set", f"params.codes={codes}"]) == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["identical_outputs"] and s["cpp_built"] and (tmp_path / "ldpc_speed.png").exists()

    row = {"bg": 2, "k_info": 40, "identical": True, "cpp_ms": 1.0, "speedup_vs_numpy": 5.0}
    params = {"max_iter": 20, "min_speedup_vs_numpy": 3.0}
    assert ldpc_benchmark.summarize([row], params)["passed"]
    for bad in ({"identical": False}, {"speedup_vs_numpy": 2.0}):
        assert not ldpc_benchmark.summarize([row, {**row, **bad}], params)["passed"]
    without = {k: v for k, v in row.items() if k not in ("cpp_ms", "speedup_vs_numpy")}
    assert not ldpc_benchmark.summarize([without], params)["passed"]
