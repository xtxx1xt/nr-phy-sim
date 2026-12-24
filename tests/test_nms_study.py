"""The alpha scan and convergence experiment, and the decoder property it relies on."""

import json
from pathlib import Path

import numpy as np
import pytest

from nrsim.coding import decode, encode, ldpc_code, rate_match, rate_recover
from nrsim.config import load_config
from nrsim.experiments import nms_study

ROOT = Path(__file__).resolve().parents[1]


def _noisy_words(n_words=30, k=200, e=400, ebn0_db=2.0):
    rng = np.random.default_rng(5)
    code = ldpc_code(k)
    bits = rng.integers(0, 2, (n_words, k), dtype=np.uint8)
    sigma2 = 10 ** (-ebn0_db / 10) / (2 * k / e)
    y = 1.0 - 2.0 * rate_match(code, encode(code, bits), e) + rng.normal(0, np.sqrt(sigma2), (n_words, e))
    return code, rate_recover(code, 2 * y / sigma2)


@pytest.mark.parametrize("algorithm", ["bp", "nms"])
def test_a_larger_limit_only_continues_unconverged_words(algorithm):
    code, llr = _noisy_words()
    short, long = (decode(code, llr, algorithm=algorithm, max_iter=n) for n in (4, 20))
    done = short.valid
    assert 0 < done.sum() < done.size
    assert np.array_equal(short.info_bits[done], long.info_bits[done])
    assert np.array_equal(short.iterations[done], long.iterations[done])
    assert (long.iterations[~done] > 4).all()


def test_points_share_code_words_between_alphas_and_limits():
    params = load_config(ROOT / "configs" / "nms_study.yaml")["params"]
    pts = nms_study.alpha_points(params)
    assert len(pts) == sum(len(c["ebn0_db"]) for c in params["codes"])
    assert [d.get("alpha") for d in pts[0][0]["decoders"].values()] == [None, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
    conv = nms_study.convergence_points(params)
    assert [snr for _, snr, _ in conv] == [c["convergence_ebn0_db"] for c in params["codes"]]
    assert [d["max_iter"] for d in conv[0][0]["decoders"].values()] == 2 * params["convergence"]["iterations"]


@pytest.mark.slow
def test_full_sweep_passes(tmp_path):
    from nrsim.cli import main

    assert main(["run", str(ROOT / "configs" / "nms_study.yaml"), "-j", "0", "--check", "--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "summary.json").read_text())["passed"]
