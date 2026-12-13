import numpy as np
import pytest

from nrsim.config import apply_override
from nrsim.experiments.awgn_ber import trial as awgn_trial
from nrsim.sim import StopRule, run_point, run_sweep


def coin_trial(params, snr_db, rng):
    """Every bit is wrong with probability p: a channel whose answer we know."""
    errs = int(rng.binomial(params["n"], params["p"]))
    return {"bit_errors": errs, "bits": params["n"], "block_errors": int(errs > 0), "blocks": 1}


def test_stops_on_error_target():
    r = run_point(coin_trial, {"n": 1000, "p": 0.01}, 0.0, StopRule(target_errors=100, max_trials=10_000), 1)
    assert r.stopped_by == "errors"
    assert 100 <= r.bit_errors < 100 + 40  # stopped within about one trial of the target


def test_stops_on_max_trials():
    r = run_point(coin_trial, {"n": 10, "p": 0.0}, 0.0, StopRule(target_errors=1, max_trials=7), 1)
    assert (r.stopped_by, r.trials, r.bit_errors) == ("max_trials", 7, 0)
    assert r.ber == 0.0


def test_scaled_rule_for_quick_runs():
    s = StopRule(target_errors=1000, max_trials=500).scaled(0.1)
    assert (s.target_errors, s.max_trials) == (100, 50)


def test_block_counting():
    r = run_point(coin_trial, {"n": 100, "p": 0.5}, 0.0, StopRule(target_errors=5, count="block"), 3)
    assert r.blocks == r.trials == 5 and r.bler == 1.0


def test_min_trials_respected():
    r = run_point(coin_trial, {"n": 1000, "p": 0.5}, 0.0, StopRule(target_errors=1, min_trials=4), 0)
    assert r.trials == 4


def test_bad_stop_rule():
    with pytest.raises(ValueError):
        StopRule(count="symbol")
    with pytest.raises(ValueError):
        StopRule(min_trials=5, max_trials=2)


def test_estimate_is_unbiased():
    r = run_point(coin_trial, {"n": 10_000, "p": 3e-3}, 0.0, StopRule(target_errors=2000), 5)
    assert r.ber == pytest.approx(3e-3, rel=0.1)


def _points():
    p = {"modulation": "16QAM", "symbols_per_trial": 2000}
    return [(p, snr, {"modulation": "16QAM"}) for snr in (4.0, 8.0, 10.0)]


def test_same_seed_same_result_and_worker_independent():
    stop = StopRule(target_errors=50, max_trials=20)
    serial = run_sweep(awgn_trial, _points(), stop, seed=11, workers=1)
    again = run_sweep(awgn_trial, _points(), stop, seed=11, workers=1)
    parallel = run_sweep(awgn_trial, _points(), stop, seed=11, workers=2)
    key = lambda rs: [(r.snr_db, r.bit_errors, r.bits, r.trials) for r in rs]  # noqa: E731
    assert key(serial) == key(again) == key(parallel)
    other = run_sweep(awgn_trial, _points(), stop, seed=12, workers=1)
    assert key(other) != key(serial)


def test_config_override():
    cfg = {"stop": {"target_errors": 100}, "params": {}}
    apply_override(cfg, "stop.target_errors=7")
    apply_override(cfg, "params.modulations=[QPSK,16QAM]")
    apply_override(cfg, "seed=3")
    assert cfg == {"stop": {"target_errors": 7}, "params": {"modulations": ["QPSK", "16QAM"]}, "seed": 3}
    with pytest.raises(ValueError):
        apply_override(cfg, "no_equals_sign")
