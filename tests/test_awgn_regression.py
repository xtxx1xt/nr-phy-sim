"""Regression: simulated uncoded BER must sit within 0.2 dB of exact theory.

The fast test checks a few mid-curve points per modulation (seconds, runs in CI).
The slow test sweeps the full config used for the report figure.
"""

import json
from pathlib import Path

import pytest

from nrsim.cli import main
from nrsim.experiments.awgn_ber import trial
from nrsim.sim import StopRule, run_point
from nrsim.theory import snr_gap_db

TOL_DB = 0.2
CASES = [("QPSK", 6.0), ("16QAM", 10.0), ("64QAM", 14.0), ("256QAM", 18.0)]


@pytest.mark.parametrize("name,ebn0", CASES)
@pytest.mark.parametrize("demapper", ["maxlog", "logmap"])
def test_within_tolerance_of_theory(name, ebn0, demapper):
    params = {"modulation": name, "symbols_per_trial": 50_000, "demapper": demapper}
    r = run_point(trial, params, ebn0, StopRule(target_errors=400, max_trials=200), seed=2026)
    assert r.bit_errors >= 400
    gap = snr_gap_db(r.ber, ebn0, name)
    assert abs(gap) < TOL_DB, f"{name} @ {ebn0} dB: gap {gap:+.3f} dB"


def test_cli_quick_run_writes_outputs(tmp_path):
    out = tmp_path / "awgn"
    cfg = Path(__file__).resolve().parents[1] / "configs" / "awgn_ber.yaml"
    assert main(["run", str(cfg), "--quick", "--out", str(out),
                 "--set", "params.modulations={QPSK: {ebn0_db: [2, 6]}}"]) == 0
    for f in ("results.csv", "ber_awgn.png", "summary.json", "config_used.yaml"):
        assert (out / f).exists(), f
    assert json.loads((out / "summary.json").read_text())["checked_points"] == 2


@pytest.mark.slow
def test_full_sweep_passes(tmp_path):
    cfg = Path(__file__).resolve().parents[1] / "configs" / "awgn_ber.yaml"
    assert main(["run", str(cfg), "--out", str(tmp_path), "-j", "0", "--check"]) == 0
