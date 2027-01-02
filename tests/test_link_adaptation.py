"""Link adaptation: the AWGN table, effective SNR, choice of the MCS, Shannon limits under fading, and the experiment's logic."""

import copy
import csv
from pathlib import Path

import numpy as np
import pytest

from nrsim.config import load_config
from nrsim.experiments import link_adaptation as la
from nrsim.link_adaptation import Waterfall, choose, effective_snr_db, fit_waterfall, predict_bler
from nrsim.theory import ergodic_capacity_rayleigh, fixed_rate_throughput
from nrsim.utils import db2lin

ROOT = Path(__file__).resolve().parents[1]
K, L = la.KNOWN, la.LMMSE


@pytest.fixture(scope="module")
def params():
    return load_config(ROOT / "configs" / "link_adaptation.yaml")["params"]


@pytest.fixture(scope="module")
def table():
    return {4: (-1.7, 0.12), 13: (6.0, 0.12), 26: (17.3, 0.1)}


# --- table and choice -------------------------------------------------------------------------

def test_waterfall_fit_recovers_the_curve():
    true, rng = Waterfall(6.1, 0.12), np.random.default_rng(1)
    x = np.arange(5.6, 6.7, 0.1)
    fit = fit_waterfall(x, rng.binomial(2000, true.bler(x)), np.full(x.size, 2000))
    assert fit.snr50_db == pytest.approx(6.1, abs=0.01) and fit.width_db == pytest.approx(0.12, rel=0.05)
    assert true.bler(true.snr_at(0.1)) == pytest.approx(0.1) and true.snr_at(0.1) > true.snr50_db
    with pytest.raises(ValueError):
        fit_waterfall([5, 6], [10, 0], [10, 10])                 # all or nothing: the width is unknown


@pytest.mark.parametrize("modulation", ["QPSK", "16QAM", "64QAM"])
def test_effective_snr(modulation):
    for x in (-5.0, 3.0, 12.0):
        assert effective_snr_db(np.full(50, db2lin(x)), modulation) == pytest.approx(x, abs=0.02)      # a flat channel keeps its SNR
    half_faded = np.array([db2lin(10.0), db2lin(-10.0)])
    mixed = effective_snr_db(half_faded, modulation)
    assert -10 < mixed < 10 * np.log10(half_faded.mean())                                # concave information: fades cost more than peaks give
    assert effective_snr_db(2 * half_faded, modulation) > mixed


def test_choice_takes_the_fastest_mcs_that_meets_the_target(table):
    w, mod = {i: Waterfall(*v) for i, v in table.items()}, {4: "QPSK", 13: "16QAM", 26: "64QAM"}
    eff = {4: 0.6, 13: 1.9, 26: 5.1}
    snr_eff = lambda x: {m: effective_snr_db(np.full(10, db2lin(x)), m) for m in mod.values()}  # noqa: E731
    at = lambda x, margin=0.0: choose(predict_bler(snr_eff(x), w, mod, margin), eff)  # noqa: E731
    assert [at(x) for x in (0.0, 6.0, 6.5, 17.0, 18.0)] == [4, 4, 13, 13, 26]            # at 6.0 dB MCS 13 would lose half its blocks
    assert at(6.5, margin=0.5) == 4 and at(7.0, margin=0.5) == 13                        # a margin moves every switching point up
    assert at(-10.0) == 4                                                                # nothing meets the target: the most robust one
    assert choose({4: 0.0, 13: 0.3}, eff) == 4 and choose({4: 0.0, 13: 0.3}, eff, target=0.3) == 13


# --- Shannon limits ---------------------------------------------------------------------------

def test_ergodic_capacity():
    h2 = np.random.default_rng(0).exponential(size=400000)
    for x in (-5.0, 10.0, 25.0):
        assert ergodic_capacity_rayleigh(x) == pytest.approx(np.mean(np.log2(1 + h2 * db2lin(x))), rel=0.01)
        assert ergodic_capacity_rayleigh(x) < np.log2(1 + db2lin(x))


def test_best_fixed_rate():
    assert fixed_rate_throughput(np.array([1.0, 2.0, 4.0, 5.0])) == (2.0, 4.0)           # 4 x 1/2; ties go to the lower rate, none here
    assert fixed_rate_throughput(np.full(7, 3.0)) == (3.0, 3.0)                          # no fading, no outage
    snr = db2lin(15.0)
    c = np.log2(1 + snr * np.random.default_rng(0).exponential(size=200000))
    rate = np.linspace(0.1, 10, 2000)
    assert fixed_rate_throughput(c)[0] == pytest.approx(np.max(rate * np.exp(-(2**rate - 1) / snr)), rel=0.01)


def test_drawn_capacities_average_to_the_closed_form(params):
    snr = [0.0, 20.0]
    c = la.draw_capacities(params, snr, 1500, np.random.default_rng(3))
    error = c.mean(axis=0) - ergodic_capacity_rayleigh(np.array(snr))
    assert np.all(np.abs(error) < 4 * c.std(axis=0) / np.sqrt(c.shape[0]))
    assert np.all(c.std(axis=0) > 0.1)                                                   # the band holds a few independent fades only


# --- one slot ---------------------------------------------------------------------------------

def _trial(params, table, snr_db, seed=1):
    p = {**params, "mcs": [4, 13], "table": table, "efficiency": {i: la.allocate(params, i).efficiency for i in table}}
    return p, la.fading_trial(p, snr_db, np.random.default_rng(seed))


def test_allocation_follows_the_specification(params):
    a = la.allocate(params, 13)
    assert (a.tb.a, a.n_re, a.g, a.mcs.modulation) == (11784, 6120, 24480, "16QAM")
    assert a.efficiency == pytest.approx(11784 / 6120)
    assert -0.1 < la.reference_snr_db(a, 0.1) - 5.19 < 0.1                               # 0.7 dB above log2(1 + SNR) = 1.93


def test_every_mcs_sees_the_same_channel_and_noise(params, table, monkeypatch):
    seen, send = [], la.transmit_slot
    monkeypatch.setattr(la, "transmit_slot", lambda *a: seen.append(send(*a)) or seen[-1])
    _trial(params, table, 30.0)
    assert len(seen) >= 2 and len({s["bits"].size for s in seen}) >= 2
    pilots = [s["Y"][0:612:2, 2] for s in seen]
    assert all(np.array_equal(s["H"], seen[0]["H"]) and s["slot"] == seen[0]["slot"] for s in seen)
    assert all(np.allclose(p, pilots[0], atol=1e-2) for p in pilots)                     # the same DM-RS and noise, up to the ICI from the data


def test_hopeless_mcs_is_not_sent(params, table, monkeypatch):
    sent = []
    monkeypatch.setattr(la, "allocate", lambda p, i, keep=la.allocate: sent.append(i) or keep(p, i))
    p = {**params, "mcs": [4, 13], "table": table, "efficiency": {4: 0.6, 13: 1.9, 26: 5.1}}
    out = la.fading_trial(p, -4.0, np.random.default_rng(1))
    assert sent == [4] and out[f"errors|{K}|13"] == out[f"errors|{L}|13"] == 1
    la.fading_trial({**p, "hopeless_db": 50.0}, -4.0, np.random.default_rng(1))
    assert sent == [4, 4, 13]


def test_table_offset():
    """Losses made with a table 0.3 dB worse than the one used for the prediction."""
    w, eff = Waterfall(6.0, 0.1), np.random.default_rng(0).normal(6.0, 3.0, size=20000)
    rows = [{"slots": eff.size, f"block_errors, {K}": w.bler(eff - 0.3).sum(),
             **{f"predicted, table moved {s:g} dB": w.bler(eff - s).mean() for s in la.SHIFTS_DB}}]
    assert la.table_offset(rows) == pytest.approx(0.3, abs=0.01)


def test_trial_at_the_extremes(params, table):
    p, good = _trial(params, table, 45.0)
    best = p["efficiency"]
    for name in (K, L):
        assert good[f"errors|{name}|4"] == good[f"errors|{name}|13"] == 0
        assert good[f"throughput|{la.CHOSEN}|{name}"] == good[f"hindsight|{name}"] == best[13]
        assert good[f"throughput|{la.EVERY}|{name}"] == best[26]                         # not among the chosen ones, sent in addition
    assert good["predicted|26"] < 1e-6 and good["undetected"] == 0
    _, bad = _trial(params, table, -15.0)
    assert bad[f"throughput|{la.EVERY}|{K}"] == 0 and bad[f"lost|{la.CHOSEN}|{K}"] == 1 and bad["predicted|4"] > 1 - 1e-6
    assert bad["capacity"] < best[4]


# --- envelope and acceptance ------------------------------------------------------------------

def test_snr_for_a_throughput():
    assert la.snr_for(1.5, [0, 2, 4], [0.0, 1.0, 2.0]) == pytest.approx(3.0)
    assert la.snr_for(1.0, [0, 2, 4, 6], [0.0, 1.2, 0.8, 2.0]) == pytest.approx(2 / 1.2)  # the first time
    assert np.isnan(la.snr_for(3.0, [0, 2], [0.0, 1.0])) and np.isnan(la.snr_for(0.5, [0, 2], [1.0, 2.0]))


def _synthetic(params):
    """Rows of a link that behaves: codes 1 dB from their limit, a loss of a few dB from fading."""
    indices, tab = params["mcs"], []
    for i in la.all_mcs(params):
        a = la.allocate(params, i)
        ref = la.reference_snr_db(a, 0.1)
        tab.append({"mcs": i, "efficiency": a.efficiency, "snr50_db": ref + 0.7, "width_db": 0.1, "snr_at_target_db": ref + 0.83,
                    "gap_to_block_limit_db": 0.83})
    eff = {r["mcs"]: r["efficiency"] for r in tab}
    at = {r["mcs"]: r["snr_at_target_db"] + 7.0 for r in tab}
    bler, thr = [], []
    for x in np.arange(-6.0, 33.0):
        p = {i: float(1 / (1 + 9 * 10 ** ((x - at[i]) / 4))) for i in at}
        bler += [{"snr_db": x, "mcs": i, "slots": 500, "bler_predicted": p[i],
                  **{f"predicted, table moved {s:g} dB": p[i] + 0.1 * s * p[i] * (1 - p[i]) for s in la.SHIFTS_DB},
                  **({f"bler, {n}": p[i] for n in (K, L)} if i in indices else {}),
                  **({f"block_errors, {n}": 500 * p[i] for n in (K, L)} if i in indices else {})} for i in at]
        fixed = {i: eff[i] * (1 - p[i]) for i in indices}
        best = max(fixed, key=fixed.get)
        row = {"snr_db": x, "ergodic capacity": float(ergodic_capacity_rayleigh(x)), "capacity of these slots": float(ergodic_capacity_rayleigh(x)),
               "fixed-rate limit": float(ergodic_capacity_rayleigh(x - 4)), "best fixed, all MCS, predicted": max(eff[i] * (1 - p[i]) for i in eff)}
        for n in (K, L):
            row.update({f"best fixed, {n}": fixed[best], f"its mcs, {n}": best, f"its bler, {n}": p[best],
                        f"fixed at target, {n}": max([fixed[i] for i in indices if p[i] <= 0.1], default=0.0)})
            for label in la.POLICIES:
                row.update({f"per slot, {label}, {n}": max(fixed[best], min(float(ergodic_capacity_rayleigh(x - 3)), 5.1)),
                            f"bler per slot, {label}, {n}": 0.05})
        thr.append(row)
    return tab, bler, thr


def test_acceptance_logic(params):
    tab, bler, thr = _synthetic(params)
    good = la.summarize(tab, bler, thr, 0, params)
    assert good["passed"], good
    assert good["mean_gaps"][f"per slot, {la.EVERY}, {L}"]["to_ergodic_capacity_db"] == pytest.approx(3.0, abs=0.2)
    assert good["mean_gaps"][f"best fixed, {L}"]["to_fixed_rate_limit_db"] > 0

    def rejected(key, tab=tab, bler=bler, thr=thr, undetected=0):
        s = la.summarize(tab, bler, thr, undetected, params)
        return not s["passed"] and (key is None or s[key] is False)

    assert rejected(None, undetected=99)
    assert rejected("awgn_gap_within_limits", tab=[{**r, "gap_to_block_limit_db": -0.1} for r in tab])
    assert rejected("below_shannon", thr=[{**r, "capacity of these slots": r["ergodic capacity"] * 0.5} for r in thr])
    assert rejected("choice_per_slot_helps", thr=[{**r, f"per slot, {la.CHOSEN}, {L}": 0.5 * r[f"best fixed, {L}"]} for r in thr])
    assert rejected("table_predicts_fading", bler=[{**b, **{k: v * 0.5 for k, v in b.items() if k.startswith("predicted, ")}} for b in bler])
    assert rejected("every_mcs_has_a_curve", bler=[{**b, f"bler, {L}": max(0.2, b.get(f"bler, {L}", 1.0))} if b["mcs"] == 26 else b for b in bler])


def test_run_writes_rows_and_figures(params, tmp_path, monkeypatch):
    monkeypatch.setattr(la, "all_mcs", lambda p: (4, 8, 13))
    p = copy.deepcopy(params)
    p.update(mcs=[4, 13], n_rb=20, awgn_offsets_db=[0.6, 0.9, 1.2, 1.5], snr_range_db=[0, 31], snr_step_db=10, slots=4, capacity_draws=50)
    cfg = {"params": p, "stop_awgn": {"target_errors": 10, "max_trials": 20, "min_trials": 10}, "seed": 1}
    s = la.run(cfg, tmp_path, log=lambda *a: None)
    rows = list(csv.DictReader((tmp_path / "bler.csv").open()))
    assert len(rows) == 4 * 3 and {r["mcs"] for r in rows if r[f"bler, {L}"]} == {"4", "13"}
    assert len(list(csv.DictReader((tmp_path / "throughput.csv").open()))) == 4
    assert [r["tbs"] for r in csv.DictReader((tmp_path / "mcs_table.csv").open())] == ["1480", "2856", "4608"]
    assert (tmp_path / "bler_mcs.png").exists() and (tmp_path / "throughput_envelope.png").exists()
    assert set(s["snr_at_target_db"]) == {"4", "13"}


@pytest.mark.slow
def test_full_run_passes(tmp_path):
    from nrsim.cli import main

    assert main(["run", str(ROOT / "configs" / "link_adaptation.yaml"), "-j", "0", "--check", "--out", str(tmp_path)]) == 0
