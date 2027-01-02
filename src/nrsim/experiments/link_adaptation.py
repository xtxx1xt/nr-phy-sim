"""Link adaptation: BLER of several MCS over TDL-C, the throughput envelope, and its distance to the Shannon limit.

Stage 1, AWGN. Every MCS of 38.214 Table 5.1.3.1-1 sends transport blocks of the size the specification gives for the allocation. Each
curve is fitted by two numbers, which make the lookup table (``link_adaptation.Waterfall``).

Stage 2, fading. One trial is one channel realisation. Every chosen MCS sends its transport block through that same channel with the same
noise, and two receivers decode it: one knows the channel, one estimates it from the DM-RS (LMMSE).

Throughput of an MCS = TBS / (data REs) x (1 - BLER), in bits per data RE. Two ways to use the MCS:

  * one MCS per average SNR: the best MCS at each SNR, the upper envelope of the throughput curves. The transmitter does not know the fades,
    so a slot whose channel is too weak is lost whatever the code.
  * one MCS per slot: the most efficient MCS whose BLER, predicted from the channel of that slot and the AWGN table, is at most the target.
    The table is read ``margin_db`` below the effective SNR; "no margin" shows what that is worth. The prediction is used in the slot it
    was made for (no feedback delay).

Each has its own Shannon limit, from Gaussian signals and ideal codes: the best single rate with outage, max R P(C(h) >= R), and the
ergodic capacity E[log2(1 + |h|^2 SNR)]. REs without data (DM-RS, control) count neither in the throughput nor in the limits.

Acceptance: every chosen MCS has a BLER curve that crosses ``bler_target``, and a higher MCS needs more SNR; in AWGN no MCS beats the
finite-blocklength limit or is further than ``max_awgn_gap_db`` from it; with the channel known, moving the table by at most
``prediction_tolerance_db`` of effective SNR explains the blocks each MCS lost over fading (``table_offset_db``); no throughput exceeds its
Shannon limit; choosing per slot never does worse than the envelope (both within ``throughput_tolerance``); and no more wrong payloads
pass the CRCs than ``max_undetected``.

To save time an MCS is not decoded, but counted as lost, in slots whose effective SNR is ``hopeless_db`` below its 50 % point in AWGN. That
is below the finite-blocklength limit of every MCS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from ..channel import TDLChannel, awgn
from ..coding import TransportBlockCoding, dlsch_coding, dlsch_decode, dlsch_encode, rate_matched_sizes
from ..link_adaptation import Waterfall, choose, effective_snr_db, fit_waterfall, predict_bler
from ..modulation import demodulate, modulate
from ..nr import MCS_TABLES, Mcs, extract_data, mcs, n_data_re, pdsch_tbs, scrambling_sequence
from ..plotting import INK, INK_2, save, series_color
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import bler_parallel_channels, ergodic_capacity_rayleigh, fixed_rate_throughput
from ..utils import db2lin, esn0_db_to_n0, lin2db
from .coded_fading import snr_at
from .ldpc_awgn import _MARKERS, _axes
from .ofdm_awgn import make_link
from .ofdm_fading import estimate_channel, make_channel_model, soft_bits, transmit_slot

KNOWN, LMMSE = "channel known", "LMMSE estimate"
CHOSEN, EVERY, PLAIN = "chosen MCS", "all MCS", "all MCS, no margin"
POLICIES = (CHOSEN, EVERY, PLAIN)
SHIFTS_DB = (-0.25, 0.0, 0.25, 0.5, 0.75, 1.0)          # of the table, to find the one that explains the losses over fading
RECEIVERS = {KNOWN: {"csi": "perfect"}, LMMSE: {"csi": "lmmse", "prior": "matched_exponential"}}


@dataclass(frozen=True)
class Allocation:
    """One MCS on the configured PDSCH."""
    mcs: Mcs
    n_re: int                   # data REs of the slot
    tb: TransportBlockCoding

    @property
    def g(self) -> int:
        return self.n_re * self.mcs.qm

    @property
    def efficiency(self) -> float:
        """Information bits per data RE when no block is lost."""
        return self.tb.a / self.n_re


def allocate(params: dict, index: int) -> Allocation:
    entry = mcs(index, int(params.get("mcs_table", 1)))
    carrier, pdsch = make_link({**params, "modulation": entry.modulation})
    return Allocation(entry, n_data_re(carrier, pdsch), dlsch_coding(pdsch_tbs(carrier, pdsch, entry), entry.rate))


def all_mcs(params: dict) -> range:
    return range(len(MCS_TABLES[int(params.get("mcs_table", 1))]))


def reference_snr_db(alloc: Allocation, bler: float) -> float:
    """SNR in AWGN at which the finite-blocklength limit for this modulation and block size reaches ``bler``."""
    sizes = rate_matched_sizes(alloc.g, alloc.tb.seg.c, alloc.mcs.qm)
    f = lambda x: np.log(max(bler_parallel_channels(np.full(alloc.n_re, db2lin(x)), sizes, alloc.tb.seg.k_prime,  # noqa: E731
                                                    alloc.mcs.modulation), 1e-300) / bler)
    return float(brentq(f, -20.0, 40.0, xtol=1e-4))


# --- one block / one slot ---------------------------------------------------------------------

def _encode(alloc: Allocation, rng: np.random.Generator):
    payload = rng.integers(0, 2, (1, alloc.tb.a), dtype=np.uint8)
    scrambling = scrambling_sequence(alloc.g)
    return payload, scrambling, dlsch_encode(alloc.tb, payload, alloc.g, alloc.mcs.qm)[0] ^ scrambling


def _decode(alloc: Allocation, llr, payload, scrambling, decoder: dict) -> tuple[bool, bool]:
    """(the payload arrived, a wrong payload passed the CRCs)."""
    res = dlsch_decode(alloc.tb, (llr * (1.0 - 2.0 * scrambling))[None], alloc.mcs.qm, **decoder)
    right = bool(np.array_equal(res.bits, payload))
    return bool(res.ok[0]) and right, bool(res.ok[0]) and not right


def awgn_trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    alloc, n0 = allocate(params, params["mcs"]), float(esn0_db_to_n0(snr_db))
    payload, scrambling, coded = _encode(alloc, rng)
    y = awgn(modulate(coded, alloc.mcs.modulation), n0, rng)
    good, undetected = _decode(alloc, demodulate(y, alloc.mcs.modulation, n0, "logmap"), payload, scrambling, params["decoder"])
    return {"blocks": 1, "block_errors": int(not good), "bits": alloc.tb.a, "bit_errors": 0, "undetected": int(undetected)}


def fading_trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    """One channel realisation for every MCS in ``params["mcs"]``. ``params["table"]``: (snr50, width) per MCS, all of them."""
    n0, target = float(esn0_db_to_n0(snr_db)), float(params["bler_target"])
    table = {i: Waterfall(*w) for i, w in params["table"].items()}
    modulation = {i: mcs(i, int(params.get("mcs_table", 1))).modulation for i in table}
    efficiency = {i: float(e) for i, e in params["efficiency"].items()}
    channel_seed = int(rng.integers(2**63))
    out = {"blocks": 1, "block_errors": 0, "bits": 0, "bit_errors": 0, "undetected": 0}
    delivered, eff = {name: {} for name in RECEIVERS}, {}

    def send(i: int) -> None:
        if eff and eff[KNOWN][modulation[i]] < table[i].snr50_db - float(params["hopeless_db"]):
            for name in RECEIVERS:
                delivered[name][i] = False
            return
        alloc = allocate(params, i)
        payload, scrambling, coded = _encode(alloc, rng)
        link = transmit_slot({**params, "modulation": alloc.mcs.modulation}, n0, np.random.default_rng(channel_seed), coded)
        for name, receiver in RECEIVERS.items():
            h = estimate_channel(link, receiver, n0)
            if name not in eff:                                  # the same channel, DM-RS and noise for every MCS
                snr = np.abs(extract_data(h, link["carrier"], link["pdsch"])) ** 2 / n0
                eff[name] = {m: effective_snr_db(snr, m) for m in set(modulation.values())}
                if name == KNOWN:
                    out["capacity"] = float(np.mean(np.log2(1.0 + snr)))
            delivered[name][i], undetected = _decode(alloc, soft_bits(link, h, n0, "zf", "logmap"), payload, scrambling, params["decoder"])
            out["undetected"] += int(undetected)

    for i in params["mcs"]:
        send(i)
        out.update({f"errors|{name}|{i}": int(not delivered[name][i]) for name in RECEIVERS})
    for name in RECEIVERS:
        out[f"hindsight|{name}"] = max(efficiency[i] * delivered[name][i] for i in params["mcs"])
        for label in POLICIES:
            predicted = predict_bler(eff[name], table, modulation, 0.0 if label == PLAIN else float(params["margin_db"]))
            pick = choose({i: predicted[i] for i in (params["mcs"] if label == CHOSEN else table)}, efficiency, target)
            if pick not in delivered[name]:
                send(pick)
            out[f"throughput|{label}|{name}"] = efficiency[pick] * delivered[name][pick]
            out[f"lost|{label}|{name}"] = int(not delivered[name][pick])
    out.update({f"predicted|{i}": p for i, p in predict_bler(eff[KNOWN], table, modulation).items()})
    for shift in SHIFTS_DB:
        p = predict_bler(eff[KNOWN], table, modulation, shift)
        out.update({f"shifted|{shift:g}|{i}": p[i] for i in params["mcs"]})
    return out


def draw_capacities(params: dict, snr_db, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, SNRs) capacity in bits per RE of ``n`` independent channels, for Gaussian signals of equal power on every RE."""
    carrier, pdsch = make_link({**params, "modulation": "QPSK"})
    first, n_prb = pdsch.prbs(carrier)
    bins = carrier.fft_bins[12 * first:12 * (first + n_prb)]
    model, snr = make_channel_model(params), db2lin(np.asarray(snr_db, dtype=float))
    out = np.empty((n, snr.size))
    for j in range(n):
        ch = TDLChannel(model, carrier.sample_rate, rng)
        h = ch.gains_at(np.zeros(1))[0] @ np.fft.fft(ch.filters, carrier.fft_size, axis=1)[:, bins]
        out[j] = np.log2(1.0 + np.abs(h)[:, None] ** 2 * snr).mean(axis=0)
    return out


# --- tables -----------------------------------------------------------------------------------

def tabulate_awgn(results, params: dict) -> tuple[list[dict], list[dict]]:
    """(one row per simulated point, the lookup table with one row per MCS)."""
    target = float(params["bler_target"])
    points = [{"mcs": r.tags["mcs"], "snr_db": r.snr_db, "blocks": r.blocks, "block_errors": r.block_errors, "bler": r.bler}
              for r in results]
    table = []
    for i in all_mcs(params):
        own, a = [p for p in points if p["mcs"] == i], allocate(params, i)
        w = fit_waterfall(*([p[k] for p in own] for k in ("snr_db", "block_errors", "blocks")))
        at = w.snr_at(target)
        table.append({"mcs": i, "modulation": a.mcs.modulation, "rate_x1024": a.mcs.rate_x1024, "tbs": a.tb.a, "code_blocks": a.tb.seg.c,
                      "efficiency": a.efficiency, "snr50_db": w.snr50_db, "width_db": w.width_db, "snr_at_target_db": at,
                      "gap_to_block_limit_db": at - reference_snr_db(a, target),
                      "gap_to_shannon_db": at - float(lin2db(2.0**a.efficiency - 1.0))})
    return points, table


def tabulate_fading(results, params: dict, capacities: np.ndarray, snr_grid, efficiency: dict[int, float]):
    """(BLER rows per SNR and MCS, throughput rows per SNR)."""
    bler, thr, target = [], [], float(params["bler_target"])
    for r in results:
        n = r.blocks
        for i in all_mcs(params):
            row = {"snr_db": r.snr_db, "mcs": i, "slots": n, "bler_predicted": r.extra[f"predicted|{i}"] / n}
            if i in params["mcs"]:
                for name in RECEIVERS:
                    e = int(r.extra[f"errors|{name}|{i}"])
                    row.update({f"block_errors, {name}": e, f"bler, {name}": e / n})
                row.update({f"predicted, table moved {s:g} dB": r.extra[f"shifted|{s:g}|{i}"] / n for s in SHIFTS_DB})
            bler.append(row)
        own = [b for b in bler if b["snr_db"] == r.snr_db]
        row = {"snr_db": r.snr_db, "slots": n}
        for name in RECEIVERS:
            fixed = {b["mcs"]: efficiency[b["mcs"]] * (1.0 - b[f"bler, {name}"]) for b in own if b["mcs"] in params["mcs"]}
            lost = {b["mcs"]: b[f"bler, {name}"] for b in own if b["mcs"] in params["mcs"]}
            best = max(fixed, key=fixed.__getitem__)
            row.update({f"best fixed, {name}": fixed[best], f"its mcs, {name}": best, f"its bler, {name}": lost[best],
                        f"fixed at target, {name}": max([fixed[i] for i in fixed if lost[i] <= target], default=0.0),
                        f"hindsight, {name}": r.extra[f"hindsight|{name}"] / n})
            for label in POLICIES:
                row.update({f"per slot, {label}, {name}": r.extra[f"throughput|{label}|{name}"] / n,
                            f"bler per slot, {label}, {name}": r.extra[f"lost|{label}|{name}"] / n})
        fixed_all = {b["mcs"]: efficiency[b["mcs"]] * (1.0 - b["bler_predicted"]) for b in own}
        limit, rate = fixed_rate_throughput(capacities[:, list(snr_grid).index(r.snr_db)])
        row.update({"best fixed, all MCS, predicted": max(fixed_all.values()),
                    "capacity of these slots": r.extra["capacity"] / n, "ergodic capacity": float(ergodic_capacity_rayleigh(r.snr_db)),
                    "fixed-rate limit": limit, "fixed-rate limit, outage": float(np.mean(capacities[:, list(snr_grid).index(r.snr_db)] < rate))})
        thr.append(row)
    return bler, thr


def snr_for(throughput: float, snr_db, curve) -> float:
    """SNR at which a throughput curve first reaches ``throughput``; linear between the points, NaN outside them."""
    x, t = np.asarray(snr_db, dtype=float), np.maximum.accumulate(np.asarray(curve, dtype=float))
    above = np.flatnonzero(t >= throughput)
    if above.size == 0 or above[0] == 0:
        return float("nan")
    k = above[0]
    return float(x[k - 1] + (x[k] - x[k - 1]) * (throughput - t[k - 1]) / (t[k] - t[k - 1]))


def table_offset(rows: list[dict]) -> float:
    """dB by which the AWGN table must be moved so that it predicts as many lost blocks as one MCS lost over fading, channel known."""
    lost = sum(b[f"block_errors, {KNOWN}"] for b in rows)
    return float(np.interp(lost, [sum(b[f"predicted, table moved {s:g} dB"] * b["slots"] for b in rows) for s in SHIFTS_DB], SHIFTS_DB))


def awgn_envelope(snr_db, table: list[dict], indices=None) -> np.ndarray:
    """Throughput of the best MCS at each SNR in AWGN."""
    rows = [r for r in table if indices is None or r["mcs"] in indices]
    return np.max([r["efficiency"] * (1.0 - Waterfall(r["snr50_db"], r["width_db"]).bler(snr_db)) for r in rows], axis=0)


SHANNON = {"ergodic": "ergodic capacity", "fixed rate": "fixed-rate limit"}
CURVES = (*(f"per slot, {label}, {name}" for label in (EVERY, CHOSEN, PLAIN) for name in RECEIVERS), *(f"best fixed, {name}" for name in RECEIVERS),
          *(f"fixed at target, {name}" for name in RECEIVERS), "best fixed, all MCS, predicted")


def summarize(table, bler, thr, undetected: int, params: dict) -> dict:
    target, min_err = float(params["bler_target"]), float(params["min_errors_for_check"])
    tol, rnd = float(params["throughput_tolerance"]), lambda x, n=2: round(float(x), n) if np.isfinite(x) else None
    indices = list(params["mcs"])
    at, predicted = {name: {} for name in RECEIVERS}, {}
    for i in indices:
        own = [b for b in bler if b["mcs"] == i]
        for name in RECEIVERS:
            at[name][i] = snr_at([(b["snr_db"], b[f"bler, {name}"], b[f"block_errors, {name}"]) for b in own], target, min_err)
        predicted[i] = snr_at([(b["snr_db"], b["bler_predicted"], np.inf) for b in own], target)
    thresholds = np.array([[at[name][i] for i in indices] for name in RECEIVERS])
    complete = bool(np.all(np.isfinite(thresholds)) and np.all(np.diff(thresholds, axis=1) > 0))
    offsets = {i: table_offset([b for b in bler if b["mcs"] == i]) for i in indices}
    prediction_ok = all(abs(d) <= float(params["prediction_tolerance_db"]) for d in offsets.values())

    gaps = [r["gap_to_block_limit_db"] for r in table]
    awgn_ok = bool(min(gaps) >= 0 and max(gaps) <= float(params["max_awgn_gap_db"]))
    fine = np.arange(-12.0, 35.0, 0.01)
    levels = np.arange(*params["gap_range"], 0.1)
    shannon = lin2db(2.0**levels - 1.0)
    awgn = {}
    for label, idx in ((EVERY, None), (CHOSEN, indices)):
        g = np.array([snr_for(t, fine, awgn_envelope(fine, table, idx)) for t in levels]) - shannon
        awgn[label] = {"mean_gap_db": rnd(np.mean(g)), "min_gap_db": rnd(np.min(g)), "max_gap_db": rnd(np.max(g))}

    x = [r["snr_db"] for r in thr]
    col = lambda k: np.array([r[k] for r in thr])  # noqa: E731
    need = {k: np.array([snr_for(t, x, col(k)) for t in levels]) for k in (*SHANNON.values(), *CURVES)}
    gap = {k: {"to_ergodic_capacity_db": rnd(np.nanmean(need[k] - need[SHANNON["ergodic"]])),
               "range_db": [rnd(f(need[k] - need[SHANNON["ergodic"]])) for f in (np.nanmin, np.nanmax)]} for k in CURVES}
    for k in CURVES:
        if "fixed" in k:
            gap[k]["to_fixed_rate_limit_db"] = rnd(np.nanmean(need[k] - need[SHANNON["fixed rate"]]))
    gap["fixed-rate limit"] = {"to_ergodic_capacity_db": rnd(np.nanmean(need[SHANNON["fixed rate"]] - need[SHANNON["ergodic"]]))}
    steps = {f"{t:g}": {k: rnd(snr_for(t, x, col(k))) for k in (*SHANNON.values(), *CURVES)} for t in params["report_levels"]}

    bounded = all(np.all(col(f"per slot, {label}, {n}") <= col("capacity of these slots") + tol)
                  and np.all(col(f"best fixed, {n}") <= col("fixed-rate limit") + tol) for n in RECEIVERS for label in (CHOSEN, EVERY))
    helps = all(np.all(col(f"per slot, {label}, {n}") >= col(f"best fixed, {n}") - tol) for n in RECEIVERS for label in (CHOSEN, EVERY))
    used = [r for r in thr if r[f"best fixed, {LMMSE}"] >= params["gap_range"][0]
            and r[f"its mcs, {LMMSE}"] != indices[-1]]
    passed = bool(complete and prediction_ok and awgn_ok and bounded and helps and undetected <= int(params["max_undetected"]))
    return {"bler_target": target, "chosen_mcs": indices, "throughput_range_bits_per_re": list(params["gap_range"]),
            "awgn": {"envelope_to_shannon": awgn, "mcs_to_block_limit_db": [rnd(min(gaps)), rnd(max(gaps))]},
            "snr_at_target_db": {str(i): {"AWGN": rnd(next(r["snr_at_target_db"] for r in table if r["mcs"] == i)),
                                          **{n: rnd(at[n][i]) for n in RECEIVERS}, "predicted": rnd(predicted[i])} for i in indices},
            "table_offset_db": {str(i): rnd(d) for i, d in offsets.items()}, "margin_db": float(params["margin_db"]),
            "mean_gaps": gap, "snr_needed_db": steps,
            "bler_of_best_fixed_mcs": [rnd(f([r[f"its bler, {LMMSE}"] for r in used]), 3) for f in (min, np.median, max)] if used else None,
            "bler_of_choice_per_slot": {f"{label}, {n}": rnd(np.mean([r[f"bler per slot, {label}, {n}"] for r in used]), 3)
                                        for label in POLICIES for n in RECEIVERS} if used else None,
            "undetected": undetected, "every_mcs_has_a_curve": complete, "table_predicts_fading": bool(prediction_ok),
            "awgn_gap_within_limits": awgn_ok, "below_shannon": bool(bounded), "choice_per_slot_helps": bool(helps), "passed": passed}


# --- figures ----------------------------------------------------------------------------------

def _title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=10, color=INK)


def _channel_name(params: dict) -> str:
    c = params["channel"]
    return f"{c.get('profile', 'TDL-C')} {c['delay_spread_ns']:g} ns, {c['max_doppler_hz']:g} Hz Doppler"


def _modulations(params: dict) -> str:
    """"MCS 0-9 QPSK, ..." for the figure."""
    first: dict[str, list[int]] = {}
    for i in all_mcs(params):
        first.setdefault(mcs(i, int(params.get("mcs_table", 1))).modulation, []).append(i)
    return ", ".join(f"{v[0]}–{v[-1]} {k}" for k, v in first.items())


def plot_bler(points, table, bler, params: dict, path):
    """Left: the AWGN table. Right: the chosen MCS over fading, with the prediction made from that table."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    target, indices, floor = float(params["bler_target"]), list(params["mcs"]), 3e-3
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=150, sharey=True)
    _axes(a1, "SNR per resource element (dB)", "Transport block error rate")
    _axes(a2, "Average SNR per resource element (dB)", "")
    for r in sorted(table, key=lambda r: r["mcs"] in indices):
        i, w = r["mcs"], Waterfall(r["snr50_db"], r["width_db"])
        color = series_color(indices.index(i)) if i in indices else "#c2c2c2"
        x = np.linspace(w.snr_at(0.999), w.snr_at(floor / 2), 80)
        a1.plot(x, w.bler(x), color=color, linewidth=1.5 if i in indices else 0.9, zorder=3 if i in indices else 2)
        if i in indices:
            pts = [(p["snr_db"], p["bler"]) for p in points if p["mcs"] == i and p["bler"] > 0]
            a1.plot(*zip(*pts), color=color, linestyle="none", marker="o", markersize=5, markerfacecolor="white", markeredgewidth=1.3, zorder=4)
            a1.annotate(str(i), (w.snr_at(floor), floor), xytext=(3, 6), textcoords="offset points", fontsize=8, color=INK)
    _title(a1, f"AWGN, the lookup table: {len(table)} MCS, points simulated, lines fitted")

    for j, i in enumerate(indices):
        own = sorted((b for b in bler if b["mcs"] == i), key=lambda b: b["snr_db"])
        pts = [(b["snr_db"], b[f"bler, {LMMSE}"]) for b in own if b[f"bler, {LMMSE}"] > 0]
        a2.plot([b["snr_db"] for b in own], [max(b["bler_predicted"], 1e-9) for b in own], color=series_color(j), linewidth=1.3, linestyle="--")
        a2.plot(*zip(*pts), color=series_color(j), linewidth=1.2, marker=_MARKERS[j % len(_MARKERS)], markersize=5,
                markerfacecolor="white", markeredgewidth=1.3, label=f"MCS {i}: {mcs(i).modulation}, R = {mcs(i).rate:.2f}")
    handles, labels = a2.get_legend_handles_labels()
    key = [Line2D([], [], color="#c2c2c2", linewidth=0.9, label="left: the other MCS"),
           Line2D([], [], color=INK_2, linewidth=1.3, linestyle="--", label="right: predicted from the\nAWGN table, channel known")]
    a2.legend(handles + key, labels + [k.get_label() for k in key], loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8, labelcolor=INK_2)
    _title(a2, f"{_channel_name(params)}, channel estimated (LMMSE)")
    for a in (a1, a2):
        a.axhline(target, color=INK_2, linewidth=0.8, alpha=0.6)
    a1.set_ylim(floor, 1.1)
    fig.suptitle(f"Block error rate of the MCS of 38.214 Table 1 on {make_link({**params, 'modulation': 'QPSK'})[0].n_rb} RB "
                 f"(MCS {_modulations(params)})", x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, path)


def plot_throughput(table, thr, params: dict, efficiency: dict[int, float], bler, path):
    import matplotlib.pyplot as plt

    indices, grey = list(params["mcs"]), "#c2c2c2"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=150, sharey=True)
    _axes(a1, "SNR per resource element (dB)", "Throughput (bits per data resource element)", logy=False)
    _axes(a2, "Average SNR per resource element (dB)", "", logy=False)
    x = np.arange(-8.0, 26.0, 0.02)
    a1.plot(x, np.log2(1 + db2lin(x)), color=INK, linewidth=1.6, label="Shannon limit, log2(1 + SNR)")
    a1.plot(x, awgn_envelope(x, table), color=series_color(0), linewidth=1.8, label=f"best of all {len(table)} MCS")
    a1.plot(x, awgn_envelope(x, table, indices), color=series_color(1), linewidth=1.8, label=f"best of MCS {', '.join(map(str, indices))}")
    _title(a1, "AWGN, from the lookup table")

    x = [r["snr_db"] for r in thr]
    for k, i in enumerate(indices):
        own = sorted((b for b in bler if b["mcs"] == i), key=lambda b: b["snr_db"])
        a2.plot([b["snr_db"] for b in own], [efficiency[i] * (1 - b[f"bler, {LMMSE}"]) for b in own], color=grey, linewidth=1.1,
                label="each MCS on its own" if k == 0 else None)
        a2.annotate(f"MCS {i}", (x[-1], efficiency[i]), xytext=(0, -9), textcoords="offset points", ha="right", va="top", fontsize=8, color=INK_2)
    col = lambda k: [r[k] for r in thr]  # noqa: E731
    a2.plot(x, col("ergodic capacity"), color=INK, linewidth=1.6, label="Shannon limit, rate follows the channel (ergodic)")
    a2.plot(x, col("fixed-rate limit"), color=INK, linewidth=1.4, linestyle="--", label="Shannon limit, one rate per average SNR (outage)")
    style = dict(linewidth=1.6, markersize=4.5, markerfacecolor="white", markeredgewidth=1.2)
    a2.plot(x, col(f"per slot, {EVERY}, {LMMSE}"), color=series_color(0), marker="o", label=f"MCS chosen for every slot, all {len(table)} MCS", **style)
    a2.plot(x, col(f"per slot, {CHOSEN}, {LMMSE}"), color=series_color(2), marker="D", label=f"MCS chosen for every slot, these {len(indices)} MCS", **style)
    a2.plot(x, col(f"best fixed, {LMMSE}"), color=series_color(1), marker="s", label=f"envelope: best of these {len(indices)} for the average SNR", **style)
    _title(a2, f"{_channel_name(params)}, channel estimated (LMMSE)")
    a1.set_xlim(-8, 26)
    a2.set_xlim(x[0], x[-1])
    a1.set_ylim(0, 7.5)
    for a in (a1, a2):
        a.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
    fig.suptitle("Throughput with the best MCS at every SNR against the Shannon limit, one layer", x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, path)


# --- run --------------------------------------------------------------------------------------

def awgn_points(params: dict) -> list[tuple[dict, float, dict]]:
    """SNRs around the waterfall of every MCS: its finite-blocklength limit plus the configured offsets."""
    base = {k: v for k, v in params.items() if k != "mcs"}
    return [({**base, "mcs": i}, reference_snr_db(allocate(params, i), float(params["bler_target"])) + float(d), {"mcs": i})
            for i in all_mcs(params) for d in params["awgn_offsets_db"]]


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params, seed = cfg["params"], int(cfg.get("seed", 0))
    scale = 0.1 if quick else 1.0
    stop = StopRule(**{**cfg["stop_awgn"], "count": "block"}).scaled(scale)
    points = awgn_points(params)
    log(f"AWGN table: {len(points)} points, stop rule {stop}, workers={workers}")
    results = run_sweep(awgn_trial, points, stop, seed=seed, workers=workers)
    undetected = sum(r.extra["undetected"] for r in results)
    awgn_rows, table = tabulate_awgn(results, params)
    write_csv(awgn_rows, outdir / "awgn.csv")
    write_csv(table, outdir / "mcs_table.csv")
    for r in table:
        log(f"  MCS {r['mcs']:2d}  {r['modulation']:>5s}  R = {r['rate_x1024'] / 1024:.3f}  TBS = {r['tbs']:5d}  BLER target at "
            f"{r['snr_at_target_db']:6.2f} dB, {r['gap_to_block_limit_db']:.2f} dB from the limit for this block")

    efficiency = {r["mcs"]: r["efficiency"] for r in table}
    slots = max(4, int(round(float(params["slots"]) * scale)))
    stop = StopRule(target_errors=1, max_trials=slots, min_trials=slots, count="block")
    p = {**params, "table": {r["mcs"]: (r["snr50_db"], r["width_db"]) for r in table}, "efficiency": efficiency}
    grid = [float(x) for x in np.arange(*params["snr_range_db"], float(params["snr_step_db"]))]
    log(f"fading: {len(grid)} SNRs, {slots} slots each, MCS {params['mcs']}")

    def progress(r):
        log(f"  SNR={r.snr_db:5.1f} dB  throughput per slot choice={r.extra[f'throughput|{EVERY}|{LMMSE}'] / r.blocks:.3f}  BLER "
            + "  ".join(f"{r.extra[f'errors|{LMMSE}|{i}'] / r.blocks:.3f}" for i in params["mcs"]) + f"  ({r.elapsed_s:.0f}s)")

    results = run_sweep(fading_trial, [(p, x, {}) for x in grid], stop, seed=seed + 1, workers=workers, progress=progress)
    undetected += sum(r.extra["undetected"] for r in results)
    capacities = draw_capacities(params, grid, int(params["capacity_draws"]), np.random.default_rng(seed + 2))
    bler, thr = tabulate_fading(results, params, capacities, grid, efficiency)
    write_csv(bler, outdir / "bler.csv")
    write_csv(thr, outdir / "throughput.csv")
    plot_bler(awgn_rows, table, bler, params, outdir / "bler_mcs.png")
    plot_throughput(table, thr, params, efficiency, bler, outdir / "throughput_envelope.png")
    return summarize(table, bler, thr, int(undetected), params)
