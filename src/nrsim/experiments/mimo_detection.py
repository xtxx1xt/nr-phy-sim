"""Spatial multiplexing over CP-OFDM and TDL fading: ZF and MMSE detection, antenna correlation, soft output.

One trial is one slot: a code word of random bits is mapped to Nt layers (38.211 Section 7.3.1.3), layer l goes to
transmit antenna l (no precoding) with 1/Nt of the power, and every resource element carries

    y = H x / sqrt(Nt) + w,       E|H_rt|^2 = 1,  so SNR = 1 / N0 is the average SNR per receive antenna.

The receiver knows H (ideal CSI) and detects each RE on its own. All correlation levels see the same bits, noise and
underlying independent fading processes, and both detectors the same received slots.

Error rates (``antennas`` in the config) and what they are compared with
  * the errors expected for the channels drawn: AWGN bit error rate at each stream's SINR, summed over the slot. For ZF
    this is exact (the output noise is Gaussian), so it checks the link tightly; for MMSE it treats the residual
    interference as Gaussian noise.
  * the average over 10^5 independent channel matrices with the same correlation (the lines in the figure). For ZF
    without correlation and Nr = Nt there is a closed form: every stream sees |Q_k h_k|^2, one squared Rayleigh
    variable, so ZF performs like a single Rayleigh link at SNR / Nt, whatever Nt is (tested).

Soft output (``llr`` in the config). An LLR is a statement about its own reliability: among bits with |LLR| = L the
fraction 1 / (1 + e^L) must be wrong. That is measured per bin of |LLR|. A single number for the same property is
the rate a bitwise decoder can extract from the LLRs as they are,

    I = 1 - E[log2(1 + exp(-(1 - 2b) LLR))]   bit per coded bit,

which any mis-scaling lowers. Two deliberate mistakes are carried along: MMSE symbols demapped without removing the
bias, and MMSE symbols demapped with one average noise variance per slot instead of one per stream and RE.

Acceptance: ZF agrees with the expected errors within ``link_tolerance_db``; MMSE never makes more errors than ZF;
errors never fall (by more than 1 %) when the correlation rises; the LLRs are calibrated within
``calibration_tolerance`` (relative; looser for MMSE, whose residual interference is not Gaussian); and both mistakes
extract a lower rate than the correct MMSE LLRs.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import expit

from .. import ofdm
from ..channel import CORRELATION_LEVELS, MimoTDLChannel, awgn, matrix_sqrt, spatial_correlation
from ..modulation import bits_per_symbol, demodulate, hard_decision, modulate
from ..nr import extract_data, layer_demap, layer_map, map_to_grid, n_data_re
from ..plotting import INK, INK_2, save, series_color
from ..receiver import MIMO_DETECTORS, mimo_mmse_biased, mimo_sinr
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import _ber_qam_awgn_lin, ber_qam_rayleigh, ebn0_for_ber
from ..utils import esn0_db_to_n0, lin2db
from .ldpc_awgn import _axes
from .ofdm_awgn import make_link
from .ofdm_fading import make_channel_model

DETECTORS = ("zf", "mmse")
DETECTOR_NAMES = {"zf": "ZF", "mmse": "MMSE"}
LLR_VARIANTS = ("ZF", "MMSE", "MMSE, bias not removed", "MMSE, one noise level per slot")
CAL_BINS = 10                       # |LLR| in [0, 1), [1, 2), ... [9, 10)


def transmit_mimo_slot(params: dict, n0: float, rng: np.random.Generator, n_tx: int, n_rx: int,
                       correlation: str = "low", bits: np.ndarray | None = None) -> dict:
    """One PDSCH slot with one layer per transmit antenna (DM-RS port 1000 + l on layer l) through a fresh channel.

    Returns what the detector works on, for the data REs in mapping order: y (S, Nr), H (S, Nr, Nt) with the power
    split 1 / sqrt(Nt) included, and the bits sent. Random bits unless ``bits`` are given.
    """
    carrier, pdsch = make_link(params)
    m = bits_per_symbol(pdsch.modulation)
    slot = int(rng.integers(carrier.slots_per_frame))
    if bits is None:
        bits = rng.integers(0, 2, n_data_re(carrier, pdsch) * m * n_tx, dtype=np.int8)
    layers = layer_map(modulate(bits, pdsch.modulation), n_tx)
    grids = np.stack([map_to_grid(d, carrier, replace(pdsch, port=1000 + l), slot) for l, d in enumerate(layers)])

    channel = MimoTDLChannel(make_channel_model(params), carrier.sample_rate, rng, n_rx, n_tx,
                             spatial_correlation(correlation, n_tx, n_rx))
    rx, gains = channel(ofdm.modulate(grids, carrier, slot) / np.sqrt(n_tx), t0=float(rng.uniform(0.0, 1.0)))
    Y = ofdm.demodulate(awgn(rx, n0, rng), carrier, slot)
    H = channel.frequency_response(gains, carrier, slot) / np.sqrt(n_tx)                 # (n_sc, 14, Nr, Nt)
    return {"carrier": carrier, "pdsch": pdsch, "slot": slot, "bits": bits, "m": m,
            "y": extract_data(Y, carrier, pdsch).T,
            "H": np.moveaxis(extract_data(np.moveaxis(H, (0, 1), (2, 3)), carrier, pdsch), -1, 0)}


def mimo_soft_bits(link: dict, n0: float, detector: str, method: str = "maxlog") -> np.ndarray:
    """Detect every RE and demap: one LLR per bit, in code word order."""
    x_hat, n0_eff = MIMO_DETECTORS[detector](link["y"], link["H"], n0)
    return demodulate(layer_demap(x_hat.T), link["pdsch"].modulation, layer_demap(n0_eff.T), method)


def llr_variants(link: dict, n0: float) -> dict[str, np.ndarray]:
    """Log-MAP LLRs of the correct receivers and of the two deliberate mistakes."""
    name = link["pdsch"].modulation
    demap = lambda x, v: demodulate(layer_demap(x.T), name, layer_demap(v.T), "logmap")  # noqa: E731
    z, beta = mimo_mmse_biased(link["y"], link["H"], n0)
    v = (1.0 - beta) / beta
    return dict(zip(LLR_VARIANTS, (mimo_soft_bits(link, n0, "zf", "logmap"), demap(z / beta, v),
                                   demap(z, 1.0 - beta), demap(z / beta, np.full_like(v, v.mean())))))


def trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    n0, (n_tx, n_rx) = float(esn0_db_to_n0(snr_db)), params["antennas"]
    seed = int(rng.integers(2**63))                       # the same randomness for every correlation level
    out = {"blocks": 1, "block_errors": 0, "bit_errors": 0}
    for level in params["correlations"]:
        link = transmit_mimo_slot(params, n0, np.random.default_rng(seed), n_tx, n_rx, level)
        out["bits"], sent = link["bits"].size, link["bits"]
        if params["kind"] == "llr":
            for name, llr in llr_variants(link, n0).items():
                wrong = hard_decision(llr) != sent
                size = np.abs(llr)
                out[f"info|{name}"] = float(np.sum(1.0 - np.logaddexp(0.0, np.where(wrong, size, -size)) / np.log(2)))
                b = np.minimum(size, CAL_BINS).astype(int)
                for key, weight in (("n", None), ("wrong", wrong), ("expected", expit(-size))):
                    for i, c in enumerate(np.bincount(b, weight, CAL_BINS + 1)[:CAL_BINS]):
                        out[f"{key}|{name}|{i}"] = float(c)
            continue
        for det in DETECTORS:
            errors = int(np.count_nonzero(hard_decision(mimo_soft_bits(link, n0, det)) != sent))
            sinr = mimo_sinr(link["H"], n0, det)
            out[f"errors|{level}|{det}"] = errors
            out[f"expected|{level}|{det}"] = link["m"] * float(np.sum(_ber_qam_awgn_lin(sinr / link["m"],
                                                                                        params["modulation"])))
    return out


def ensemble_ber(level: str, n_tx: int, n_rx: int, snr_db, modulation: str, detector: str, n_draws: int = 100_000,
                 seed: int = 0) -> np.ndarray:
    """BER averaged over independent channel matrices with R_spat (MMSE: residual interference as Gaussian noise)."""
    rng, n = np.random.default_rng(seed), n_tx * n_rx
    white = (rng.standard_normal((n_draws, n)) + 1j * rng.standard_normal((n_draws, n))) / np.sqrt(2.0)
    H = (white @ matrix_sqrt(spatial_correlation(level, n_tx, n_rx)).T).reshape(-1, n_tx, n_rx).swapaxes(1, 2)
    m = bits_per_symbol(modulation)
    return np.array([np.mean(_ber_qam_awgn_lin(np.maximum(mimo_sinr(H / np.sqrt(n_tx), float(esn0_db_to_n0(x)),
                                                                    detector), 0.0) / m, modulation))
                     for x in np.atleast_1d(snr_db)])


# --- tables and checks ------------------------------------------------------------------------

def tabulate_ber(results, params: dict) -> list[dict]:
    rows, m = [], bits_per_symbol(params["modulation"])
    for r in results:
        n_tx, n_rx = r.tags["antennas"]
        for level in params["correlations"]:
            for det in DETECTORS:
                e, x = r.extra[f"errors|{level}|{det}"], r.extra[f"expected|{level}|{det}"]
                row = {"antennas": f"{n_tx}x{n_rx}", "correlation": level, "detector": det, "snr_db": r.snr_db,
                       "slots": r.trials, "bit_errors": int(e), "ber": e / r.bits, "ber_expected": x / r.bits}
                if level == "low" and det == "zf" and n_tx == n_rx:
                    row["ber_closed_form"] = float(ber_qam_rayleigh(r.snr_db - lin2db(n_tx * m), params["modulation"]))
                rows.append(row)
    return rows


def tabulate_llr(results) -> tuple[list[dict], list[dict]]:
    rates, cal = [], []
    for r in results:
        for name in LLR_VARIANTS:
            rates.append({"receiver": name, "snr_db": r.snr_db, "slots": r.trials,
                          "bit_per_coded_bit": r.extra[f"info|{name}"] / r.bits})
            for i in range(CAL_BINS):
                n = r.extra[f"n|{name}|{i}"]
                if n:
                    cal.append({"receiver": name, "snr_db": r.snr_db, "llr_from": i, "llr_to": i + 1, "bits": int(n),
                                "bit_errors": int(r.extra[f"wrong|{name}|{i}"]),
                                "error_rate": r.extra[f"wrong|{name}|{i}"] / n,
                                "error_rate_claimed": r.extra[f"expected|{name}|{i}"] / n})
    return rates, cal


def snr_at_ber(rows, antennas: str, level: str, det: str, target: float) -> float:
    """SNR where the simulated BER crosses ``target`` (log-linear interpolation); NaN if it does not."""
    pts = sorted((r["snr_db"], r["ber"]) for r in rows
                 if (r["antennas"], r["correlation"], r["detector"]) == (antennas, level, det) and r["ber"] > 0)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 >= target > y1:
            return float(x0 + (x1 - x0) * np.log(y0 / target) / np.log(y0 / y1))
    return float("nan")


def summarize(rows, rates, cal, params: dict) -> dict:
    mod = params["modulation"]
    min_err, min_cal = int(params["min_errors_for_check"]), int(params["min_errors_calibration"])
    tol, cal_tol = float(params["link_tolerance_db"]), params["calibration_tolerance"]
    levels = params["correlations"]
    at = {(r["antennas"], r["correlation"], r["detector"], r["snr_db"]): r for r in rows}

    worst = {}
    for det in DETECTORS:                       # horizontal distance on the Rayleigh curve; near 0.5 it means nothing
        gaps = [(ebn0_for_ber(r["ber_expected"], mod, ber_qam_rayleigh) - ebn0_for_ber(r["ber"], mod, ber_qam_rayleigh),
                 f"{r['antennas']} {r['correlation']} @ {r['snr_db']:g} dB")
                for r in rows
                if r["detector"] == det and r["bit_errors"] >= min_err and max(r["ber"], r["ber_expected"]) < 0.25]
        worst[det] = max(gaps, key=lambda g: abs(g[0]), default=(float("inf"), None))
    mmse_ok = all(r["bit_errors"] <= at[(*k[:2], "zf", k[3])]["bit_errors"] for k, r in at.items() if k[2] == "mmse")
    order_ok, closest = True, None
    for (ant, level, det, snr), r in at.items():
        i = levels.index(level)
        if i and r["bit_errors"] >= min_err:
            ratio = r["bit_errors"] / max(at[(ant, levels[i - 1], det, snr)]["bit_errors"], 1)
            order_ok &= ratio >= 0.99
            if closest is None or ratio < closest[0]:
                closest = (ratio, f"{ant} {DETECTOR_NAMES[det]}, {levels[i - 1]} to {level} @ {snr:g} dB")

    cal_worst = {n: max((abs(c["error_rate"] / c["error_rate_claimed"] - 1.0) for c in cal
                         if c["receiver"] == n and c["bit_errors"] >= min_cal), default=float("inf"))
                 for n in LLR_VARIANTS}
    cal_ok = all(cal_worst[DETECTOR_NAMES[d]] <= float(cal_tol[d]) for d in DETECTORS)
    info = {(r["receiver"], r["snr_db"]): r["bit_per_coded_bit"] for r in rates}
    mistakes_ok = all(info[(n, x)] < info[("MMSE", x)] for n, x in info if n in LLR_VARIANTS[2:])

    target = float(params["ber_target"])
    rnd = lambda x, n=2: round(float(x), n) if np.isfinite(x) else None  # noqa: E731
    needed = {ant: {lv: {DETECTOR_NAMES[d]: rnd(snr_at_ber(rows, ant, lv, d, target)) for d in DETECTORS}
                    for lv in levels}
              for ant in dict.fromkeys(r["antennas"] for r in rows)}
    return {"zf_worst_gap_to_expected_db": rnd(worst["zf"][0], 3), "zf_worst_point": worst["zf"][1],
            "link_tolerance_db": tol, "mmse_worst_gap_to_gaussian_model_db": rnd(worst["mmse"][0], 3),
            "mmse_worst_point": worst["mmse"][1],
            "mmse_never_worse_than_zf": bool(mmse_ok), "errors_never_fall_with_correlation": bool(order_ok),
            "smallest_error_ratio_between_levels": None if closest is None else [rnd(closest[0], 3), closest[1]],
            f"snr_db_at_ber_{target:g}": needed,
            "llr_worst_relative_calibration_error": {n: rnd(v, 3) for n, v in cal_worst.items()},
            "calibration_tolerance": cal_tol,
            "bit_per_coded_bit": {f"{x:g} dB": {n: rnd(info[(n, x)], 4) for n in LLR_VARIANTS}
                                  for x in sorted({r["snr_db"] for r in rates})},
            "scaling_mistakes_lose_rate": bool(mistakes_ok),
            "passed": bool(abs(worst["zf"][0]) <= tol and mmse_ok and order_ok and cal_ok and mistakes_ok)}


# --- figures ----------------------------------------------------------------------------------

def plot_ber(rows, params: dict, path, n_draws: int = 100_000):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, len(params["antennas"]), figsize=(5.5 * len(params["antennas"]), 4.8), dpi=150,
                             sharey=True, squeeze=False)
    look = {"zf": ("--", "s"), "mmse": ("-", "o")}
    for ax, (n_tx, n_rx) in zip(axes[0], params["antennas"]):
        _axes(ax, "SNR per receive antenna (dB)", "")
        x = np.linspace(min(params["snr_db"]), max(params["snr_db"]), 33)
        for i, level in enumerate(params["correlations"]):
            for det in DETECTORS:
                ls, marker = look[det]
                ax.plot(x, ensemble_ber(level, n_tx, n_rx, x, params["modulation"], det, n_draws), linestyle=ls,
                        color=series_color(i), linewidth=1.3)
                pts = sorted((r["snr_db"], r["ber"]) for r in rows if r["bit_errors"] > 0
                             and (r["antennas"], r["correlation"], r["detector"]) == (f"{n_tx}x{n_rx}", level, det))
                if pts:
                    ax.plot(*zip(*pts), linestyle="none", marker=marker, color=series_color(i), markersize=5,
                            markerfacecolor="white", markeredgewidth=1.3)
        ax.set_title(f"{n_tx}×{n_rx}, {n_tx} layers", loc="left", fontsize=10, color=INK)
        ax.set_ylim(2e-4, 0.6)
    axes[0][0].set_ylabel(f"Bit error rate, uncoded {params['modulation']}", color=INK_2)
    key = [Line2D([], [], color=series_color(i), linewidth=2.5,
                  label="{} correlation (α = {:g}, β = {:g})".format(lv, *CORRELATION_LEVELS[lv]))
           for i, lv in enumerate(params["correlations"])]
    key += [Line2D([], [], color=INK_2, linestyle=ls, marker=mk, markersize=5, markerfacecolor="white", linewidth=1.3,
                   label=DETECTOR_NAMES[d]) for d, (ls, mk) in look.items()]
    axes[0][0].legend(handles=key, loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    c = make_channel_model(params)
    fig.suptitle(f"Spatial multiplexing over CP-OFDM and {c.profile}, ideal CSI. Markers: simulation; lines: average "
                 "over channel matrices", x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, path)


def plot_llr(rates, cal, params: dict, path):
    import matplotlib.pyplot as plt

    spec = params["llr"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=150)
    _axes(a1, "|LLR| given by the receiver", "Fraction of these bits that are wrong")
    _axes(a2, "SNR per receive antenna (dB)", "Rate in the LLRs (bit per coded bit)", logy=False)
    x = np.linspace(0, CAL_BINS, 100)
    a1.plot(x, 1 / (1 + np.exp(x)), color=INK_2, linewidth=1.3, linestyle="--", label="correct LLR: 1 / (1 + e^|LLR|)")
    for i, name in enumerate(LLR_VARIANTS):
        style = dict(color=series_color(i), marker="os^D"[i], markersize=5, markerfacecolor="white", markeredgewidth=1.3,
                     linewidth=1.3, label=name)
        pts = [(-np.log(c["error_rate_claimed"] / (1 - c["error_rate_claimed"])), c["error_rate"]) for c in cal
               if c["receiver"] == name and c["snr_db"] == float(spec["calibration_snr_db"]) and c["bit_errors"] >= 20]
        if pts:
            a1.plot(*zip(*pts), **style)
        a2.plot(*zip(*sorted((r["snr_db"], r["bit_per_coded_bit"]) for r in rates if r["receiver"] == name)), **style)
    a1.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    a1.set_title(f"Are the LLRs honest? SNR {spec['calibration_snr_db']} dB", loc="left", fontsize=10, color=INK)
    a2.set_title("What a bitwise decoder can get out of them", loc="left", fontsize=10, color=INK)
    n_tx, n_rx = spec["antennas"]
    fig.suptitle(f"Soft output of the detectors: {n_tx}×{n_rx}, {spec['modulation']}, {spec['correlation']} correlation",
                 x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, path)


# --- run --------------------------------------------------------------------------------------

def build_points(params: dict) -> list[tuple[dict, float, dict]]:
    base = {k: v for k, v in params.items() if k not in ("antennas", "correlations", "snr_db", "llr")}
    points = [({**base, "kind": "ber", "antennas": tuple(a), "correlations": params["correlations"]}, float(x),
               {"kind": "ber", "antennas": tuple(a)}) for a in params["antennas"] for x in params["snr_db"]]
    s = params["llr"]
    if float(s["calibration_snr_db"]) not in [float(x) for x in s["snr_db"]]:
        raise ValueError("llr.calibration_snr_db must be one of llr.snr_db")
    llr = {**base, "kind": "llr", "antennas": tuple(s["antennas"]), "correlations": [s["correlation"]],
           "modulation": s["modulation"]}
    return points + [(llr, float(x), {"kind": "llr", "antennas": tuple(s["antennas"])}) for x in s["snr_db"]]


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    slots = max(2, int(params["slots"]) // (10 if quick else 1))
    stop = StopRule(target_errors=1, min_trials=slots, max_trials=slots)        # a fixed number of slots
    points = build_points(params)
    log(f"{len(points)} points of {slots} slots, workers={workers}")

    def progress(r):
        n_tx, n_rx = r.tags["antennas"]
        if r.tags["kind"] == "ber":
            what = "  ".join(f"{lv} {r.extra[f'errors|{lv}|zf'] / r.bits:.1e}/{r.extra[f'errors|{lv}|mmse'] / r.bits:.1e}"
                             for lv in params["correlations"]) + "  (BER ZF/MMSE)"
        else:
            what = "  ".join(f"{r.extra[f'info|{n}'] / r.bits:.4f}" for n in LLR_VARIANTS) + "  (bit per coded bit)"
        log(f"  {n_tx}x{n_rx}  SNR={r.snr_db:5.1f} dB  {what}  ({r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=int(cfg.get("seed", 0)), workers=workers, progress=progress)
    rows = tabulate_ber([r for r in results if r.tags["kind"] == "ber"], params)
    rates, cal = tabulate_llr([r for r in results if r.tags["kind"] == "llr"])
    write_csv(rows, outdir / "results.csv")
    write_csv(rates, outdir / "llr_rate.csv")
    write_csv(cal, outdir / "llr_calibration.csv")
    plot_ber(rows, params, outdir / "ber_mimo.png", 5_000 if quick else 100_000)
    plot_llr(rates, cal, params, outdir / "mimo_llr.png")
    return summarize(rows, rates, cal, params)
