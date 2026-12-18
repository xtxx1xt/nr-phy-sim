"""Channel estimation compared on the same slots, channel realisations and noise.

Every receiver in a scenario runs on the *same* slots, channels and noise (common random numbers),
so the differences between curves come from the algorithms alone, not from which fades each drew.

Receivers are listed by preset name (``RECEIVERS``) or as dicts ``{name, csi, ...}``; a scenario may
override the list (the LMMSE mismatch study gives each scenario its own assumptions). A receiver
with ``reference: true`` is the genie LMMSE that knows the channel's exact TDL taps, delay spread and
Doppler: an upper bound no real receiver reaches. No other estimator in its scenario should achieve
a lower MSE (beyond statistical slack), which is checked. Practical LMMSE uses a smooth prior
(exponential or flat PDP) described by one or two numbers.

Recorded per scenario and SNR (Es/N0 per RE):
  * BER of each receiver (ZF);
  * NMSE of each channel estimate over the data REs. E|H|^2 = 1 by construction, so this is the
    MSE; dividing by the power of the channels actually drawn would add the fading's sampling noise;
  * NMSE of the raw LS estimate at the pilots, whose theory is exact when noise dominates:
        NMSE_LS,pilot = N0 / |X_p|^2 = -SNR - 10 log10 |X_p|^2 dB   (-SNR - 3 dB with the 3 dB boost).
    At high Doppler, inter-carrier interference adds a floor (about -40 dB at 500 Hz, 30 kHz SCS),
    so this check uses the first scenario, which must be a slow channel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..modulation import bits_per_symbol
from ..nr import extract_data
from ..plotting import INK, INK_2, save, series_color
from ..receiver import ls_at_pilots
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..utils import esn0_db_to_n0
from .ofdm_fading import detect, estimate_channel, make_channel_model, transmit_slot

RECEIVERS = {
    "ideal CSI": {"csi": "perfect"},
    "LMMSE, genie (exact TDL taps)": {"csi": "lmmse", "prior": "true", "reference": True},
    "LMMSE, exponential PDP (DS, f_D known)": {"csi": "lmmse", "prior": "matched_exponential"},
    "LMMSE, worst-case prior (flat 2.3 us, 500 Hz)": {
        "csi": "lmmse", "prior": {"profile": "uniform", "delay_spread_ns": 2340, "max_doppler_hz": 500}},
    "LS, linear in time": {"csi": "ls", "time_interp": "linear"},
    "LS, average in time": {"csi": "ls", "time_interp": "average"},
    "LS, nearest in time": {"csi": "ls", "time_interp": "nearest"},
}


def resolve_receivers(entries) -> dict:
    """List of preset names or ``{name, ...}`` dicts -> ordered {name: spec}."""
    out = {}
    for e in entries:
        if isinstance(e, str):
            out[e] = RECEIVERS[e]
        else:
            spec = dict(e)
            out[spec.pop("name")] = spec
    return out


def _receivers(params: dict) -> dict:
    return resolve_receivers(params.get("receivers", list(RECEIVERS)))


def trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    n0 = float(esn0_db_to_n0(snr_db))
    link = transmit_slot(params, n0, rng)
    carrier, pdsch = link["carrier"], link["pdsch"]
    h_true = extract_data(link["H"], carrier, pdsch)
    out = {"bits": link["bits"].size, "blocks": 1, "n_data_re": h_true.size}

    for i, (name, rx) in enumerate(_receivers(params).items()):
        H_hat = estimate_channel(link, rx, n0)
        errors = detect(link, H_hat, n0, rx.get("equalizer", "zf"))
        if i == 0:                                   # the first receiver drives the stop rule
            out["bit_errors"] = errors
            out["block_errors"] = int(errors > 0)
        out[f"errors|{name}"] = errors
        out[f"se|{name}"] = float(np.sum(np.abs(extract_data(H_hat, carrier, pdsch) - h_true) ** 2))

    k, symbols, H_ls = ls_at_pilots(link["Y"], carrier, pdsch, link["slot"])
    out["se|LS at pilots"] = float(np.sum(np.abs(H_ls - link["H"][np.ix_(k, symbols)]) ** 2))
    out["n|LS at pilots"] = H_ls.size
    return out


def pilot_nmse_theory_db(snr_db, params: dict) -> np.ndarray:
    from ..nr import DmrsConfig
    amp2 = DmrsConfig(**(params.get("dmrs", {}) or {})).amplitude ** 2
    return -np.asarray(snr_db, dtype=float) - 10 * np.log10(amp2)


def tabulate(results, params: dict, receivers_by_scenario: dict) -> list[dict]:
    rows = []
    for r in results:
        sc = r.tags["scenario"]
        base = {"scenario": sc, "snr_db": r.snr_db, "slots": r.trials}
        for name, spec in receivers_by_scenario[sc].items():
            se = r.extra[f"se|{name}"]
            rows.append({**base, "receiver": name, "csi": spec.get("csi"),
                         "reference": bool(spec.get("reference", False)),
                         "ber": r.extra[f"errors|{name}"] / r.bits,
                         "bit_errors": int(r.extra[f"errors|{name}"]),
                         "nmse_db": 10 * np.log10(se / r.extra["n_data_re"]) if se > 0 else float("-inf")})
        rows.append({**base, "receiver": "LS at pilots", "csi": "ls", "reference": False,
                     "ber": float("nan"), "bit_errors": 0,
                     "nmse_db": 10 * np.log10(r.extra["se|LS at pilots"] / r.extra["n|LS at pilots"]),
                     "nmse_theory_db": float(pilot_nmse_theory_db(r.snr_db, params))})
    return rows


def snr_at_ber(rows, scenario, receiver, target) -> float:
    """SNR where a receiver's BER crosses ``target`` (log-linear interpolation); NaN if it never does."""
    pts = sorted((r["snr_db"], r["ber"]) for r in rows if r["scenario"] == scenario and r["receiver"] == receiver
                 and r["ber"] > 0)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 >= target > y1:
            return x0 + (np.log10(target) - np.log10(y0)) * (x1 - x0) / (np.log10(y1) - np.log10(y0))
    return float("nan")


def summarize(rows, params: dict, scenarios: list[str], receivers_by_scenario: dict) -> dict:
    tol = float(params.get("pilot_nmse_tolerance_db", 0.1))
    opt_tol = float(params.get("lmmse_optimality_tolerance_db", 0.3))
    target = float(params.get("ber_target", 1e-2))

    pilot = [r for r in rows if r["receiver"] == "LS at pilots" and r["scenario"] == scenarios[0]]
    worst_pilot = max(abs(r["nmse_db"] - r["nmse_theory_db"]) for r in pilot)

    def at(sc, snr):
        return {r["receiver"]: r for r in rows if r["scenario"] == sc and r["snr_db"] == snr}

    ideal_best, lmmse_best, worst_lmmse_margin = True, True, None
    penalties, nmse_vs_reference = {}, {}
    for sc in scenarios:
        names = list(receivers_by_scenario[sc])
        ref_ber, refs = names[0], [n for n, s in receivers_by_scenario[sc].items() if s.get("reference")]
        for snr in sorted({r["snr_db"] for r in rows if r["scenario"] == sc}):
            cur = at(sc, snr)
            ideal_best &= all(cur[ref_ber]["bit_errors"] <= 1.05 * cur[n]["bit_errors"] + 20 for n in names[1:])
            for ref in refs:
                others = [n for n in names if n != ref and receivers_by_scenario[sc][n].get("csi") != "perfect"]
                margin = min(cur[n]["nmse_db"] - cur[ref]["nmse_db"] for n in others)
                worst_lmmse_margin = margin if worst_lmmse_margin is None else min(worst_lmmse_margin, margin)
                lmmse_best &= margin >= -opt_tol
        x_ref = snr_at_ber(rows, sc, ref_ber, target)
        penalties[sc] = {}
        for n in names[1:]:
            x = snr_at_ber(rows, sc, n, target)
            penalties[sc][n] = round(x - x_ref, 2) if np.isfinite(x) else None
        if refs:
            top = max(r["snr_db"] for r in rows if r["scenario"] == sc)
            cur = at(sc, top)
            nmse_vs_reference[sc] = {n: round(cur[n]["nmse_db"] - cur[refs[0]]["nmse_db"], 2)
                                     for n in names if receivers_by_scenario[sc][n].get("csi") != "perfect"}

    # At the fastest (last) scenario and its highest SNR, tracking (linear) must beat averaging.
    tracking_ok, last = True, scenarios[-1]
    if {"LS, linear in time", "LS, average in time"} <= set(receivers_by_scenario[last]) and len(scenarios) > 1:
        cur = at(last, max(r["snr_db"] for r in rows if r["scenario"] == last))
        tracking_ok = cur["LS, linear in time"]["nmse_db"] < cur["LS, average in time"]["nmse_db"]

    return {"pilot_nmse_worst_error_db": round(worst_pilot, 3), "pilot_nmse_tolerance_db": tol,
            "pilot_nmse_checked_scenario": scenarios[0],
            "ideal_csi_never_beaten": bool(ideal_best),
            "lmmse_genie_is_best_estimator": bool(lmmse_best),
            "lmmse_worst_margin_db": None if worst_lmmse_margin is None else round(worst_lmmse_margin, 2),
            f"snr_penalty_db_at_ber_{target:g}_vs_ideal": penalties,
            "nmse_db_above_genie_lmmse_at_highest_snr": nmse_vs_reference,
            "linear_beats_average_at_high_doppler": bool(tracking_ok),
            "passed": bool(worst_pilot <= tol and ideal_best and lmmse_best and tracking_ok)}


# --- figures ----------------------------------------------------------------------------------

def _panels(n):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 4.4), dpi=150, sharey=True, squeeze=False)
    for ax in axes[0]:
        ax.grid(True, which="major", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c2c2c2")
        ax.tick_params(colors=INK_2, which="both")
    return fig, axes[0]


def _style(i, spec):
    """Colour by position in the scenario's list; the true-statistics LMMSE gets a heavier line."""
    return dict(color=series_color(i), linewidth=2.2 if spec.get("reference") else 1.4, markersize=4,
                markerfacecolor="white", markeredgewidth=1.2)


def plot_ber(rows, scenarios, receivers_by_scenario, path, modulation, title):
    fig, axes = _panels(len(scenarios))
    for ax, sc in zip(axes, scenarios):
        for i, (n, spec) in enumerate(receivers_by_scenario[sc].items()):
            pts = sorted((r["snr_db"], r["ber"]) for r in rows
                         if r["scenario"] == sc and r["receiver"] == n and r["ber"] > 0)
            if pts:
                x, y = zip(*pts)
                ax.semilogy(x, y, "-o", label=n, **_style(i, spec))
        ax.set_title(sc, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("SNR per RE, Es/N0 (dB)", color=INK_2)
        ax.set_ylim(1e-4, 0.5)
        ax.legend(frameon=False, fontsize=7, labelcolor=INK_2, loc="lower left")
    axes[0].set_ylabel(f"Bit error rate ({modulation}, ZF)", color=INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return save(fig, path)


def plot_nmse(rows, scenarios, receivers_by_scenario, path, title):
    fig, axes = _panels(len(scenarios))
    for ax, sc in zip(axes, scenarios):
        for i, (n, spec) in enumerate(receivers_by_scenario[sc].items()):
            if spec.get("csi") == "perfect":
                continue
            pts = sorted((r["snr_db"], r["nmse_db"]) for r in rows if r["scenario"] == sc and r["receiver"] == n)
            x, y = zip(*pts)
            ax.plot(x, y, "-o", label=n, **_style(i, spec))
        pts = sorted((r["snr_db"], r["nmse_db"], r["nmse_theory_db"]) for r in rows
                     if r["scenario"] == sc and r["receiver"] == "LS at pilots")
        x, y, th = zip(*pts)
        ax.plot(x, th, color=INK_2, linewidth=1.0, linestyle="--", label="LS at pilots: theory -SNR-3 dB")
        ax.plot(x, y, "x", color=INK, markersize=5, label="LS at pilots: simulated")
        ax.set_title(sc, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("SNR per RE, Es/N0 (dB)", color=INK_2)
        ax.legend(frameon=False, fontsize=7, labelcolor=INK_2, loc="lower left")
    axes[0].set_ylabel("channel estimate NMSE over data REs (dB)", color=INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return save(fig, path)


# --- run --------------------------------------------------------------------------------------

def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    stop = StopRule(**cfg.get("stop", {}))
    if quick:
        stop = stop.scaled(0.1)
    modulation = params.get("modulation", "16QAM")
    bits_per_symbol(modulation)

    points, scenarios, receivers_by_scenario = [], [], {}
    for sc in params["scenarios"]:
        p = {k: v for k, v in params.items() if k not in ("scenarios", "snr_db")}
        p.update(modulation=modulation, channel=sc["channel"])
        if "receivers" in sc:
            p["receivers"] = sc["receivers"]
        scenarios.append(sc["name"])
        receivers_by_scenario[sc["name"]] = _receivers(p)
        log(f"scenario '{sc['name']}': {make_channel_model(p)}; receivers {list(receivers_by_scenario[sc['name']])}")
        for snr in params["snr_db"]:
            points.append((p, float(snr), {"scenario": sc["name"]}))
    log(f"{len(points)} points, stop rule {stop}, workers={workers}")

    def progress(r):
        names = receivers_by_scenario[r.tags["scenario"]]
        nm = "  ".join(f"{10 * np.log10(max(r.extra[f'se|{n}'], 1e-30) / r.extra['n_data_re']):6.1f}" for n in names)
        log(f"  {r.tags['scenario'][:28]:>28s}  SNR={r.snr_db:5.1f} dB  NMSE(dB) {nm}  slots={r.trials} "
            f"({r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=int(cfg.get("seed", 0)), workers=workers, progress=progress)
    rows = tabulate(results, params, receivers_by_scenario)
    write_csv(rows, outdir / "results.csv")
    figs = params.get("figures", {}) or {}
    plot_ber(rows, scenarios, receivers_by_scenario, outdir / figs.get("ber", "ber_channel_estimation.png"),
             modulation, figs.get("ber_title", "Uncoded BER with ideal vs. estimated channel "
                                               "(same slots, channels and noise)"))
    plot_nmse(rows, scenarios, receivers_by_scenario, outdir / figs.get("nmse", "nmse_channel_estimation.png"),
              figs.get("nmse_title", "Channel-estimation error over the data REs"))
    return summarize(rows, params, scenarios, receivers_by_scenario)
