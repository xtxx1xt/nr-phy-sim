"""Channel estimation compared: ideal CSI vs. LS from DM-RS with different time interpolation.

Every receiver runs on the *same* slots, channel realisations and noise (common random numbers),
so differences between curves come from the algorithms alone, not from which fades each one drew.

Per scenario (a channel / Doppler setting) and SNR it records
  * the BER of each receiver (ZF equaliser);
  * the NMSE of each channel estimate over the data REs, E|H_hat - H|^2 / E|H|^2 (E|H|^2 = 1 by
    construction, so this is the mean squared error; dividing by the power of the channels
    actually drawn would add the fading's sampling noise to a quantity that has none);
  * the NMSE of the raw LS estimate at the pilots, whose theory is exact:
        NMSE_LS,pilot = N0 / |X_p|^2 = -(SNR) - 10 log10(|X_p|^2) dB   (-SNR - 3 dB with the 3 dB boost).

The pilot formula only counts noise. At high Doppler, inter-carrier interference (ICI) from the
neighbouring data subcarriers adds an error floor (about -40 dB at 500 Hz with 30 kHz SCS), so the
pilot check uses the first scenario, which must be a slow channel where noise dominates.

SNR here is Es/N0 per resource element (dB), the natural axis for channel estimation.
Checks: the pilot NMSE matches theory in the slow scenario; ideal CSI is never beaten; and at
high Doppler, linear time interpolation must beat averaging once noise no longer dominates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..modulation import bits_per_symbol
from ..nr import dmrs_grid, extract_data
from ..plotting import INK, INK_2, save, series_color
from ..receiver import ls_at_pilots
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..utils import esn0_db_to_n0
from .ofdm_fading import detect, estimate_channel, make_channel_model, transmit_slot

RECEIVERS = {
    "ideal CSI": {"csi": "perfect"},
    "LS, linear in time": {"csi": "ls", "time_interp": "linear"},
    "LS, average in time": {"csi": "ls", "time_interp": "average"},
    "LS, nearest in time": {"csi": "ls", "time_interp": "nearest"},
}


def _receivers(params: dict) -> dict:
    names = params.get("receivers", list(RECEIVERS))
    return {n: RECEIVERS[n] for n in names}


def trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    n0 = float(esn0_db_to_n0(snr_db))
    link = transmit_slot(params, n0, rng)
    carrier, pdsch = link["carrier"], link["pdsch"]
    h_true = extract_data(link["H"], carrier, pdsch)
    out = {"bits": link["bits"].size, "blocks": 1, "h_power": float(np.sum(np.abs(h_true) ** 2)),
           "n_data_re": h_true.size}

    for i, (name, rx) in enumerate(_receivers(params).items()):
        H_hat = estimate_channel(link, rx)
        errors = detect(link, H_hat, n0, rx.get("equalizer", "zf"))
        if i == 0:                                   # the first receiver drives the stop rule
            out["bit_errors"] = errors
            out["block_errors"] = int(errors > 0)
        out[f"errors|{name}"] = errors
        out[f"se|{name}"] = float(np.sum(np.abs(extract_data(H_hat, carrier, pdsch) - h_true) ** 2))

    k, symbols, H_ls = ls_at_pilots(link["Y"], carrier, pdsch, link["slot"])
    H_p = link["H"][np.ix_(k, symbols)]
    out["se|LS at pilots"] = float(np.sum(np.abs(H_ls - H_p) ** 2))
    out["n|LS at pilots"] = H_ls.size
    return out


def pilot_nmse_theory_db(snr_db, params: dict) -> np.ndarray:
    from ..nr import DmrsConfig
    amp2 = DmrsConfig(**(params.get("dmrs", {}) or {})).amplitude ** 2
    return -np.asarray(snr_db, dtype=float) - 10 * np.log10(amp2)


def tabulate(results, params: dict) -> list[dict]:
    rows = []
    for r in results:
        base = {"scenario": r.tags["scenario"], "snr_db": r.snr_db, "slots": r.trials}
        for name in _receivers(params):
            rows.append({**base, "receiver": name,
                         "ber": r.extra[f"errors|{name}"] / r.bits,
                         "bit_errors": int(r.extra[f"errors|{name}"]),
                         "nmse_db": 10 * np.log10(r.extra[f"se|{name}"] / r.extra["n_data_re"])
                         if r.extra[f"se|{name}"] > 0 else float("-inf")})
        rows.append({**base, "receiver": "LS at pilots", "ber": float("nan"), "bit_errors": 0,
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


def summarize(rows, params: dict, scenarios: list[str]) -> dict:
    tol = float(params.get("pilot_nmse_tolerance_db", 0.2))
    target = float(params.get("ber_target", 1e-2))
    pilot = [r for r in rows if r["receiver"] == "LS at pilots" and r["scenario"] == scenarios[0]]
    worst_pilot = max(abs(r["nmse_db"] - r["nmse_theory_db"]) for r in pilot)
    fast = [r for r in rows if r["receiver"] == "LS at pilots" and r["scenario"] == scenarios[-1]]
    fast_top = max(fast, key=lambda r: r["snr_db"])
    excess_fast = fast_top["nmse_db"] - fast_top["nmse_theory_db"]

    names = list(_receivers(params))
    ref = names[0]
    ideal_best = all(
        r_ref["bit_errors"] <= 1.05 * r["bit_errors"] + 20
        for r_ref in rows if r_ref["receiver"] == ref
        for r in rows if r["receiver"] in names[1:] and r["scenario"] == r_ref["scenario"]
        and r["snr_db"] == r_ref["snr_db"])

    penalties = {}
    for sc in scenarios:
        x_ref = snr_at_ber(rows, sc, ref, target)
        penalties[sc] = {n: (round(snr_at_ber(rows, sc, n, target) - x_ref, 2)
                             if np.isfinite(snr_at_ber(rows, sc, n, target)) else None) for n in names[1:]}

    # At the highest-Doppler scenario and the highest SNR, tracking (linear) must beat averaging.
    tracking_ok = True
    if "LS, linear in time" in names and "LS, average in time" in names and len(scenarios) > 1:
        sc = scenarios[-1]
        top = max(r["snr_db"] for r in rows if r["scenario"] == sc)
        nm = {r["receiver"]: r["nmse_db"] for r in rows if r["scenario"] == sc and r["snr_db"] == top}
        tracking_ok = nm["LS, linear in time"] < nm["LS, average in time"]

    return {"pilot_nmse_worst_error_db": round(worst_pilot, 3), "pilot_nmse_tolerance_db": tol,
            "pilot_nmse_checked_scenario": scenarios[0],
            f"pilot_nmse_above_noise_theory_db_in_{scenarios[-1]}_at_{fast_top['snr_db']:g}_dB": round(excess_fast, 2),
            "ideal_csi_never_beaten": bool(ideal_best),
            f"snr_penalty_db_at_ber_{target:g}_vs_ideal": penalties,
            "linear_beats_average_at_high_doppler": bool(tracking_ok),
            "passed": bool(worst_pilot <= tol and ideal_best and tracking_ok)}


# --- figures ----------------------------------------------------------------------------------

def _panels(n):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), dpi=150, sharey=True, squeeze=False)
    for ax in axes[0]:
        ax.grid(True, which="major", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c2c2c2")
        ax.tick_params(colors=INK_2, which="both")
    return fig, axes[0]


def plot_ber(rows, params, scenarios, path, modulation):
    fig, axes = _panels(len(scenarios))
    names = list(_receivers(params))
    for ax, sc in zip(axes, scenarios):
        for i, n in enumerate(names):
            pts = sorted((r["snr_db"], r["ber"]) for r in rows
                         if r["scenario"] == sc and r["receiver"] == n and r["ber"] > 0)
            if pts:
                x, y = zip(*pts)
                ax.semilogy(x, y, "-o", color=series_color(i), linewidth=1.5, markersize=4,
                            markerfacecolor="white", markeredgewidth=1.2, label=n)
        ax.set_title(sc, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("SNR per RE, Es/N0 (dB)", color=INK_2)
        ax.set_ylim(1e-4, 0.5)
    axes[0].set_ylabel(f"Bit error rate ({modulation}, ZF)", color=INK_2)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower left")
    fig.suptitle("Uncoded BER with ideal vs. DM-RS-estimated channel (same slots, channels and noise)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return save(fig, path)


def plot_nmse(rows, params, scenarios, path):
    fig, axes = _panels(len(scenarios))
    names = [n for n in _receivers(params) if RECEIVERS[n]["csi"] != "perfect"]
    for ax, sc in zip(axes, scenarios):
        for n in names:
            pts = sorted((r["snr_db"], r["nmse_db"]) for r in rows if r["scenario"] == sc and r["receiver"] == n)
            x, y = zip(*pts)
            i = list(_receivers(params)).index(n)
            ax.plot(x, y, "-o", color=series_color(i), linewidth=1.5, markersize=4,
                    markerfacecolor="white", markeredgewidth=1.2, label=f"{n} (all data REs)")
        pts = sorted((r["snr_db"], r["nmse_db"], r["nmse_theory_db"]) for r in rows
                     if r["scenario"] == sc and r["receiver"] == "LS at pilots")
        x, y, th = zip(*pts)
        ax.plot(x, th, color=INK_2, linewidth=1.0, linestyle="--", label="LS at pilots, theory -SNR-3 dB")
        ax.plot(x, y, "x", color=INK, markersize=5, label="LS at pilots, simulated")
        ax.set_title(sc, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("SNR per RE, Es/N0 (dB)", color=INK_2)
    axes[0].set_ylabel("channel estimate NMSE (dB)", color=INK_2)
    axes[0].legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="lower left")
    fig.suptitle("Channel-estimation error: noise-limited at low SNR, interpolation-limited at high SNR",
                 x=0.01, ha="left", fontsize=11, color=INK)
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

    points, scenarios = [], []
    for sc in params["scenarios"]:
        p = {k: v for k, v in params.items() if k not in ("scenarios", "snr_db")}
        p.update(modulation=modulation, channel=sc["channel"])
        scenarios.append(sc["name"])
        m = make_channel_model(p)
        log(f"scenario '{sc['name']}': {m}")
        for snr in params["snr_db"]:
            points.append((p, float(snr), {"scenario": sc["name"]}))
    log(f"{len(points)} points, receivers {list(_receivers(params))}, stop rule {stop}, workers={workers}")

    def progress(r):
        errs = "  ".join(f"{n.split(',')[-1].strip()}={r.extra[f'errors|{n}'] / r.bits:.2e}"
                         for n in _receivers(params))
        log(f"  {r.tags['scenario']:>12s}  SNR={r.snr_db:5.1f} dB  {errs}  slots={r.trials} ({r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=int(cfg.get("seed", 0)), workers=workers, progress=progress)
    rows = tabulate(results, params)
    write_csv(rows, outdir / "results.csv")
    plot_ber(rows, params, scenarios, outdir / "ber_channel_estimation.png", modulation)
    plot_nmse(rows, params, scenarios, outdir / "nmse_channel_estimation.png")
    return summarize(rows, params, scenarios)
