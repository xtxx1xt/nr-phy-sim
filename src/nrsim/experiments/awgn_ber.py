"""Uncoded QAM over AWGN, compared against the exact theoretical BER.

This is the first validation of the chain: if the mapper, the noise scaling or
the demapper is off by any factor, the simulated points move away from the
closed-form curve. Acceptance: every well-resolved point within
``params.gap_tolerance_db`` (default 0.2 dB) of theory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..channel import awgn
from ..modulation import bits_per_symbol, demodulate, hard_decision, modulate
from ..plotting import new_axes, save, series_color, sim_vs_theory_key, style_legend, INK_2
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import ber_qam_awgn, ebn0_for_ber, snr_gap_db
from ..utils import ebn0_to_esn0_db, esn0_db_to_n0

MOD_ORDER = ["QPSK", "16QAM", "64QAM", "256QAM"]  # fixes each modulation's colour


def trial(params: dict, ebn0_db: float, rng: np.random.Generator) -> dict:
    name = params["modulation"]
    m = bits_per_symbol(name)
    n_sym = int(params["symbols_per_trial"])

    bits = rng.integers(0, 2, n_sym * m, dtype=np.int8)
    x = modulate(bits, name)
    n0 = esn0_db_to_n0(ebn0_to_esn0_db(ebn0_db, m))
    y = awgn(x, n0, rng)
    llr = demodulate(y, name, n0, params.get("demapper", "maxlog"))

    errors = int(np.count_nonzero(hard_decision(llr) != bits))
    return {"bit_errors": errors, "bits": bits.size, "block_errors": int(errors > 0), "blocks": 1}


def build_points(params: dict) -> list[tuple[dict, float, dict]]:
    points = []
    for name, spec in params["modulations"].items():
        p = {k: v for k, v in params.items() if k != "modulations"}
        p["modulation"] = name
        for snr in spec["ebn0_db"]:
            points.append((p, float(snr), {"modulation": name}))
    return points


def summarize(results, params: dict, curve=ber_qam_awgn) -> dict:
    tol = float(params.get("gap_tolerance_db", 0.2))
    min_err = int(params.get("min_errors_for_check", 50))
    gaps = []
    for r in results:
        if r.bit_errors >= min_err:
            g = snr_gap_db(r.ber, r.snr_db, r.tags["modulation"], curve)
            if np.isfinite(g):
                gaps.append((r.tags["modulation"], r.snr_db, g))
    worst = max(gaps, key=lambda t: abs(t[2]), default=None)
    return {
        "checked_points": len(gaps),
        "worst_gap_db": None if worst is None else round(worst[2], 3),
        "worst_point": None if worst is None else f"{worst[0]} @ {worst[1]:g} dB",
        "tolerance_db": tol,
        "passed": bool(gaps) and abs(worst[2]) <= tol,
    }


def plot(results, path: Path | None, title: str = "Uncoded QAM in AWGN: simulation vs. theory",
         curve=ber_qam_awgn, reference=None, y_floor: float = 1e-6, direct_labels: bool = True):
    """Draw simulated points over a theory ``curve``; ``path=None`` returns the figure (notebooks).

    ``reference`` optionally adds a second theory curve, dashed (e.g. AWGN under a fading plot).
    ``direct_labels=False`` relies on the legend alone, for curves that end too close together.
    """
    from matplotlib.lines import Line2D

    fig, ax = new_axes("Eb/N0 (dB)", "Bit error rate", title)
    names = [n for n in MOD_ORDER if any(r.tags["modulation"] == n for r in results)]
    for name in names:
        c = series_color(MOD_ORDER.index(name))
        pts = [r for r in results if r.tags["modulation"] == name and r.bit_errors > 0]
        xs = np.array([r.snr_db for r in pts])
        x_dense = np.linspace(min(xs.min(), 0.0), ebn0_for_ber(y_floor, name, curve), 300)
        ax.plot(x_dense, curve(x_dense, name), color=c, linewidth=1.5, label=name)
        if reference is not None:
            x_ref = np.linspace(x_dense[0], ebn0_for_ber(y_floor, name, reference), 200)
            ax.plot(x_ref, reference(x_ref, name), color=c, linewidth=1.0, linestyle="--", alpha=0.6)
        ax.plot(xs, [r.ber for r in pts], linestyle="none", marker="o", markersize=5,
                markerfacecolor="white", markeredgecolor=c, markeredgewidth=1.5)
        if direct_labels:  # just right of where the theory curve meets the bottom of the plot
            x_end = ebn0_for_ber(y_floor * 3, name, curve)
            ax.annotate(name, (x_end, y_floor * 3), xytext=(6, 0), textcoords="offset points",
                        fontsize=8, color=INK_2, va="center")
    ax.set_ylim(y_floor, 0.5)
    key = sim_vs_theory_key()
    if reference is not None:
        key.append(Line2D([], [], color=INK_2, linewidth=1.0, linestyle="--", alpha=0.6,
                          label="AWGN theory (reference)"))
    style_legend(ax, key)
    return save(fig, path)


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    stop = StopRule(**cfg.get("stop", {}))
    if quick:
        stop = stop.scaled(0.1)

    points = build_points(params)
    log(f"{len(points)} SNR points, stop rule {stop}, workers={workers}")

    def progress(r):
        log(f"  {r.tags['modulation']:>6s}  Eb/N0={r.snr_db:5.1f} dB  BER={r.ber:.3e}  "
            f"errors={r.bit_errors:<6d} trials={r.trials:<4d} ({r.stopped_by}, {r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=int(cfg.get("seed", 0)), workers=workers, progress=progress)

    rows = []
    for r in results:
        row = r.as_row()
        row["ber_theory"] = float(ber_qam_awgn(r.snr_db, r.tags["modulation"]))
        row["gap_db"] = snr_gap_db(r.ber, r.snr_db, r.tags["modulation"])
        rows.append(row)
    write_csv(rows, outdir / "results.csv")
    plot(results, outdir / "ber_awgn.png", "Uncoded QAM in AWGN: simulation vs. theory")
    return summarize(results, params)
