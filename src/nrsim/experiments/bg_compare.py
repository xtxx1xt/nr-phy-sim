"""LDPC base graph 1 against base graph 2 at the same block length and rate, QPSK over AWGN.

38.212 Section 7.2.2 gives short or low-rate transport blocks to BG2 and the rest to BG1. This
experiment runs both base graphs on the same K' and E, a size both can carry, and measures how far
each one is from the finite-blocklength limit (normal approximation) over the code rate.

What to expect from the construction: BG1's lowest rate is 22/66 = 1/3, so below it BG1 can only
repeat bits while BG2 (down to 1/5) still sends new parity. At high rate BG2 runs out from the other
side: with 2 Z_c systematic bits punctured, only a few of its parity columns are sent.

The chain, the counting and the BLER interpolation are those of ``ldpc_awgn``. Points are given as
``offsets_db`` from the normal approximation at the target BLER, the same grid for every code unless
``overrides`` names a base graph and rate.

Acceptance, at the target BLER:
  * at every rate the better base graph is within ``max_best_gap_db`` of the normal approximation;
  * at every rate in ``bg2_wins_at``, BG2 needs at least ``min_bg2_gain_db`` less Eb/N0 than BG1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..modulation import bits_per_symbol
from ..plotting import INK, INK_2, save, series_color
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import esn0_for_bler_normal_approx
from .ldpc_awgn import _MARKERS, _axes, build_points, code_of, snr_at_bler, tabulate, trial


def build_codes(params: dict) -> list[dict]:
    """One ``ldpc_awgn`` code entry per base graph and rate, with its Eb/N0 grid."""
    k, qm = int(params["k_info"]), bits_per_symbol(params["modulation"])
    codes = []
    for rate in params["rates"]:
        e = int(round(k / float(rate) / qm)) * qm
        na = esn0_for_bler_normal_approx(float(params["bler_target"]), e, k, params["modulation"])
        eb_na = na - 10 * np.log10(qm * k / e)
        for bg in (1, 2):
            offsets = params["offsets_db"]
            for o in params.get("overrides", []):
                if int(o["bg"]) == bg and abs(float(o["rate"]) - float(rate)) < 1e-6:
                    offsets = o["offsets_db"]
            codes.append({"name": f"BG{bg}, R={k / e:.3f}", "k_info": k, "e": e, "bg": bg, "rate": k / e,
                          "ebn0_na_db": float(eb_na), "ebn0_db": [round(float(eb_na + d), 4) for d in offsets]})
    return codes


def summarize(rows, codes, params: dict) -> dict:
    target, min_err = float(params["bler_target"]), int(params.get("min_errors_for_check", 20))
    decoder = rows[0]["decoder"]
    out, passed = {"bler_target": target, "k_info": int(params["k_info"]), "rates": {}}, True
    for c1, c2 in zip(codes[::2], codes[1::2]):
        gap = {c["bg"]: snr_at_bler(rows, c["name"], decoder, target, min_err) - c["ebn0_na_db"] for c in (c1, c2)}
        gain = gap[1] - gap[2]
        ok = bool(np.isfinite(gain) and min(gap.values()) <= float(params["max_best_gap_db"]))
        if any(abs(c1["rate"] - float(r)) < 0.01 for r in params.get("bg2_wins_at", [])):
            ok &= bool(gain >= float(params["min_bg2_gain_db"]))
        num = lambda v: round(float(v), 3) if np.isfinite(v) else None  # noqa: E731
        out["rates"][f"{c1['rate']:.3f}"] = {
            "zc": {"bg1": code_of(c1).zc, "bg2": code_of(c2).zc},
            "gap_to_normal_approx_db": {"bg1": num(gap[1]), "bg2": num(gap[2])},
            "bg2_gain_over_bg1_db": num(gain), "passed": ok}
        passed &= ok
    out["passed"] = bool(passed)
    return out


def plot_gap(summary: dict, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=150)
    _axes(ax, "Code rate K'/E", "Gap to the normal approximation (dB)", logy=False)
    ax.set_title(f"BG1 vs. BG2 at the same length, K' = {summary['k_info']}, QPSK in AWGN, BP, "
                 f"BLER {summary['bler_target']:g}", color=INK, loc="left", fontsize=10)
    for i, bg in enumerate(("bg1", "bg2")):
        pts = [(float(r), v["gap_to_normal_approx_db"][bg]) for r, v in summary["rates"].items()
               if v["gap_to_normal_approx_db"][bg] is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=series_color(i), linewidth=1.2,
                marker=_MARKERS[i], markersize=6, markerfacecolor="white", markeredgewidth=1.5,
                label=f"base graph {i + 1}")
    ax.axvline(1 / 3, color=INK_2, linewidth=0.8, linestyle=":")
    ax.annotate("lowest BG1 rate without repetition", (1 / 3, 0.97), xycoords=("data", "axes fraction"),
                xytext=(5, 0), textcoords="offset points", fontsize=8, color=INK_2, va="top")
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK_2)
    return save(fig, path)


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    stop = StopRule(**{**cfg.get("stop", {}), "count": "block"})
    if quick:
        stop = stop.scaled(0.1)
    codes = build_codes(params)
    points = build_points({**params, "codes": codes})
    log(f"{len(points)} points, stop rule {stop}, workers={workers}")

    def progress(r):
        log(f"  {r.tags['code']:>14s}  Eb/N0={r.snr_db:6.3f} dB  BLER={r.bler:.3e}  "
            f"block errors={r.block_errors:<5d} ({r.stopped_by}, {r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=int(cfg.get("seed", 0)), workers=workers, progress=progress)
    rows = tabulate(results, points, params["modulation"])
    write_csv(rows, outdir / "results.csv")
    summary = summarize(rows, codes, params)
    plot_gap(summary, outdir / "gap_bg1_bg2.png")
    return summary
