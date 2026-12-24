"""Normalised min-sum: which factor alpha, and how many iterations.

1. Scan of alpha. Min-sum check messages are too large; normalised min-sum multiplies them by alpha < 1.
   For every code, BP and all values of alpha decode the same code words and noise. Reported: the
   Eb/N0 each needs for the target block error rates, and the loss against BP.
2. Convergence. At one Eb/N0 per code, the same code words are decoded with a growing limit on the
   number of layered iterations. Decoding stops early once all checks hold, so a larger limit only
   continues the words that have not converged yet.

Both use the trial of ``ldpc_awgn``: one decoder entry per alpha, or per iteration limit.

Acceptance: a loss is measured at every target for every alpha and code; no alpha beats BP by more than
0.05 dB; the block error rate does not rise with the iteration limit (beyond two standard deviations)
and has converged: the last increase of the limit is worth at most ``max_last_step_db``. A ratio of error
rates is turned into dB with the slope of the same decoder's curve in the scan, between the convergence
point and the grid point before it (the curve steepens further on, so this overstates the dB). What
stopping at ``max_iter`` costs is reported, not checked: it is a design choice, not an error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..plotting import INK, INK_2, save, series_color
from ..results import write_csv
from ..sim import StopRule, run_sweep
from .ldpc_awgn import _MARKERS, _axes, build_points, snr_at_bler, tabulate, trial

BP = "BP"


def alpha_name(alpha: float) -> str:
    return f"α = {alpha:.2f}"


def alpha_points(params: dict) -> list[tuple[dict, float, dict]]:
    decoders = [{"name": BP, "algorithm": "bp"}]
    decoders += [{"name": alpha_name(a), "algorithm": "nms", "alpha": float(a)} for a in params["alphas"]]
    return build_points({**params, "decoders": decoders})


def _limit_name(algorithm: str, n: int) -> str:
    return f"{algorithm}, {n} iterations"


def convergence_points(params: dict) -> list[tuple[dict, float, dict]]:
    cv = params["convergence"]
    decoders = [{"name": _limit_name(alg, n), "algorithm": alg, "alpha": float(cv["alpha"]), "max_iter": int(n)}
                for alg in ("bp", "nms") for n in cv["iterations"]]
    codes = [{**c, "ebn0_db": [c["convergence_ebn0_db"]]} for c in params["codes"]]
    return build_points({**params, "codes": codes, "decoders": decoders})


def convergence_table(rows, params: dict) -> list[dict]:
    """One row per code, algorithm and iteration limit."""
    out = []
    for c in params["codes"]:
        for alg in ("bp", "nms"):
            for n in params["convergence"]["iterations"]:
                r = next(r for r in rows if r["code"] == c["name"] and r["decoder"] == _limit_name(alg, n))
                out.append({"code": c["name"], "algorithm": alg, "max_iter": int(n), "ebn0_db": r["ebn0_db"],
                            "block_errors": r["block_errors"], "blocks": r["blocks"], "bler": r["bler"],
                            "avg_iterations": r["avg_iterations"]})
    return out


def _decades_per_db(rows, code: str, decoder: str, ebn0_db: float) -> float:
    """Slope of log10(BLER) just before ``ebn0_db``, a point of the scan's grid."""
    pts = sorted((r["ebn0_db"], r["bler"]) for r in rows if r["code"] == code and r["decoder"] == decoder)
    i = [x for x, _ in pts].index(ebn0_db)
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return float(np.log10(y0 / y1) / (x1 - x0)) if y1 > 0 else float("nan")


def summarize(rows, conv, params: dict) -> dict:
    min_err, scan, passed = int(params.get("min_errors_for_check", 20)), {}, True
    for c in params["codes"]:
        scan[c["name"]] = {}
        for t in params["bler_targets"]:
            ref = snr_at_bler(rows, c["name"], BP, float(t), min_err)
            loss = {a: snr_at_bler(rows, c["name"], alpha_name(a), float(t), min_err) - ref for a in params["alphas"]}
            ok = bool(all(np.isfinite(v) and v > -0.05 for v in loss.values()))
            passed &= ok
            scan[c["name"]][f"BLER {t:g}"] = {
                "bp_ebn0_db": round(ref, 3) if np.isfinite(ref) else None,
                "loss_vs_bp_db": {alpha_name(a): round(v, 3) if np.isfinite(v) else None for a, v in loss.items()},
                "best_alpha": min(loss, key=loss.get) if ok else None, "passed": ok}
    convergence, limit = {}, float(params["convergence"]["max_last_step_db"])
    for c in params["codes"]:
        for alg in ("bp", "nms"):
            own = [r for r in conv if (r["code"], r["algorithm"]) == (c["name"], alg)]
            err = np.array([r["block_errors"] for r in own], dtype=float)
            at = next(r for r in own if r["max_iter"] == int(params["max_iter"]))
            decoder = BP if alg == "bp" else alpha_name(params["convergence"]["alpha"])
            slope = _decades_per_db(rows, c["name"], decoder, float(at["ebn0_db"]))
            ratio = at["block_errors"] / err[-1] if err[-1] else float("nan")
            last_db, stop_db = (float(np.log10(v / err[-1]) / slope) if err[-1] else float("nan")
                                for v in (err[-2], at["block_errors"]))
            falling = bool(np.all(np.diff(err) <= 2 * np.sqrt(np.maximum(err[:-1], 1))))
            ok = bool(falling and last_db <= limit)
            passed &= ok
            convergence[f"{c['name']}, {alg}"] = {
                "ebn0_db": at["ebn0_db"], "bler": {str(r["max_iter"]): round(r["bler"], 5) for r in own},
                "last_step_db": round(last_db, 3) if np.isfinite(last_db) else None,
                "cost_of_max_iter_db": round(stop_db, 3) if np.isfinite(stop_db) else None,
                "bler_ratio_max_iter_to_last": round(ratio, 3) if np.isfinite(ratio) else None,
                "never_rises": falling, "passed": ok}
    return {"alpha_scan": scan, "convergence": convergence, "passed": bool(passed)}


def plot_alpha(summary: dict, params: dict, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(params["bler_targets"]), figsize=(10.0, 4.2), dpi=150, sharey=True, squeeze=False)
    for ax, t in zip(axes[0], params["bler_targets"]):
        _axes(ax, "normalisation factor α", "Eb/N0 loss against BP (dB)" if ax is axes[0][0] else "", logy=False)
        ax.set_title(f"at BLER {t:g}, {params['max_iter']} iterations", color=INK, loc="left", fontsize=10)
        for i, c in enumerate(params["codes"]):
            loss = summary["alpha_scan"][c["name"]][f"BLER {t:g}"]["loss_vs_bp_db"]
            pts = [(a, loss[alpha_name(a)]) for a in params["alphas"] if loss[alpha_name(a)] is not None]
            if pts:
                ax.plot(*zip(*pts), color=series_color(i), linewidth=1.3, marker=_MARKERS[i], markersize=6,
                        markerfacecolor="white", markeredgewidth=1.4, label=c["name"])
        ax.set_ylim(bottom=0)
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=INK_2)
    return save(fig, path)


def plot_convergence(conv, params: dict, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(params["codes"]), figsize=(11.0, 4.2), dpi=150, sharey=True, squeeze=False)
    names = {"bp": BP, "nms": f"normalised min-sum, α = {params['convergence']['alpha']:g}"}
    for ax, c in zip(axes[0], params["codes"]):
        _axes(ax, "maximum layered iterations", "Block error rate" if ax is axes[0][0] else "")
        ax.set_xscale("log")
        ticks = [1, 2, 5, 10, 20, 50, 100]
        ax.set_xticks(ticks, [str(v) for v in ticks])
        ax.minorticks_off()
        ax.set_title(f"{c['name']}, Eb/N0 = {c['convergence_ebn0_db']:g} dB", color=INK, loc="left", fontsize=10)
        for i, alg in enumerate(names):
            own = [r for r in conv if (r["code"], r["algorithm"]) == (c["name"], alg) and r["block_errors"]]
            ax.plot([r["max_iter"] for r in own], [r["bler"] for r in own], color=series_color(i), linewidth=1.3,
                    marker=_MARKERS[i], markersize=5, markerfacecolor="white", markeredgewidth=1.4, label=names[alg])
        ax.axvline(int(params["max_iter"]), color=INK_2, linewidth=0.8, linestyle=":")
    axes[0][0].legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    return save(fig, path)


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    stop = StopRule(**{**cfg.get("stop", {}), "count": "block"})
    trials = int(params["convergence"]["trials"])
    if quick:
        stop, trials = stop.scaled(0.1), max(1, trials // 10)
    fixed = StopRule(target_errors=10**12, max_trials=trials, count="block")

    def progress(r):
        log(f"  {r.tags['code']:>16s}  Eb/N0={r.snr_db:5.2f} dB  first decoder BLER={r.bler:.3e}  "
            f"blocks={r.blocks:<6d} ({r.stopped_by}, {r.elapsed_s:.1f}s)")

    seed, mod = int(cfg.get("seed", 0)), params["modulation"]
    points = alpha_points(params)
    log(f"alpha scan: {len(points)} points, stop rule {stop}, workers={workers}")
    rows = tabulate(run_sweep(trial, points, stop, seed=seed, workers=workers, progress=progress), points, mod)
    points = convergence_points(params)
    log(f"convergence: {len(points)} points, {trials} trials each")
    conv = convergence_table(
        tabulate(run_sweep(trial, points, fixed, seed=seed + 1, workers=workers, progress=progress), points, mod), params)

    write_csv(rows, outdir / "results.csv")
    write_csv(conv, outdir / "convergence.csv")
    summary = summarize(rows, conv, params)
    plot_alpha(summary, params, outdir / "nms_alpha.png")
    plot_convergence(conv, params, outdir / "nms_convergence.png")
    return summary
