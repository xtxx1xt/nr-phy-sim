"""Fixed-point min-sum decoding: how many bits per LLR, and how many iterations.

1. Step scan. A width of q bits says nothing before the size of one step is fixed: a small step saturates the
   LLRs, a large one rounds them coarsely. At one Eb/N0 per code, every width decodes the same code words with
   several steps. The step with the lowest geometric mean of the block error rates over the codes is used from then
   on, for every rate: a receiver then only needs the noise variance to scale its LLRs. At the chosen steps, the
   width of the posteriors is scanned, and channel LLRs of the full width are compared with the default, which
   keeps them below the largest message (see ``coding.fixed_point``).
2. BLER curves. Floating point and every width, each with every iteration limit, decode the same code words. They
   are other code words than in the scan, so choosing the best step there does not flatter the result here.

Two losses are reported at every target block error rate, both in dB of Eb/N0:
  * quantisation loss: against floating point with the same iteration limit;
  * total loss: against floating point with the largest iteration limit.

Acceptance: both losses are measured for every width, limit, code and algorithm; the quantisation loss is at most
``max_loss_db`` for the widths listed there, and no width beats floating point by more than 0.1 dB; fewer
iterations never help (by more than 0.02 dB).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..plotting import INK, INK_2, save, series_color
from ..results import write_csv
from ..sim import StopRule, run_sweep
from .ldpc_awgn import _MARKERS, _axes, build_points, snr_at_bler, tabulate, trial

FLOAT = "float"


def width_name(bits) -> str:
    return FLOAT if bits == FLOAT else f"{bits} bit"


def curve_name(alg: dict, bits, n_iter: int) -> str:
    return f"{alg['name']}, {width_name(bits)}, {n_iter} iterations"


def _decoder(alg: dict, name: str, n_iter: int, fixed: dict | None = None) -> dict:
    return {**alg, "name": name, "max_iter": int(n_iter), "fixed": fixed}


def _fixed(bits: int, step: float, extra_bits: int, full_llr: bool = False) -> dict:
    out = {"bits": int(bits), "step": float(step), "extra_bits": int(extra_bits)}
    return {**out, "llr_max": 2 ** (int(bits) - 1) - 1} if full_llr else out


def _scan_name(alg: dict, bits, step=0.0, extra=0, full_llr=False) -> str:
    return f"{alg['name']}|{bits}|{step:g}|{extra}|{int(full_llr)}"


def scan_points(params: dict, formats) -> list[tuple[dict, float, dict]]:
    """One point per code; ``formats(alg)`` lists the arguments of ``_fixed`` to decode with."""
    n = params["step_scan"]["iterations"]
    decoders = []
    for alg in params["algorithms"]:
        decoders.append(_decoder(alg, _scan_name(alg, FLOAT), n))
        decoders += [_decoder(alg, _scan_name(alg, *f), n, _fixed(*f)) for f in formats(alg)]
    codes = [{**c, "ebn0_db": [c["step_scan_ebn0_db"]]} for c in params["codes"]]
    return build_points({**params, "codes": codes, "decoders": decoders})


def scan_table(rows) -> list[dict]:
    out = []
    for r in rows:
        alg, bits, step, extra, full = r["decoder"].split("|")
        fixed = bits != FLOAT
        out.append({"code": r["code"], "algorithm": alg, "bits": int(bits) if fixed else FLOAT,
                    "step": float(step) if fixed else "", "extra_bits": int(extra) if fixed else "",
                    "full_llr": int(full) if fixed else "",
                    "ebn0_db": r["ebn0_db"], "block_errors": r["block_errors"], "blocks": r["blocks"],
                    "bler": r["bler"], "avg_iterations": r["avg_iterations"]})
    return out


def choose_steps(scan: list[dict], params: dict) -> dict:
    """{algorithm name: {bits: step}}: lowest geometric mean BLER over the codes (half an error added to each)."""
    best = {}
    for alg in params["algorithms"]:
        best[alg["name"]] = {}
        for bits, steps in params["steps"].items():
            score = {s: np.mean([np.log(r["block_errors"] + 0.5) for r in scan
                                 if (r["algorithm"], r["bits"], r["step"]) == (alg["name"], int(bits), float(s))])
                     for s in steps}
            best[alg["name"]][int(bits)] = float(min(score, key=score.get))
    return best


def curve_points(params: dict, steps: dict) -> list[tuple[dict, float, dict]]:
    limits = sorted(params["iterations"], reverse=True)          # the first decoder is the reference
    decoders = []
    for alg in params["algorithms"]:
        for bits in (FLOAT, *steps[alg["name"]]):
            fixed = None if bits == FLOAT else _fixed(bits, steps[alg["name"]][bits], params["extra_bits"])
            decoders += [_decoder(alg, curve_name(alg, bits, n), n, fixed) for n in limits]
    return build_points({**params, "decoders": decoders})


def loss_table(rows, params: dict) -> list[dict]:
    """One row per target, algorithm, code, width and iteration limit."""
    min_err, n_max, out = int(params["min_errors_for_check"]), max(params["iterations"]), []
    for t in params["bler_targets"]:
        for alg in params["algorithms"]:
            for c in params["codes"]:
                def at(bits, n):
                    return snr_at_bler(rows, c["name"], curve_name(alg, bits, n), float(t), min_err)  # noqa: B023

                best = at(FLOAT, n_max)
                for n in params["iterations"]:
                    same = at(FLOAT, n)
                    for bits in (*(int(b) for b in params["steps"]), FLOAT):
                        x = at(bits, n)
                        out.append({"bler_target": float(t), "algorithm": alg["name"], "code": c["name"], "bits": bits,
                                    "max_iter": int(n), "ebn0_db": round(x, 3),
                                    "quantisation_loss_db": round(x - same, 3), "total_loss_db": round(x - best, 3)})
    return out


def summarize(design, losses, steps: dict, params: dict) -> dict:
    limits = {int(b): float(v) for b, v in params["max_loss_db"].items()}
    measured = all(np.isfinite(r["total_loss_db"]) for r in losses)
    fixed = [r for r in losses if r["bits"] != FLOAT]
    within = all(-0.1 <= r["quantisation_loss_db"] <= limits.get(r["bits"], np.inf) for r in fixed)
    key = lambda r: (r["bler_target"], r["algorithm"], r["code"], r["bits"])  # noqa: E731
    falling = all(a["ebn0_db"] >= b["ebn0_db"] - 0.02 for a in losses for b in losses
                  if key(a) == key(b) and a["max_iter"] < b["max_iter"])
    table = {}
    for t in params["bler_targets"]:
        table[f"BLER {t:g}"] = {}
        for alg in params["algorithms"]:
            table[f"BLER {t:g}"][alg["name"]] = entry = {}
            for bits in (*(int(b) for b in params["steps"]), FLOAT):
                for n in params["iterations"]:
                    own = [r for r in losses if (r["bler_target"], r["algorithm"], r["bits"], r["max_iter"])
                           == (float(t), alg["name"], bits, int(n))]
                    val = lambda k: [r[k] if np.isfinite(r[k]) else None for r in own]  # noqa: E731,B023
                    entry[f"{width_name(bits)}, {n} iterations"] = {
                        "ebn0_db": val("ebn0_db"), "quantisation_loss_db": val("quantisation_loss_db"),
                        "total_loss_db": val("total_loss_db")}
    def scanned(alg, bits, extra, full):         # one value per code
        own = [r for r in design if (r["algorithm"], r["bits"], r["extra_bits"], r["full_llr"])
               == (alg["name"], int(bits), int(extra), full)]
        return {"bler": [round(r["bler"], 5) for r in own],
                "avg_iterations": [round(r["avg_iterations"], 2) for r in own]}

    posterior, limit = ({alg["name"]: {width_name(int(b)): f(alg, b) for b in params["steps"]}
                         for alg in params["algorithms"]} for f in (
        lambda alg, b: {f"+{x}": scanned(alg, b, x, 0)["bler"] for x in params["step_scan"]["extra_bits"]},
        lambda alg, b: {"below the largest message": scanned(alg, b, params["extra_bits"], 0),
                        "full width": scanned(alg, b, params["extra_bits"], 1)}))
    return {"codes": [c["name"] for c in params["codes"]],
            "steps": {a: {width_name(b): s for b, s in v.items()} for a, v in steps.items()},
            "losses": table, "bler_by_posterior_extra_bits": posterior, "channel_llr_limit": limit,
            "all_measured": bool(measured), "quantisation_loss_within_limits": bool(within),
            "more_iterations_never_hurt": bool(falling), "passed": bool(measured and within and falling)}


# ---------------------------------------------------------------------------------- figures


def _panels(params: dict, height: float, sharex=True):
    import matplotlib.pyplot as plt

    algs, codes = params["algorithms"], params["codes"]
    fig, axes = plt.subplots(len(algs), len(codes), figsize=(11.0, height * len(algs)), dpi=150, sharex=sharex,
                             sharey=True, squeeze=False)
    for i, alg in enumerate(algs):
        for j, c in enumerate(codes):
            yield fig, axes[i][j], alg, c, i == len(algs) - 1, j == 0


def plot_loss(losses, params: dict, target: float, path):
    """Loss against the best floating-point decoder over the width, one line per iteration limit."""
    widths = [*(int(b) for b in params["steps"]), FLOAT]
    limits = sorted(params["iterations"], reverse=True)
    top = max((r["total_loss_db"] for r in losses if r["bler_target"] == target and np.isfinite(r["total_loss_db"])),
              default=1.0)
    for fig, ax, alg, c, bottom, left in _panels(params, 3.4):
        _axes(ax, "bits per LLR and message" if bottom else "", "Eb/N0 loss (dB)" if left else "", logy=False)
        ax.set_title(f"{alg['name']}   {c['name']}", color=INK, loc="left", fontsize=9)
        for k, n in enumerate(limits):
            y = [next(r["total_loss_db"] for r in losses if (r["bler_target"], r["algorithm"], r["code"], r["bits"],
                      r["max_iter"]) == (target, alg["name"], c["name"], b, n)) for b in widths]
            x = np.arange(len(widths))
            ax.plot(x[:-1], y[:-1], color=series_color(k), linewidth=1.3, marker=_MARKERS[k], markersize=5,
                    markerfacecolor="white", markeredgewidth=1.4, label=f"{n} iterations")
            ax.plot(x[-2:], y[-2:], color=series_color(k), linewidth=1.0, linestyle=":", marker=_MARKERS[k],
                    markersize=5, markerfacecolor="white", markeredgewidth=1.4)
        ax.set_xticks(range(len(widths)), [str(b) for b in widths])
        ax.set_ylim(min(0.0, ax.get_ylim()[0]), top * 1.08)
    fig.axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2)
    fig.suptitle(f"Loss at BLER {target:g} against the same algorithm in floating point with {limits[0]} iterations",
                 color=INK, x=0.01, ha="left", fontsize=10)
    return save(fig, path)


def plot_bler(rows, params: dict, path):
    """BLER curves of every width with the iteration limit of the step scan."""
    n = params["step_scan"]["iterations"]
    for fig, ax, alg, c, bottom, left in _panels(params, 3.4, sharex="col"):
        _axes(ax, "Eb/N0 (dB)" if bottom else "", "Block error rate" if left else "")
        ax.set_title(f"{alg['name']}   {c['name']}", color=INK, loc="left", fontsize=9)
        for k, bits in enumerate([*(int(b) for b in params["steps"]), FLOAT]):
            pts = [(r["ebn0_db"], r["bler"]) for r in rows if r["block_errors"]
                   and (r["code"], r["decoder"]) == (c["name"], curve_name(alg, bits, n))]
            if pts:
                style = {"color": INK_2, "linestyle": "--"} if bits == FLOAT else {
                    "color": series_color(k), "marker": _MARKERS[k], "markersize": 4.5, "markerfacecolor": "white"}
                label = "floating point" if bits == FLOAT else width_name(bits)
                ax.plot(*zip(*pts), linewidth=1.2, label=label, **style)
    fig.axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2)
    fig.suptitle(f"Block error rate with at most {n} iterations", color=INK, x=0.01, ha="left", fontsize=10)
    return save(fig, path)


def plot_steps(scan, steps: dict, params: dict, path):
    """BLER over the step, one line per width; the filled marker is the chosen step."""
    n = params["step_scan"]["iterations"]
    for fig, ax, alg, c, bottom, left in _panels(params, 3.4):
        _axes(ax, "LLR of one step" if bottom else "", "Block error rate" if left else "")
        ax.set_xscale("log", base=2)
        ax.set_title(f"{alg['name']}   {c['name']}, {c['step_scan_ebn0_db']:g} dB", color=INK, loc="left", fontsize=8.5)
        own = [r for r in scan if (r["algorithm"], r["code"]) == (alg["name"], c["name"])]
        for k, bits in enumerate(steps[alg["name"]]):
            pts = [(r["step"], r["bler"]) for r in own if r["bits"] == bits and r["block_errors"]]
            if not pts:
                continue
            ax.plot(*zip(*pts), color=series_color(k), linewidth=1.3, marker=_MARKERS[k], markersize=5,
                    markerfacecolor="white", markeredgewidth=1.4, label=width_name(bits))
            chosen = [p for p in pts if p[0] == steps[alg["name"]][bits]]
            if chosen:
                ax.plot(*zip(*chosen), color=series_color(k), linestyle="none", marker=_MARKERS[k], markersize=6)
        ref = next(r["bler"] for r in own if r["bits"] == FLOAT)
        if ref:
            ax.axhline(ref, color=INK_2, linewidth=0.9, linestyle="--", label="floating point")
        ax.set_xticks([2.0**-k for k in range(5, -1, -1)], ["1/32", "1/16", "1/8", "1/4", "1/2", "1"])
    fig.axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower left")
    fig.suptitle(f"Choosing the step, {n} iterations (filled: the step used, one for all rates)", color=INK, x=0.01,
                 ha="left", fontsize=10)
    return save(fig, path)


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    stop = StopRule(**{**cfg.get("stop", {}), "count": "block"})
    trials = int(params["step_scan"]["trials"])
    if quick:
        stop, trials = stop.scaled(0.1), max(1, trials // 10)
    fixed_trials = StopRule(target_errors=10**12, max_trials=trials, count="block")
    seed, mod = int(cfg.get("seed", 0)), params["modulation"]

    def sweep(points, rule, s):
        def progress(r):
            log(f"  {r.tags['code']:>16s}  Eb/N0={r.snr_db:5.2f} dB  first decoder BLER={r.bler:.3e}  "
                f"blocks={r.blocks:<6d} ({r.stopped_by}, {r.elapsed_s:.1f}s)")
        return tabulate(run_sweep(trial, points, rule, seed=s, workers=workers, progress=progress), points, mod)

    log(f"step scan: {len(params['codes'])} points, {trials} trials each")
    formats = [(b, s, params["extra_bits"]) for b, v in params["steps"].items() for s in v]
    points = scan_points(params, lambda alg: formats)
    scan = scan_table(sweep(points, fixed_trials, seed + 1))
    steps = choose_steps(scan, params)
    for name, v in steps.items():
        log(f"  {name}: " + ", ".join(f"{width_name(b)} step {s:g}" for b, s in v.items()))
    log("width of the posteriors and range of the channel LLRs, at these steps")
    points = scan_points(params, lambda alg: [
        f for b, s in steps[alg["name"]].items()
        for f in [(b, s, x) for x in params["step_scan"]["extra_bits"]] + [(b, s, params["extra_bits"], True)]])
    design = scan_table(sweep(points, fixed_trials, seed + 1))
    points = curve_points(params, steps)
    log(f"BLER curves: {len(points)} points, stop rule {stop}, workers={workers}")
    rows = sweep(points, stop, seed)
    losses = loss_table(rows, params)

    write_csv(rows, outdir / "results.csv")
    write_csv(scan, outdir / "step_scan.csv")
    write_csv(design, outdir / "design_scan.csv")
    write_csv(losses, outdir / "losses.csv")
    plot_loss(losses, params, float(min(params["bler_targets"])), outdir / "fixed_point_loss.png")
    plot_bler(rows, params, outdir / "fixed_point_bler.png")
    plot_steps(scan, steps, params, outdir / "fixed_point_step.png")
    return summarize(design, losses, steps, params)
