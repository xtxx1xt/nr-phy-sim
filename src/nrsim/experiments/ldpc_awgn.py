"""LDPC-coded QPSK over AWGN: block error rate against the finite-blocklength limit.

Chain per code word (38.212 Sections 5.3.2 and 5.4.2, one code block):

    K' bits -> BG2 encoder (or BG1, ``bg: 1``) -> rate matching (rv 0, bit interleaving) -> QPSK -> AWGN
            -> exact LLRs -> rate recovery -> layered decoder -> K' bits

The reference curve is the normal approximation (``theory.bler_normal_approx``) for the same
(n = E, k = K'): the block error rate of the best code of that length and rate, which no code can
beat by more than its approximation error. A good LDPC code sits a fraction of a dB to its right.

All decoders of a code run on the *same* code words and noise (common random numbers), so their
differences come from the algorithm alone. The stop rule counts the block errors of the first
decoder listed. Recorded per point and decoder: bit and block errors, average iterations, and
undetected errors (all parity checks satisfied but information bits wrong). Of those, ``missed_crc16``
counts the ones a CRC16 at the end of the K' bits would miss too; the CRC is linear, so this depends
on the error pattern only and needs no CRC in the simulated data (see ``coding.crc``).

Acceptance at the target BLER (default 1e-2), from log-linear interpolation between points:
  * the first decoder (BP) is between ``na_gap_min_db`` and ``na_gap_max_db`` from the normal
    approximation, for every code;
  * a decoder with ``max_loss_db`` loses no more than that against the first decoder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..channel import awgn
from ..coding import FixedPoint, crc_check, decode, encode, ldpc_code, rate_match, rate_recover
from ..modulation import bits_per_symbol, demodulate, modulate
from ..plotting import INK, INK_2, save, series_color
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import bler_normal_approx, esn0_for_bler_normal_approx
from ..utils import esn0_db_to_n0

DECODERS = {
    "BP (sum-product)": {"algorithm": "bp"},
    "normalised min-sum, α = 0.75": {"algorithm": "nms", "alpha": 0.75},
    "offset min-sum, β = 0.5": {"algorithm": "oms", "beta": 0.5},
    "min-sum": {"algorithm": "ms"},
}
_MARKERS = ["o", "s", "^", "D", "v", "P"]


def resolve_decoders(entries) -> dict:
    """List of preset names or ``{name, algorithm, ...}`` dicts -> ordered {name: spec}."""
    out = {}
    for e in entries:
        if isinstance(e, str):
            out[e] = dict(DECODERS[e])
        else:
            spec = dict(e)
            name = spec.pop("name")
            out[name] = {**DECODERS.get(name, {}), **spec}     # a preset name may add e.g. max_loss_db
    return out


def code_of(code_cfg: dict):
    return ldpc_code(int(code_cfg["k_info"]), bg=int(code_cfg.get("bg", 2)))


def code_rate(code_cfg: dict) -> float:
    return code_cfg["k_info"] / code_cfg["e"]


def esn0_from_ebn0(ebn0_db, code_cfg: dict, modulation: str) -> np.ndarray:
    return np.asarray(ebn0_db, dtype=float) + 10 * np.log10(bits_per_symbol(modulation) * code_rate(code_cfg))


def trial(params: dict, ebn0_db: float, rng: np.random.Generator) -> dict:
    cc, mod = params["code"], params["modulation"]
    code = code_of(cc)
    qm, e, b = bits_per_symbol(mod), int(cc["e"]), int(params["codewords_per_trial"])
    bits = rng.integers(0, 2, (b, code.k_info), dtype=np.uint8)
    tx = rate_match(code, encode(code, bits), e, rv=0, qm=qm)
    n0 = float(esn0_db_to_n0(esn0_from_ebn0(ebn0_db, cc, mod)))
    y = awgn(modulate(tx.reshape(-1), mod), n0, rng)
    llr = demodulate(y, mod, n0, "logmap").reshape(b, e)
    dec_in = rate_recover(code, llr, rv=0, qm=qm)

    out = {}
    for i, (name, spec) in enumerate(params["decoders"].items()):
        res = decode(code, dec_in, max_iter=int(spec.get("max_iter", params.get("max_iter", 20))),
                     fixed=FixedPoint(**spec["fixed"]) if spec.get("fixed") else None,
                     **{k: spec[k] for k in ("algorithm", "alpha", "beta") if k in spec})
        wrong = res.info_bits != bits
        blk = wrong.any(axis=1)
        counts = {"bit_errors": int(wrong.sum()), "bits": int(wrong.size),
                  "block_errors": int(blk.sum()), "blocks": b}
        if i == 0:
            out.update(counts)
        for k, v in counts.items():
            out[f"{name}|{k}"] = v
        out[f"{name}|iterations"] = int(res.iterations.sum())
        undetected = blk & res.valid
        out[f"{name}|undetected"] = int(undetected.sum())
        out[f"{name}|missed_crc16"] = int(crc_check(wrong[undetected], "16").sum())
    return out


def build_points(params: dict) -> list[tuple[dict, float, dict]]:
    points = []
    default_dec = params.get("decoders", ["BP (sum-product)"])
    for cc in params["codes"]:
        label = cc.get("name") or f"K'={cc['k_info']}, R={code_rate(cc):.2f}"
        p = {k: v for k, v in params.items() if k not in ("codes", "decoders")}
        p["code"] = {k: cc[k] for k in ("k_info", "e", "bg") if k in cc}
        p["decoders"] = resolve_decoders(cc.get("decoders", default_dec))
        for snr in cc["ebn0_db"]:
            points.append((p, float(snr), {"code": label}))
    return points


def tabulate(results, points, modulation: str) -> list[dict]:
    rows = []
    for r, (p, _, _) in zip(results, points):
        cc = p["code"]
        code = code_of(cc)
        esn0 = float(esn0_from_ebn0(r.snr_db, cc, modulation))
        na = float(bler_normal_approx(esn0, int(cc["e"]), int(cc["k_info"]), modulation))
        for name in p["decoders"]:
            g = lambda k: r.extra.get(f"{name}|{k}", 0.0)  # noqa: E731
            blocks = g("blocks")
            rows.append({
                "code": r.tags["code"], "k_info": code.k_info, "e": int(cc["e"]), "bg": code.bg, "zc": code.zc,
                "rate": round(code.k_info / int(cc["e"]), 4), "decoder": name,
                "ebn0_db": r.snr_db, "esn0_db": round(esn0, 4),
                "block_errors": int(g("block_errors")), "blocks": int(blocks),
                "bler": g("block_errors") / blocks if blocks else float("nan"),
                "bit_errors": int(g("bit_errors")), "ber": g("bit_errors") / g("bits") if blocks else float("nan"),
                "avg_iterations": g("iterations") / blocks if blocks else float("nan"),
                "undetected": int(g("undetected")), "missed_crc16": int(g("missed_crc16")),
                "bler_normal_approx": na,
                "trials": r.trials, "stopped_by": r.stopped_by,
            })
    return rows


def snr_at_bler(rows, code: str, decoder: str, target: float, min_errors: int) -> float:
    """Eb/N0 where BLER crosses ``target``, log-linear between the two bracketing points.

    The point above the target needs ``min_errors`` block errors, the one below a quarter of that
    (it is the deeper, more expensive point and moves the result less).
    """
    pts = sorted((r["ebn0_db"], r["bler"], r["block_errors"]) for r in rows
                 if r["code"] == code and r["decoder"] == decoder)
    for (x0, y0, n0), (x1, y1, n1) in zip(pts, pts[1:]):
        if y0 >= target > y1 and n0 >= min_errors and n1 >= max(1, min_errors // 4):
            t = (np.log10(y0) - np.log10(target)) / (np.log10(y0) - np.log10(y1))
            return float(x0 + t * (x1 - x0))
    return float("nan")


def summarize(rows, params: dict, points) -> dict:
    target = float(params.get("bler_target", 1e-2))
    min_err = int(params.get("min_errors_for_check", 20))
    lo, hi = float(params.get("na_gap_min_db", 0.0)), float(params.get("na_gap_max_db", 1.0))
    mod = params["modulation"]
    seen, codes = set(), []
    for p, _, tags in points:
        if tags["code"] not in seen:
            seen.add(tags["code"])
            codes.append((tags["code"], p))
    out, passed = {"bler_target": target, "codes": {}}, True
    for label, p in codes:
        cc = p["code"]
        es_na = esn0_for_bler_normal_approx(target, int(cc["e"]), int(cc["k_info"]), mod)
        eb_na = es_na - 10 * np.log10(bits_per_symbol(mod) * code_rate(cc))
        names = list(p["decoders"])
        at = {n: snr_at_bler(rows, label, n, target, min_err) for n in names}
        gap = at[names[0]] - eb_na
        ok = bool(np.isfinite(gap) and lo <= gap <= hi)
        entry = {"zc": code_of(cc).zc,
                 "ebn0_normal_approx_db": round(float(eb_na), 3),
                 "ebn0_db": {n: (round(v, 3) if np.isfinite(v) else None) for n, v in at.items()},
                 f"{names[0]}_gap_to_normal_approx_db": round(float(gap), 3) if np.isfinite(gap) else None,
                 "undetected_errors": int(sum(r["undetected"] for r in rows if r["code"] == label)),
                 "undetected_errors_missed_by_crc16": int(sum(r["missed_crc16"] for r in rows if r["code"] == label))}
        for n in names[1:]:
            loss = at[n] - at[names[0]]
            entry[f"loss_vs_{names[0]}_db|{n}"] = round(float(loss), 3) if np.isfinite(loss) else None
            limit = p["decoders"][n].get("max_loss_db")
            if limit is not None:
                ok &= bool(np.isfinite(loss) and loss <= float(limit))
        entry["passed"] = ok
        passed &= ok
        out["codes"][label] = entry
    out["na_gap_window_db"] = [lo, hi]
    out["passed"] = bool(passed)
    return out


# ---------------------------------------------------------------------------------- figures


def _axes(ax, xlabel, ylabel, logy=True):
    from ..plotting import AXIS, GRID

    if logy:
        ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", color=GRID, linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, which="both")
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)


def _na_curve(ax, cc, mod, x, color, label=None):
    es = esn0_from_ebn0(x, cc, mod)
    ax.plot(x, bler_normal_approx(es, int(cc["e"]), int(cc["k_info"]), mod), color=color,
            linewidth=1.3, linestyle="--", alpha=0.8, label=label)


def plot_rates(rows, points, mod, path, y_floor=1e-4):
    """One colour per code, BP as circles, the second decoder as squares, normal approximation dashed."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=150)
    _axes(ax, "Eb/N0 (dB)", "Block error rate")
    ax.set_title("5G LDPC (BG2) + QPSK in AWGN, K' = 1024: BLER vs. finite-blocklength limit",
                 color=INK, loc="left", fontsize=10)
    codes, decs = [], None
    for p, _, tags in points:
        if tags["code"] not in [c for c, _ in codes]:
            codes.append((tags["code"], p))
    for ci, (label, p) in enumerate(codes):
        color = series_color(ci)
        names = list(p["decoders"])[:2]
        decs = decs or names
        xs_all = sorted({r["ebn0_db"] for r in rows if r["code"] == label})
        _na_curve(ax, p["code"], mod, np.linspace(xs_all[0] - 1.0, xs_all[-1], 200), color)
        for di, n in enumerate(names):
            pts = [r for r in rows if r["code"] == label and r["decoder"] == n and r["block_errors"] > 0]
            ax.plot([r["ebn0_db"] for r in pts], [r["bler"] for r in pts], color=color, linewidth=1.0,
                    marker=_MARKERS[di], markersize=5, markerfacecolor="white", markeredgewidth=1.4,
                    label=label if di == 0 else None)
    ax.set_ylim(y_floor, 1.0)
    key = [Line2D([], [], color=INK_2, linewidth=1.3, linestyle="--", label="normal approximation (best code)")]
    key += [Line2D([], [], color=INK_2, linewidth=1.0, marker=_MARKERS[i], markerfacecolor="white",
                   label=n) for i, n in enumerate(decs or [])]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + key, labels + [h.get_label() for h in key], loc="lower left", frameon=False,
              fontsize=8, labelcolor=INK_2)
    return save(fig, path)


def plot_decoders(rows, points, mod, code_label, path, y_floor=1e-4):
    """BLER and average iterations of every decoder for one code."""
    import matplotlib.pyplot as plt

    p = next(p for p, _, t in points if t["code"] == code_label)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.4), dpi=150)
    _axes(a1, "Eb/N0 (dB)", "Block error rate")
    _axes(a2, "Eb/N0 (dB)", "Average iterations (max %d)" % int(p.get("max_iter", 20)), logy=False)
    fig.suptitle(f"Layered LDPC decoders on the same code words, {code_label}", color=INK,
                 x=0.01, ha="left", fontsize=10)
    xs = sorted({r["ebn0_db"] for r in rows if r["code"] == code_label})
    _na_curve(a1, p["code"], mod, np.linspace(xs[0] - 0.5, xs[-1], 200), INK_2, "normal approximation")
    for i, n in enumerate(p["decoders"]):
        c = series_color(i)
        pts = [r for r in rows if r["code"] == code_label and r["decoder"] == n]
        nz = [r for r in pts if r["block_errors"] > 0]
        a1.plot([r["ebn0_db"] for r in nz], [r["bler"] for r in nz], color=c, linewidth=1.0,
                marker=_MARKERS[i], markersize=5, markerfacecolor="white", markeredgewidth=1.4, label=n)
        a2.plot([r["ebn0_db"] for r in pts], [r["avg_iterations"] for r in pts], color=c, linewidth=1.0,
                marker=_MARKERS[i], markersize=5, markerfacecolor="white", markeredgewidth=1.4)
    a1.set_ylim(y_floor, 1.0)
    a2.set_ylim(0, int(p.get("max_iter", 20)) + 1)
    a1.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    return save(fig, path)


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    stop = StopRule(**{**cfg.get("stop", {}), "count": "block"})
    if quick:
        stop = stop.scaled(0.1)
    points = build_points(params)
    log(f"{len(points)} points, stop rule {stop}, workers={workers}")

    def progress(r):
        log(f"  {r.tags['code']:>22s}  Eb/N0={r.snr_db:5.2f} dB  BLER={r.bler:.3e}  "
            f"block errors={r.block_errors:<5d} trials={r.trials:<4d} ({r.stopped_by}, {r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=int(cfg.get("seed", 0)), workers=workers, progress=progress)
    mod = params["modulation"]
    rows = tabulate(results, points, mod)
    write_csv(rows, outdir / "results.csv")
    plot_rates(rows, points, mod, outdir / "bler_ldpc_awgn.png")
    decoder_code = params.get("decoder_figure_code") or points[0][2]["code"]
    plot_decoders(rows, points, mod, decoder_code, outdir / "bler_ldpc_decoders.png")
    return summarize(rows, params, points)
