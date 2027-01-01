"""Initial synchronisation: timing and CFO errors against SNR, and why the search needs a frequency grid.

One trial: three slots of a loaded carrier (random QPSK everywhere), an SS/PBCH block of a random cell in the middle slot, the
channel, a random delay of a fraction of a sample, a random CFO, noise. The receiver gets two slots that start at a random sample
and knows only the subcarrier spacing and the frequency position of the block.

Measured
  * detection: timing within half a cyclic prefix of the first path, CFO within half a subcarrier, N2 right. The RMS errors
    are taken over the detected blocks only, since a miss is an arbitrary number; read them next to the detection rate;
  * timing error against the first path, before (whole samples) and after interpolation;
  * how often the FFT window would start later than the first path even after moving it earlier by a few samples. Late windows
    contain the next symbol; early ones only use up cyclic prefix;
  * CFO error, and the cell identity from PSS and SSS.

References: the Cramer-Rao bound for the timing of the PSS, and the variance of the cyclic-prefix estimator. Both are for AWGN.

``cfo_scan`` repeats the PSS search alone at one low SNR for fixed offsets, with and without the frequency grid, on the same
signals.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import ofdm
from ..channel import TDLChannel, TDLModel, awgn
from ..channel.tdl import fractional_delay_filters
from ..nr import Carrier, map_ssb, ssb_first_subcarrier, ssb_grid
from ..nr.ssb import SSB_SC, SYNC_LENGTH, SYNC_START
from ..plotting import INK, INK_2, save, series_color
from ..receiver.sync import SyncConfig, filter_gain, pss_search, rotate, synchronize
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import cfo_cp_std, timing_crb
from ..utils import esn0_db_to_n0
from .mimo_detection import _axes

BACKOFFS = (0, 2, 4, 8, 16)
DELAY_HALF_LENGTH = 8


def make_carrier(params: dict) -> Carrier:
    return Carrier(mu=int(params.get("mu", 1)), n_rb=int(params.get("n_rb", 51)), n_fft=params.get("n_fft"))


def make_sync(params: dict) -> SyncConfig:
    return SyncConfig(**(params.get("sync", {}) or {}))


def channel_name(spec) -> str:
    return "AWGN" if spec == "AWGN" else f"{spec['profile']}, {spec['delay_spread_ns']:g} ns"


def propagate(x: np.ndarray, spec, carrier: Carrier, cfo: float, rng: np.random.Generator, lead: int) -> tuple[np.ndarray, float]:
    """A random fraction of a sample, the channel ``spec`` and a CFO. Returns the samples and the delay of the first path.

    The first ``lead`` samples are the run-in of the filters, for the caller to cut off.
    """
    fraction = float(rng.uniform(-0.5, 0.5))
    x = np.convolve(x, fractional_delay_filters(np.array([fraction]), DELAY_HALF_LENGTH)[0])[:x.size]
    delay = DELAY_HALF_LENGTH + fraction
    if spec != "AWGN":
        model = TDLModel(spec["profile"], float(spec["delay_spread_ns"]) * 1e-9, float(spec.get("max_doppler_hz", 10)))
        channel = TDLChannel(model, carrier.sample_rate, rng)
        if channel.max_lag + 2 * DELAY_HALF_LENGTH > lead:
            raise ValueError("the channel is longer than half an OFDM symbol")
        x = channel(x, t0=float(rng.uniform(0.0, 1.0))).y
        delay += channel.filter_delay
    return rotate(x, cfo, carrier.fft_size, first=float(rng.integers(carrier.fft_size))), delay


def received_signal(params: dict, n0: float, rng: np.random.Generator, cfo: float | None = None) -> dict:
    """Two slots of samples with one block inside, and the truth: timing of the first path, CFO, cell identity."""
    carrier, cfg = make_carrier(params), make_sync(params)
    cell = int(rng.integers(1008))
    if cfo is None:
        cfo = float(rng.uniform(-1, 1)) * float(params["cfo_range"])
    slots = []
    for i in range(3):
        shape = (carrier.n_sc, 14)
        grid = ((1 - 2 * rng.integers(0, 2, shape)) + 1j * (1 - 2 * rng.integers(0, 2, shape))) / np.sqrt(2)
        if i == 1:
            grid = map_ssb(grid, ssb_grid(cell, rng), carrier, cfg.start_symbol, cfg.rb_start)
        slots.append(ofdm.modulate(grid, carrier, 0))              # the slot of the block is slot 0 of a frame
    n = carrier.slot_samples(0)
    lead = carrier.fft_size // 2                                   # run-in for the channel filters, longer than any channel here
    start = int(rng.integers(lead, n))
    x = np.concatenate(slots)[start - lead:start + 2 * n]          # what follows only handles the part that is received

    x, delay = propagate(x, params["channel"], carrier, cfo, rng, lead)

    first = n + int(carrier.symbol_starts(0)[cfg.start_symbol] + carrier.cp_lengths(0)[cfg.start_symbol])
    return {"r": awgn(x[lead:], n0, rng), "carrier": carrier, "sync": cfg, "timing": first + delay - start,
            "cfo": cfo, "cell": cell}


def is_hit(link: dict, timing: float, cfo: float, n2: int) -> bool:
    half_cp = int(link["carrier"].cp_lengths(0)[1]) / 2
    return abs(timing - link["timing"]) <= half_cp and abs(cfo - link["cfo"]) <= 0.5 and n2 == link["cell"] % 3


def trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    n0 = float(esn0_db_to_n0(snr_db))
    if params["kind"] == "cfo_scan":
        link = received_signal(params, n0, rng, cfo=params["cfo"])
        out = {}
        for name, cfg in (("grid", link["sync"]), ("no_grid", SyncConfig(max_cfo=0.0))):
            lag, _, n2, _ = pss_search(link["r"], link["carrier"], cfg)
            out[name] = float(is_hit(link, lag, link["cfo"], n2))
        return {"block_errors": 0, "blocks": 1, **out}

    link = received_signal(params, n0, rng)
    res = synchronize(link["r"], link["carrier"], link["sync"])
    hit = is_hit(link, res.timing, res.cfo, res.n2)
    coarse, fine, df = res.coarse_timing - link["timing"], res.timing - link["timing"], res.cfo - link["cfo"]
    out = {"timing": fine, "timing_sq": fine**2, "coarse_sq": coarse**2, "cfo": df, "cfo_sq": df**2,
           "cfo_4": df**4, "timing_4": fine**4, "cell": float(res.cell_id == link["cell"])}
    out.update({f"late|{b}": float(fine - b > 0.5) for b in BACKOFFS})
    return {"block_errors": int(not hit), "blocks": 1, **{k: v if hit else 0.0 for k, v in out.items()}}


# --- references -------------------------------------------------------------------------------

def timing_bound(snr_db, carrier: Carrier) -> np.ndarray:
    """Cramer-Rao bound for the PSS, in samples."""
    return carrier.fft_size * timing_crb(np.arange(SYNC_LENGTH), SYNC_LENGTH * 10 ** (np.asarray(snr_db) / 10))


def cfo_reference(snr_db: float, carrier: Carrier, cfg: SyncConfig) -> float:
    """Theoretical error of the cyclic-prefix estimator for the loaded carrier, in subcarriers."""
    k0 = ssb_first_subcarrier(carrier, cfg.rb_start)
    k = np.arange(carrier.fft_size)
    gain = filter_gain(np.abs(k - k0 - (SSB_SC - 1) / 2) - SSB_SC / 2, cfg.filter_transition)
    block = ssb_grid(0, np.random.default_rng(0))
    symbols = []
    for i, cp in enumerate(carrier.cp_lengths(0)[cfg.start_symbol:cfg.start_symbol + 4]):
        power = (k < carrier.n_sc).astype(float)
        power[k0:k0 + SSB_SC] = np.abs(block[:, i]) ** 2
        symbols.append((max(1, int(round(cfg.cp_fraction * cp))), power))
    return cfo_cp_std(symbols, gain, carrier.fft_size, float(esn0_db_to_n0(snr_db)))


# --- tables and checks ------------------------------------------------------------------------

def tabulate(results, params: dict) -> list[dict]:
    carrier, cfg = make_carrier(params), make_sync(params)
    rows = []
    for r in results:
        hits = r.blocks - r.block_errors
        mean = lambda key: r.extra[key] / hits if hits else float("nan")  # noqa: E731
        rows.append({"channel": r.tags["channel"], "snr_db": r.snr_db, "blocks": r.blocks, "detected": hits,
                     "detection_rate": hits / r.blocks, "cell_id_rate": r.extra["cell"] / r.blocks,
                     "timing_mean": mean("timing"), "timing_rmse": np.sqrt(mean("timing_sq")),
                     "timing_rmse_whole_samples": np.sqrt(mean("coarse_sq")),
                     "timing_bound": float(timing_bound(r.snr_db, carrier)),
                     "cfo_mean_hz": mean("cfo") * carrier.scs_hz, "cfo_rmse_hz": np.sqrt(mean("cfo_sq")) * carrier.scs_hz,
                     "cfo_theory_hz": cfo_reference(r.snr_db, carrier, cfg) * carrier.scs_hz,
                     **{f"late_after_backoff_{b}": mean(f"late|{b}") for b in BACKOFFS}})
    return rows


def snr_for_detection(rows, channel: str, target: float) -> float:
    """SNR where the detection rate reaches ``target`` (linear interpolation); NaN if not bracketed."""
    pts = sorted((r["snr_db"], r["detection_rate"]) for r in rows if r["channel"] == channel)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < target <= y1:
            return float(x0 + (x1 - x0) * (target - y0) / (y1 - y0))
    return float("nan")


def summarize(rows, scan, params: dict) -> dict:
    lo, hi = params["check_snr_db"]
    tol = float(params["theory_tolerance"])
    rnd = lambda x, n=3: round(float(x), n) if np.isfinite(x) else None  # noqa: E731
    inside = [r for r in rows if r["channel"] == "AWGN" and lo <= r["snr_db"] <= hi]
    t_ratio = {r["snr_db"]: r["timing_rmse"] / r["timing_bound"] for r in inside}
    f_ratio = {r["snr_db"]: r["cfo_rmse_hz"] / r["cfo_theory_hz"] for r in inside}
    ratios = [*t_ratio.values(), *f_ratio.values()]
    theory_ok = bool(ratios) and all(abs(x - 1) <= tol for x in ratios)
    channels = list(dict.fromkeys(r["channel"] for r in rows))
    top = max(r["snr_db"] for r in rows)
    awgn_ok = bool(inside) and all(r["detection_rate"] == 1.0 for r in inside if r["snr_db"] >= 0)
    order_ok = all(r["cfo_rmse_hz"] >= 0.9 * r["cfo_theory_hz"] for r in rows if r["snr_db"] >= hi)
    grid_ok = all(s["with_grid"] >= s["without_grid"] - 0.05 for s in scan)
    far = [s for s in scan if abs(s["cfo"]) >= 1]
    lost_ok = bool(far) and all(s["without_grid"] < 0.5 * s["with_grid"] for s in far)
    best = {r["channel"]: r for r in rows if r["snr_db"] == top}
    return {"timing_rmse_over_bound": {f"{k:g} dB": rnd(v) for k, v in t_ratio.items()},
            "cfo_rmse_over_theory": {f"{k:g} dB": rnd(v) for k, v in f_ratio.items()}, "theory_tolerance": tol,
            "snr_db_for_90_percent_detection": {c: rnd(snr_for_detection(rows, c, 0.9), 2) for c in channels},
            f"at_{top:g}_db": {c: {"timing_mean_samples": rnd(best[c]["timing_mean"]),
                                   "timing_rmse_samples": rnd(best[c]["timing_rmse"]),
                                   "cfo_rmse_hz": rnd(best[c]["cfo_rmse_hz"], 1)} for c in channels},
            "awgn_always_detected_from_0_db": awgn_ok, "fading_never_beats_theory": bool(order_ok),
            "search_without_grid_fails_beyond_1_subcarrier": bool(grid_ok and lost_ok),
            "passed": bool(theory_ok and awgn_ok and order_ok and grid_ok and lost_ok)}


# --- figures ----------------------------------------------------------------------------------

def _curve(rows, channel, key, min_rate):
    return [(r["snr_db"], r[key]) for r in rows if r["channel"] == channel and r["detection_rate"] >= min_rate]


def plot_rmse(rows, params: dict, path):
    import matplotlib.pyplot as plt

    carrier, cfg = make_carrier(params), make_sync(params)
    min_rate = float(params["min_detection_rate_shown"])
    channels = list(dict.fromkeys(r["channel"] for r in rows))
    x = np.linspace(min(r["snr_db"] for r in rows), max(r["snr_db"] for r in rows), 41)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=150)
    _axes(a1, "SNR per resource element (dB)", "RMS timing error (samples)")
    _axes(a2, "SNR per resource element (dB)", "RMS CFO error (Hz)")
    a1.plot(x, timing_bound(x, carrier), color=INK_2, linestyle="--", linewidth=1.3, label="Cramér-Rao bound, AWGN")
    a2.plot(x, [cfo_reference(v, carrier, cfg) * carrier.scs_hz for v in x], color=INK_2, linestyle="--", linewidth=1.3,
            label="theory of the CP estimator, AWGN")
    for i, c in enumerate(channels):
        style = dict(color=series_color(i), marker="os^"[i], markersize=5, markerfacecolor="white", markeredgewidth=1.3,
                     linewidth=1.3, label=c)
        a1.plot(*zip(*_curve(rows, c, "timing_rmse", min_rate)), **style)
        a2.plot(*zip(*_curve(rows, c, "cfo_rmse_hz", min_rate)), **style)
    a1.plot(*zip(*_curve(rows, "AWGN", "timing_rmse_whole_samples", min_rate)), color=series_color(0), linestyle=":",
            linewidth=1.3, label="AWGN, whole samples only")
    a1.set_title(f"Timing (1 sample = {1e9 / carrier.sample_rate:.1f} ns)", loc="left", fontsize=10, color=INK)
    a2.set_title(f"Carrier frequency offset (subcarrier spacing {carrier.scs_hz / 1e3:g} kHz)", loc="left", fontsize=10,
                 color=INK)
    for ax in (a1, a2):
        ax.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    fig.suptitle(f"Synchronisation on one SS/PBCH block, detected blocks, points with a detection rate of at least "
                 f"{100 * min_rate:g} %", x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, path)


def plot_detection(rows, scan, params: dict, path):
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=150, sharey=True)
    _axes(a1, "SNR per resource element (dB)", "Detection rate", logy=False)
    _axes(a2, "Carrier frequency offset (subcarriers)", "", logy=False)
    for i, c in enumerate(dict.fromkeys(r["channel"] for r in rows)):
        style = dict(color=series_color(i), markersize=5, markerfacecolor="white", markeredgewidth=1.3, linewidth=1.3)
        a1.plot(*zip(*_curve(rows, c, "detection_rate", 0.0)), marker="os^"[i], label=c, **style)
        a1.plot(*zip(*_curve(rows, c, "cell_id_rate", 0.0)), linestyle=":", color=series_color(i), linewidth=1.3)
    a1.plot([], [], color=INK_2, linestyle=":", linewidth=1.3, label="cell identity right as well")
    for i, (key, name) in enumerate((("with_grid", "PSS search on a grid of half subcarriers"),
                                     ("without_grid", "PSS search at zero offset only"))):
        a2.plot([s["cfo"] for s in scan], [s[key] for s in scan], color=series_color(3 + i), marker="Dv"[i], markersize=5,
                markerfacecolor="white", markeredgewidth=1.3, linewidth=1.3, label=name)
    a1.set_ylim(-0.02, 1.04)
    a1.set_title(f"Offset uniform within ±{params['cfo_range']:g} subcarriers", loc="left", fontsize=10, color=INK)
    a2.set_title(f"AWGN, SNR {params['cfo_scan']['snr_db']:g} dB, PSS search only", loc="left", fontsize=10, color=INK)
    a1.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK_2)
    a2.legend(loc="center right", frameon=False, fontsize=8, labelcolor=INK_2)
    fig.suptitle("How often the block is found: timing within half a cyclic prefix, right PSS, right CFO", x=0.01, ha="left",
                 fontsize=11, color=INK)
    return save(fig, path)


# --- run --------------------------------------------------------------------------------------

def build_points(params: dict) -> list[tuple[dict, float, dict]]:
    base = {k: v for k, v in params.items() if k not in ("channels", "snr_db", "cfo_scan")}
    points = [({**base, "kind": "snr", "channel": c}, float(x), {"kind": "snr", "channel": channel_name(c)})
              for c in params["channels"] for x in params["snr_db"]]
    s = params["cfo_scan"]
    return points + [({**base, "kind": "cfo_scan", "channel": "AWGN", "cfo": float(e)}, float(s["snr_db"]),
                      {"kind": "cfo_scan", "cfo": float(e)}) for e in s["cfo"]]


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    blocks = max(2, int(params["blocks"]) // (10 if quick else 1))
    stop = StopRule(target_errors=blocks + 1, min_trials=blocks, max_trials=blocks, count="block")     # a fixed number
    points = build_points(params)
    log(f"{len(points)} points of {blocks} blocks, workers={workers}")

    def progress(r):
        if r.tags["kind"] == "snr":
            what = f"{r.tags['channel']:>14s}  SNR={r.snr_db:5.1f} dB  detected {1 - r.bler:.3f}"
        else:
            what = f"CFO {r.tags['cfo']:5.2f}  grid {r.extra['grid'] / r.blocks:.3f}  no grid {r.extra['no_grid'] / r.blocks:.3f}"
        log(f"  {what}  ({r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=int(cfg.get("seed", 0)), workers=workers, progress=progress)
    rows = tabulate([r for r in results if r.tags["kind"] == "snr"], params)
    scan = [{"cfo": r.tags["cfo"], "snr_db": r.snr_db, "blocks": r.blocks, "with_grid": r.extra["grid"] / r.blocks,
             "without_grid": r.extra["no_grid"] / r.blocks} for r in results if r.tags["kind"] == "cfo_scan"]
    write_csv(rows, outdir / "results.csv")
    write_csv(scan, outdir / "cfo_scan.csv")
    plot_rmse(rows, params, outdir / "sync_rmse.png")
    plot_detection(rows, scan, params, outdir / "sync_detection.png")
    return summarize(rows, scan, params)
