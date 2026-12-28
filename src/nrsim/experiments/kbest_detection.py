"""Soft-output K-best against MMSE detection: transport block error rate over spatial multiplexing, and its price.

One trial is one slot carrying one transport block on all layers:

    payload -> DL-SCH coding -> scrambling -> 16QAM -> layers -> CP-OFDM -> MIMO TDL channel + AWGN
    -> MMSE or K-best detection (ideal CSI), max-log LLRs -> descrambling -> LDPC decoding, CRC checks

Every detector works on the same received slots, so the curves differ by the detector only.

Performance is the gain over MMSE: the difference of the SNRs needed for ``bler_target``. Complexity is counted, not timed:
real multiplications per received vector (``receiver.kbest.real_multiplications``). The matrix decomposition is left out
for both detectors, since a receiver does it once per channel estimate and not once per received vector.

Design study (``design`` in the config), at one SNR and again on common slots:
  * block error rate against K without sorting, with sorted QR, and with sorted QR of the MMSE-extended matrix;
  * the share of REs whose best candidate is the maximum-likelihood one (found by searching the full tree);
  * block error rate against the level at which LLRs are clipped, which is also the LLR of every bit on which all
    candidates agree.

Acceptance: in every scenario the largest K needs less SNR than MMSE; a larger K never needs more SNR (within
``gain_tolerance_db``); at the design point MMSE sorting does not make more errors than no sorting, summed over K;
and no wrong payload passes the CRCs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..coding import dlsch_coding, dlsch_decode, dlsch_encode
from ..modulation import bits_per_symbol
from ..nr import n_data_re, scrambling_sequence
from ..plotting import INK, INK_2, save, series_color
from ..receiver import KBest, linear_multiplications, real_multiplications, visited_nodes
from ..receiver.kbest import search_metrics
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..utils import esn0_db_to_n0
from .coded_fading import snr_at
from .ldpc_awgn import _MARKERS, _axes
from .mimo_detection import mimo_soft_bits, transmit_mimo_slot
from .ofdm_awgn import make_link

PREPROCESSING = {"QR": (False, False), "sorted QR": (True, False), "sorted MMSE-QR": (True, True)}     # (sort, mmse)
NO_CLIP = 1e6


def k_name(k: int) -> str:
    return f"K = {k}"


def send_block(params: dict, n0: float, rng: np.random.Generator) -> dict:
    """One slot with a coded transport block on all layers; adds what the decoder needs to the received slot."""
    (n_tx, n_rx), qm = params["antennas"], bits_per_symbol(params["modulation"])
    tb = dlsch_coding(int(params["tb"]["a"]), float(params["tb"]["target_rate"]))
    g = n_data_re(*make_link(params)) * qm * n_tx
    payload = rng.integers(0, 2, (1, tb.a), dtype=np.uint8)
    scrambling = scrambling_sequence(g)
    coded = dlsch_encode(tb, payload, g, qm, n_layers=n_tx)[0] ^ scrambling
    link = transmit_mimo_slot(params, n0, rng, n_tx, n_rx, params["correlation"], coded.astype(np.int8))
    return {**link, "tb": tb, "payload": payload, "sign": 1.0 - 2.0 * scrambling, "n_layers": n_tx}


def receive_block(link: dict, llr: np.ndarray, decoder: dict) -> tuple[bool, int]:
    """(block error as the CRCs see it, wrong payload bits) from the LLRs in code word order."""
    res = dlsch_decode(link["tb"], (llr * link["sign"])[None], link["m"], n_layers=link["n_layers"], **decoder)
    return not res.ok[0], int(np.count_nonzero(res.bits != link["payload"]))


def kbest_soft_bits(link: dict, n0: float, detector: KBest) -> np.ndarray:
    """One LLR per bit in code word order (layers run fastest over symbols, see ``nr.layer_map``)."""
    return detector(link["y"], link["H"], n0, link["pdsch"].modulation).reshape(-1)


def trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    n0 = float(esn0_db_to_n0(snr_db))
    link = send_block(params, n0, rng)
    out = {"bits": link["tb"].a, "blocks": 1, "bit_errors": 0}

    def count(name, llr):
        failed, wrong = receive_block(link, llr, params["decoder"])
        out[f"errors|{name}"] = int(failed)
        out["undetected"] = out.get("undetected", 0) + int(wrong > 0 and not failed)
        return failed, wrong

    if params["kind"] == "bler":
        count("MMSE", mimo_soft_bits(link, n0, "mmse"))
        for k in params["k_best"]:                                   # the last and largest one drives the stop rule
            failed, wrong = count(k_name(k), kbest_soft_bits(link, n0, KBest(k, llr_clip=params["llr_clip"])))
        out["block_errors"], out["bit_errors"] = int(failed), wrong
        return out

    out["block_errors"] = 0
    d, mod = params["design"], link["pdsch"].modulation
    count("MMSE", mimo_soft_bits(link, n0, "mmse"))
    some = rng.choice(link["y"].shape[0], int(d["ml_res_per_slot"]), replace=False)
    y, H = link["y"][some], link["H"][some]
    levels = 2 ** (link["m"] // 2)
    best = search_metrics(y, H, n0, mod, KBest(levels ** (2 * link["n_layers"] - 1))).min(axis=1)
    out["res"] = some.size
    for prep, (sort, mmse) in PREPROCESSING.items():
        for k in d["k_preprocessing"]:
            det = KBest(k, sort, mmse, NO_CLIP)
            llr = kbest_soft_bits(link, n0, det)
            clip = params["llr_clip"]
            count(f"{prep}|{k}", np.clip(llr, -clip, clip))
            out[f"ml|{prep}|{k}"] = int(np.sum(search_metrics(y, H, n0, mod, det).min(axis=1) <= best * (1 + 1e-9)))
            if prep == "sorted MMSE-QR" and k in d["k_clip"]:
                for c in d["clips"]:
                    count(f"clip|{k}|{c}", np.clip(llr, -c, c))
    return out


# --- tables and checks ------------------------------------------------------------------------

def tabulate(results, params: dict) -> list[dict]:
    rows = []
    for r in results:
        for name in ["MMSE"] + [k_name(k) for k in params["k_best"]]:
            e = int(r.extra[f"errors|{name}"])
            rows.append({"scenario": r.tags["scenario"], "detector": name, "snr_db": r.snr_db, "slots": r.blocks,
                         "block_errors": e, "bler": e / r.blocks})
    return rows


def tabulate_design(results, params: dict) -> tuple[list[dict], list[dict]]:
    d = params["design"]
    total = lambda key: sum(r.extra[key] for r in results)  # noqa: E731
    slots = sum(r.blocks for r in results)
    mmse = int(total("errors|MMSE"))
    prep = [{"preprocessing": p, "k": k, "slots": slots, "block_errors": int(total(f"errors|{p}|{k}")),
             "bler": total(f"errors|{p}|{k}") / slots, "bler_mmse": mmse / slots,
             "ml_found": total(f"ml|{p}|{k}") / total("res")} for p in PREPROCESSING for k in d["k_preprocessing"]]
    clip = [{"k": k, "llr_clip": c, "slots": slots, "block_errors": int(total(f"errors|clip|{k}|{c}")),
             "bler": total(f"errors|clip|{k}|{c}") / slots} for k in d["k_clip"] for c in d["clips"]]
    return prep, clip


def tradeoff(rows, params: dict) -> list[dict]:
    """SNR at the target, gain over MMSE and complexity for every scenario and detector."""
    target, min_err, mod = float(params["bler_target"]), int(params["min_errors_for_check"]), params["modulation"]
    out = []
    for sc in params["scenarios"]:
        n_tx, n_rx = sc["antennas"]
        at = lambda name: snr_at([(r["snr_db"], r["bler"], r["block_errors"]) for r in rows  # noqa: E731
                                  if r["scenario"] == sc["name"] and r["detector"] == name], target, min_err)
        ref = at("MMSE")
        out.append({"scenario": sc["name"], "detector": "MMSE", "k": 0, "snr_db": ref, "gain_db": 0.0, "nodes": 0,
                    "multiplications": linear_multiplications(n_tx, n_rx, mod)})
        for k in params["k_best"]:
            snr = at(k_name(k))
            out.append({"scenario": sc["name"], "detector": k_name(k), "k": k, "snr_db": snr, "gain_db": ref - snr,
                        "nodes": visited_nodes(k, n_tx, mod),
                        "multiplications": real_multiplications(k, n_tx, n_rx, mod)})
    return out


def summarize(trade, prep, clip, undetected: int, params: dict) -> dict:
    rnd = lambda x, n=2: round(float(x), n) if np.isfinite(x) else None  # noqa: E731
    tol, scenarios = float(params["gain_tolerance_db"]), {}
    gain_ok = order_ok = True
    for sc in params["scenarios"]:
        own = [t for t in trade if t["scenario"] == sc["name"]]
        gains = [t["gain_db"] for t in own if t["k"]]
        gain_ok &= bool(gains[-1] > 0)                                        # NaN fails
        known = [g for g in gains if np.isfinite(g)]
        order_ok &= all(b >= max(known[:i + 1]) - tol for i, b in enumerate(known[1:]))
        scenarios[sc["name"]] = {"snr_db": {t["detector"]: rnd(t["snr_db"]) for t in own},
                                 "gain_over_mmse_db": {t["detector"]: rnd(t["gain_db"]) for t in own if t["k"]},
                                 "multiplications": {t["detector"]: t["multiplications"] for t in own}}
    errors = {p: sum(r["block_errors"] for r in prep if r["preprocessing"] == p) for p in PREPROCESSING}
    prep_ok = errors["sorted MMSE-QR"] <= errors["QR"]
    d = params["design"]
    return {"bler_target": params["bler_target"], "scenarios": scenarios,
            "design_point": {"scenario": d["scenario"], "snr_db": d["snr_db"], "slots": prep[0]["slots"],
                             "bler_mmse": rnd(prep[0]["bler_mmse"], 4)},
            "bler_by_preprocessing": {p: {k_name(r["k"]): rnd(r["bler"], 4) for r in prep if r["preprocessing"] == p}
                                      for p in PREPROCESSING},
            "ml_vector_in_list": {p: {k_name(r["k"]): rnd(r["ml_found"], 4) for r in prep if r["preprocessing"] == p}
                                  for p in PREPROCESSING},
            "bler_by_llr_clip": {k_name(k): {f"{r['llr_clip']:g}": rnd(r["bler"], 4) for r in clip if r["k"] == k}
                                 for k in d["k_clip"]},
            "largest_k_beats_mmse": gain_ok, "gain_never_falls_with_k": bool(order_ok),
            "mmse_sorting_helps": bool(prep_ok), "undetected": int(undetected),
            "passed": bool(gain_ok and order_ok and prep_ok and undetected == 0)}


# --- figures ----------------------------------------------------------------------------------

def plot_bler(rows, params: dict, path):
    import matplotlib.pyplot as plt

    scs = params["scenarios"]
    n_cols = 2 if len(scs) > 1 else 1
    n_rows = -(-len(scs) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4.0 * n_rows), dpi=150, squeeze=False)
    target = float(params["bler_target"])
    for ax, sc in zip(axes.flat, scs):
        _axes(ax, "SNR per receive antenna (dB)", "Transport block error rate")
        for i, name in enumerate(["MMSE"] + [k_name(k) for k in params["k_best"]]):
            pts = sorted((r["snr_db"], r["bler"] or np.nan) for r in rows      # no errors: a gap, not a line across it
                         if r["scenario"] == sc["name"] and r["detector"] == name)
            ax.plot(*zip(*pts), color=INK if i == 0 else series_color(i - 1), linewidth=1.3,
                    linestyle="--" if i == 0 else "-", marker="x" if i == 0 else _MARKERS[i - 1], markersize=5,
                    markerfacecolor="white", markeredgewidth=1.3, label=name)
        ax.axhline(target, color=INK_2, linewidth=0.8, alpha=0.6)
        ax.set_ylim(2e-3, 1.2)
        ax.set_title(sc["name"].replace("x", "×", 1).replace(",", " correlation,"), loc="left", fontsize=10, color=INK)
    for ax in axes.flat[len(scs):]:
        ax.set_visible(False)
    axes[0][0].legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    fig.suptitle(f"K-best and MMSE detection, coded {params['modulation']} over CP-OFDM and "
                 f"{params['channel']['profile']}, ideal CSI", x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, path)


def plot_tradeoff(trade, params: dict, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=150)
    _axes(ax, "Real multiplications per received vector (matrix decomposition not included)",
          f"SNR gain over MMSE at BLER {params['bler_target']:g} (dB)", logy=False)
    ax.set_xscale("log")
    for i, sc in enumerate(params["scenarios"]):
        own = [t for t in trade if t["scenario"] == sc["name"]]
        pts = [t for t in own if t["k"] and np.isfinite(t["gain_db"])]
        ax.plot([own[0]["multiplications"]], [0.0], marker="*", markersize=11, color=INK_2, linestyle="none", zorder=4)
        if pts:
            ax.plot([t["multiplications"] for t in pts], [t["gain_db"] for t in pts], color=series_color(i),
                    linewidth=1.3, marker=_MARKERS[i], markersize=6, markerfacecolor="white", markeredgewidth=1.4,
                    label=sc["name"].replace("x", "×", 1))
    top = {}
    for t in trade:                       # label K once per antenna configuration, above its best curve
        if t["k"] and np.isfinite(t["gain_db"]):
            x = t["multiplications"]
            top[x] = max(top.get(x, (-np.inf, 0)), (t["gain_db"], t["k"]))
    for x, (g, k) in top.items():
        ax.annotate(f"K={k}", (x, g), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5, color=INK_2)
    ax.axhline(0.0, color=INK_2, linewidth=0.9, linestyle="--")
    ax.plot([], [], marker="*", markersize=10, color=INK_2, linestyle="none", label="MMSE")
    ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK_2)
    ax.set_title("What a larger K buys, and what it costs", loc="left", fontsize=11, color=INK)
    return save(fig, path)


def plot_design(prep, clip, params: dict, path):
    import matplotlib.pyplot as plt

    d = params["design"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=150, sharey=True)
    _axes(a1, "K", "Transport block error rate")
    _axes(a2, "Clipping level of the LLRs", "")
    ks = d["k_preprocessing"]
    for i, p in enumerate(PREPROCESSING):
        own = [r for r in prep if r["preprocessing"] == p]
        a1.plot([r["k"] for r in own], [r["bler"] or np.nan for r in own], color=series_color(i), linewidth=1.3,
                marker=_MARKERS[i], markersize=6, markerfacecolor="white", markeredgewidth=1.4, label=p)
    a1.set_xscale("log", base=2)
    a1.set_xticks(ks, [str(k) for k in ks])
    a1.set_title("Preprocessing decides how large K has to be", loc="left", fontsize=10, color=INK)
    for i, k in enumerate(d["k_clip"]):
        own = [r for r in clip if r["k"] == k]
        a2.plot([r["llr_clip"] for r in own], [r["bler"] or np.nan for r in own], color=series_color(3 + i),
                linewidth=1.3, marker=_MARKERS[i], markersize=6, markerfacecolor="white", markeredgewidth=1.4,
                label=k_name(k))
    a2.set_xscale("log")
    a2.set_xticks(d["clips"], [f"{c:g}" for c in d["clips"]])
    a2.minorticks_off()
    a2.set_title("How far to trust a bit on which all candidates agree", loc="left", fontsize=10, color=INK)
    if prep[0]["bler_mmse"] > 0:
        for ax in (a1, a2):
            ax.axhline(prep[0]["bler_mmse"], color=INK, linewidth=1.1, linestyle="--", label="MMSE detector")
    for ax in (a1, a2):
        ax.legend(loc="best", frameon=False, fontsize=8, labelcolor=INK_2)
    fig.suptitle(f"Design of the detector: {d['scenario'].replace('x', '×', 1)}, SNR {d['snr_db']:g} dB", x=0.01,
                 ha="left", fontsize=11, color=INK)
    return save(fig, path)


# --- run --------------------------------------------------------------------------------------

def build_points(params: dict) -> tuple[list, list]:
    """(BLER points, design points) for ``run_sweep``."""
    base = {k: v for k, v in params.items() if k not in ("scenarios", "design")}
    if list(params["k_best"]) != sorted(params["k_best"]):
        raise ValueError("k_best must be in rising order")
    own = {sc["name"]: {**base, **{k: sc[k] for k in ("antennas", "correlation", "tb")}} for sc in params["scenarios"]}
    points = [({**own[sc["name"]], "kind": "bler"}, float(x), {"scenario": sc["name"]})
              for sc in params["scenarios"] for x in sc["snr_db"]]
    d = params["design"]
    if d["scenario"] not in own:
        raise ValueError("design.scenario must name one of the scenarios")
    design = [({**own[d["scenario"]], "kind": "design", "design": d}, float(d["snr_db"]), {"batch": i})
              for i in range(int(d["batches"]))]
    return points, design


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params, seed = cfg["params"], int(cfg.get("seed", 0))
    stop = StopRule(**{**cfg.get("stop", {}), "count": "block"})
    if quick:
        stop = stop.scaled(0.1)
    points, design = build_points(params)
    per_batch = max(1, int(params["design"]["slots"]) // (10 if quick else 1) // len(design))
    log(f"{len(points)} points, stop rule {stop}; design study: {per_batch * len(design)} slots; workers={workers}")

    def progress(r):
        if "scenario" in r.tags:
            what = "  ".join(f"{r.extra[f'errors|{n}'] / r.blocks:.3f}"
                             for n in ["MMSE"] + [k_name(k) for k in params["k_best"]])
            log(f"  {r.tags['scenario']:>22s}  SNR={r.snr_db:5.1f} dB  BLER MMSE, K-best: {what}  "
                f"slots={r.trials} ({r.elapsed_s:.0f}s)")
        else:
            log(f"  design batch {r.tags['batch']}: {r.trials} slots ({r.elapsed_s:.0f}s)")

    results = run_sweep(trial, points, stop, seed=seed, workers=workers, progress=progress)
    fixed = StopRule(target_errors=1, min_trials=per_batch, max_trials=per_batch, count="block")
    studied = run_sweep(trial, design, fixed, seed=seed + 1, workers=workers, progress=progress)
    rows, (prep, clip) = tabulate(results, params), tabulate_design(studied, params)
    trade = tradeoff(rows, params)
    write_csv(rows, outdir / "results.csv")
    write_csv(trade, outdir / "tradeoff.csv")
    write_csv(prep, outdir / "preprocessing.csv")
    write_csv(clip, outdir / "llr_clip.csv")
    plot_bler(rows, params, outdir / "bler_kbest.png")
    plot_tradeoff(trade, params, outdir / "kbest_tradeoff.png")
    plot_design(prep, clip, params, outdir / "kbest_design.png")
    undetected = sum(r.extra["undetected"] for r in results + studied)
    return summarize(trade, prep, clip, undetected, params)
