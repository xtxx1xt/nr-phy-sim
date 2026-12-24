"""Transport blocks through the complete PDSCH link: DL-SCH coding, CP-OFDM, TDL fading, receiver.

One trial is one slot carrying one transport block:

    payload -> DL-SCH coding (38.212 Section 7.2) -> scrambling (38.211 Section 7.3.1.1) -> QAM -> resource grid
    with DM-RS -> CP-OFDM -> TDL channel + AWGN -> OFDM demodulation -> channel estimate -> one-tap equaliser
    -> log-MAP LLRs -> descrambling -> rate recovery, LDPC decoding, CRC checks

Every receiver decodes the *same* slots, channels and noise, so the curves differ by algorithm only.

Reference. The channel hardly changes within a slot, so coding cannot average over time: a slot whose
channel cannot carry the block is lost whatever the code (outage). For the channel each trial drew, the
normal approximation over parallel channels (``theory.bler_parallel_channels``) gives the block error rate
of a very good code of the same length with the same demapper. Its mean over the trials is compared with the
errors counted on the same channels, so the luck of the fades cancels in the gap and what remains is the
loss of the code and its decoder.

Receivers with an estimated channel pass N0 / |H_hat|^2 to the demapper as if H_hat were exact: the
estimation error is not added to the noise variance.

Two code blocks of one slot see (nearly) the same fades, so they fail together. ``bler_if_independent`` =
1 - (1 - BLER_CB)^C, exact in AWGN (``tb_awgn`` experiment), is recorded to show by how much it is off here.

Acceptance, all at ``bler_target``: with ideal CSI the gap to the reference is within [0, ``max_gap_db``] in
every scenario; the SNR needed falls as the delay spread grows (frequency diversity); no receiver
needs less SNR than ideal CSI; and no wrong payload passes the CRCs at any point.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from ..coding import dlsch_coding, dlsch_decode, dlsch_encode, rate_matched_sizes
from ..modulation import bits_per_symbol
from ..nr import extract_data, n_data_re, scrambling_sequence
from ..plotting import INK, INK_2, save, series_color
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import bler_parallel_channels
from ..utils import db2lin, esn0_db_to_n0
from .ce_compare import resolve_receivers
from .ldpc_awgn import _MARKERS, _axes
from .ofdm_awgn import make_link
from .ofdm_fading import estimate_channel, make_channel_model, soft_bits, transmit_slot


def link_coding(params: dict):
    """(transport block coding, G, Q_m, coded bits per code block) of the configured allocation."""
    carrier, pdsch = make_link(params)
    qm = bits_per_symbol(pdsch.modulation)
    g = n_data_re(carrier, pdsch) * qm
    tb = dlsch_coding(int(params["tb"]["a"]), float(params["tb"]["target_rate"]))
    return tb, g, qm, rate_matched_sizes(g, tb.seg.c, qm)


def trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    tb, g, qm, sizes = link_coding(params)
    n0 = float(esn0_db_to_n0(snr_db))
    payload = rng.integers(0, 2, (1, tb.a), dtype=np.uint8)
    scrambling = scrambling_sequence(g)
    link = transmit_slot(params, n0, rng, dlsch_encode(tb, payload, g, qm)[0] ^ scrambling)

    h = extract_data(link["H"], link["carrier"], link["pdsch"])
    out = {"bits": tb.a, "blocks": 1,
           "expected_block_errors": bler_parallel_channels(np.abs(h) ** 2 / n0, sizes, tb.seg.k_prime,
                                                           params["modulation"])}
    for i, (name, rx) in enumerate(resolve_receivers(params["receivers"]).items()):
        llr = soft_bits(link, estimate_channel(link, rx, n0), n0, params.get("equalizer", "zf"), "logmap")
        res = dlsch_decode(tb, (llr * (1.0 - 2.0 * scrambling))[None], qm,
                           algorithm=params.get("algorithm", "bp"), max_iter=int(params.get("max_iter", 20)))
        wrong = int(np.count_nonzero(res.bits != payload))
        failed = int(not res.ok[0])                      # a NACK is a block error
        if i == 0:                                       # the first receiver drives the stop rule
            out["bit_errors"], out["block_errors"] = wrong, failed
        out[f"errors|{name}"] = failed
        out[f"cb_errors|{name}"] = int((~res.cb_ok).sum())
        out[f"undetected|{name}"] = int(wrong > 0 and not failed)
        out[f"iterations|{name}"] = int(res.iterations.sum())
    return out


def awgn_limit_db(params: dict, target: float) -> float:
    """Es/N0 at which the reference reaches ``target`` without fading (all |H| = 1)."""
    tb, g, qm, sizes = link_coding(params)
    f = lambda x: np.log(max(bler_parallel_channels(np.full(g // qm, db2lin(x)), sizes, tb.seg.k_prime,  # noqa: E731
                                                    params["modulation"]), 1e-300) / target)
    return float(brentq(f, -10.0, 40.0, xtol=1e-4))


def build_points(params: dict) -> list[tuple[dict, float, dict]]:
    points = []
    for sc in params["scenarios"]:
        p = {k: v for k, v in params.items() if k not in ("scenarios", "csi_scenario")}
        p["channel"] = sc["channel"]
        points += [(p, float(x), {"scenario": sc["name"]}) for x in sc["snr_db"]]
    return points


def tabulate(results, params: dict) -> list[dict]:
    c, rows = link_coding(params)[0].seg.c, []
    for r in results:
        for name in resolve_receivers(params["receivers"]):
            p_cb = r.extra[f"cb_errors|{name}"] / (c * r.blocks)
            rows.append({"scenario": r.tags["scenario"], "receiver": name, "snr_db": r.snr_db, "slots": r.blocks,
                         "block_errors": int(r.extra[f"errors|{name}"]),
                         "bler": r.extra[f"errors|{name}"] / r.blocks,
                         "bler_reference": r.extra["expected_block_errors"] / r.blocks,
                         "cb_bler": p_cb, "bler_if_independent": 1.0 - (1.0 - p_cb) ** c,
                         "undetected": int(r.extra[f"undetected|{name}"]),
                         "avg_iterations": r.extra[f"iterations|{name}"] / (c * r.blocks),
                         "stopped_by": r.stopped_by})
    return rows


def snr_at(points, target: float, min_errors: float = 0) -> float:
    """SNR where a BLER curve crosses ``target``; log-linear. ``points``: (snr_db, bler, errors) tuples.

    Both bracketing points need errors: ``min_errors`` above the target, a quarter of that below. NaN otherwise.
    """
    pts = sorted(points)
    for (x0, y0, n0), (x1, y1, n1) in zip(pts, pts[1:]):
        if y0 >= target > y1 > 0 and n0 >= min_errors and n1 >= min_errors / 4:
            return float(x0 + (x1 - x0) * np.log(y0 / target) / np.log(y0 / y1))
    return float("nan")


def summarize(rows, params: dict) -> dict:
    target, min_err = float(params["bler_target"]), int(params.get("min_errors_for_check", 20))
    names = list(resolve_receivers(params["receivers"]))
    rnd = lambda x, n=2: round(float(x), n) if np.isfinite(x) else None  # noqa: E731
    tb, g, _, _ = link_coding(params)
    out = {"bler_target": target, "payload_bits": tb.a, "coded_bits": g, "bg": tb.bg, "code_blocks": tb.seg.c,
           "k_prime": tb.seg.k_prime, "awgn_reference_snr_db": rnd(awgn_limit_db(params, target)), "scenarios": {}}
    gaps_ok, best_ok, needed = True, True, []
    for sc in params["scenarios"]:
        own = {n: [r for r in rows if r["scenario"] == sc["name"] and r["receiver"] == n] for n in names}
        at = {n: snr_at([(r["snr_db"], r["bler"], r["block_errors"]) for r in own[n]], target, min_err)
              for n in names}
        ref = snr_at([(r["snr_db"], r["bler_reference"], np.inf) for r in own[names[0]]], target)
        gap = at[names[0]] - ref
        gaps_ok &= bool(0 <= gap <= float(params["max_gap_db"]))
        best_ok &= all(at[n] >= at[names[0]] for n in names[1:])
        needed.append(at[names[0]])
        near = min(own[names[0]], key=lambda r: abs(np.log(max(r["bler"], 1e-9) / target)))
        out["scenarios"][sc["name"]] = {
            "snr_db": {n: rnd(at[n]) for n in names}, "reference_snr_db": rnd(ref), "gap_db": rnd(gap),
            "penalty_vs_first_db": {n: rnd(at[n] - at[names[0]]) for n in names[1:]},
            "near_target": {k: rnd(near[k], 4) for k in ("snr_db", "bler", "cb_bler", "bler_if_independent")}}
    diversity = bool(np.all(np.diff(needed) < 0))
    undetected = sum(r["undetected"] for r in rows)
    out.update(gaps_within_limits=gaps_ok, snr_falls_with_delay_spread=diversity, ideal_csi_never_beaten=bool(best_ok),
               undetected=int(undetected), passed=bool(gaps_ok and diversity and best_ok and undetected == 0))
    return out


def plot(rows, params: dict, path):
    """Left: ideal CSI at every delay spread against the reference. Right: every receiver in one scenario."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = list(resolve_receivers(params["receivers"]))
    shown = params.get("csi_scenario", params["scenarios"][0]["name"])
    target = float(params["bler_target"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=150, sharey=True)
    _axes(a1, "SNR per RE, Es/N0 (dB)", "Transport block error rate")
    _axes(a2, "SNR per RE, Es/N0 (dB)", "")

    def curve(ax, scenario, name, color, marker, label):
        pts = sorted((r["snr_db"], r["bler"]) for r in rows
                     if r["scenario"] == scenario and r["receiver"] == name and r["block_errors"] > 0)
        if pts:
            ax.plot(*zip(*pts), color=color, linewidth=1.2, marker=marker, markersize=6, markerfacecolor="white",
                    markeredgewidth=1.4, label=label)

    def reference(ax, scenario, color):
        pts = sorted((r["snr_db"], r["bler_reference"]) for r in rows
                     if r["scenario"] == scenario and r["receiver"] == names[0])
        ax.plot(*zip(*pts), color=color, linewidth=1.3, linestyle="--", alpha=0.8)

    for i, sc in enumerate(params["scenarios"]):
        reference(a1, sc["name"], series_color(i))
        curve(a1, sc["name"], names[0], series_color(i), _MARKERS[i], f"delay spread {sc['name']}")
    tb, g, qm, sizes = link_coding(params)
    x0 = awgn_limit_db(params, target)
    x = np.linspace(x0 - 1.5, x0 + 1.0, 60)
    a1.plot(x, [bler_parallel_channels(np.full(g // qm, db2lin(v)), sizes, tb.seg.k_prime, params["modulation"])
                for v in x], color=INK_2, linewidth=1.3, linestyle=":")
    key = [Line2D([], [], color=INK_2, linewidth=1.3, linestyle="--", label="limit for the channels drawn"),
           Line2D([], [], color=INK_2, linewidth=1.3, linestyle=":", label="limit without fading (AWGN)")]
    handles, labels = a1.get_legend_handles_labels()
    a1.legend(handles + key, labels + [k.get_label() for k in key], loc="upper right", frameon=False, fontsize=8,
              labelcolor=INK_2)
    a1.set_title(f"{names[0]}", color=INK, loc="left", fontsize=10)

    for i, n in enumerate(names):                     # colours of the left panel mean delay spreads: use others
        curve(a2, shown, n, INK if i == 0 else series_color(3 + i), _MARKERS[i], n)
    a2.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    a2.set_title(f"Delay spread {shown}: channel known or estimated", color=INK, loc="left", fontsize=10)
    for ax in (a1, a2):
        ax.axhline(target, color=INK_2, linewidth=0.8, alpha=0.6)
    a1.set_ylim(3e-3, 1.0)
    profile = params["scenarios"][0]["channel"].get("profile", "TDL-C")
    fig.suptitle(f"Coded PDSCH over CP-OFDM and {profile}: {params['modulation']}, {tb.a} payload bits in {g} coded "
                 f"bits, {params.get('algorithm', 'bp').upper()}", x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, path)


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    stop = StopRule(**{**cfg.get("stop", {}), "count": "block"})
    if quick:
        stop = stop.scaled(0.1)
    points = build_points(params)
    tb, g, _, _ = link_coding(params)
    log(f"A = {tb.a}, G = {g}, BG{tb.bg}, C = {tb.seg.c}, K' = {tb.seg.k_prime}, Z_c = {tb.seg.code.zc}")
    for sc in params["scenarios"]:
        log(f"scenario '{sc['name']}': {make_channel_model(sc)}")
    log(f"{len(points)} points, stop rule {stop}, workers={workers}")

    def progress(r):
        log(f"  {r.tags['scenario']:>10s}  SNR={r.snr_db:5.1f} dB  BLER={r.bler:.3e}  reference="
            f"{r.extra['expected_block_errors'] / r.blocks:.3e}  slots={r.trials} ({r.stopped_by}, {r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=int(cfg.get("seed", 0)), workers=workers, progress=progress)
    rows = tabulate(results, params)
    write_csv(rows, outdir / "results.csv")
    plot(rows, params, outdir / "bler_coded_fading.png")
    return summarize(rows, params)
