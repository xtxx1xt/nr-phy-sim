"""Transport blocks through the complete DL-SCH coding chain, QPSK over AWGN.

Chain (38.212 Section 7.2, ``coding.transport``): payload -> transport block CRC -> segmentation and
code block CRCs -> LDPC -> rate matching -> concatenation -> QPSK -> AWGN -> exact LLRs -> the inverse
steps -> payload plus the CRC verdicts.

1. Block error rate. Code blocks see independent noise, so a transport block of C blocks fails with

       BLER_TB = 1 - (1 - BLER_CB)^C,

   checked at every point against the measured code block error rate. The reference is the normal
   approximation of each code block (its own E_r and K') combined by the same formula. Eb/N0 counts
   the payload bits only, so the CRC and segmentation overhead is part of the gap.
   Every verdict is also compared with the truth: payload wrong but CRCs passed (undetected), and
   payload right but a CRC failed (an error in the CRC bits only; costs a retransmission).

2. Error detection (``detection`` in the config). A decoder can converge to a wrong code word, which
   satisfies every parity check. That is rare for long blocks, so a very short code collects many
   such events. The CRC is linear: whether it catches an event depends on the error pattern only
   (``coding.crc``), so every CRC of the spec is judged on the same events. A pattern with nothing
   to do with the generator slips through an L-bit CRC with probability 2^-L.

Acceptance: at ``bler_target`` the gap to the reference is within [0, ``max_gap_db``]; the
transport block errors agree with the formula within ``max_z`` standard deviations; no undetected
transport block error; no syndrome-valid error passes a CRC of 16 or more bits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from ..channel import awgn
from ..coding import crc_check, crc_length, decode, dlsch_coding, dlsch_decode, dlsch_encode, encode, ldpc_code
from ..coding import rate_match, rate_matched_sizes, rate_recover
from ..modulation import bits_per_symbol, demodulate, modulate
from ..plotting import INK, INK_2, save, series_color
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import bler_normal_approx
from ..utils import esn0_db_to_n0
from .ldpc_awgn import _MARKERS, _axes, snr_at_bler

DETECTION_CRCS = ("6", "11", "16", "24A", "24B", "24C")


def coded_bits(tb_cfg: dict, qm: int) -> int:
    """G: the coded bits that give the payload the configured rate A / G."""
    return int(round(tb_cfg["a"] / float(tb_cfg["rate"]) / qm)) * qm


def _esn0_minus_ebn0(tb_cfg: dict, qm: int) -> float:
    return float(10 * np.log10(qm * tb_cfg["a"] / coded_bits(tb_cfg, qm)))


def bler_reference(esn0_db: float, tb, g: int, modulation: str) -> float:
    """Normal approximation of every code block, combined into a transport block error rate."""
    sizes = rate_matched_sizes(g, tb.seg.c, bits_per_symbol(modulation))
    eps = [bler_normal_approx(esn0_db, int(e), tb.seg.k_prime, modulation) for e in sizes]
    return float(-np.expm1(np.sum(np.log1p(-np.minimum(eps, 1 - 1e-12)))))


def trial(params: dict, ebn0_db: float, rng: np.random.Generator) -> dict:
    tc, mod = params["tb"], params["modulation"]
    qm = bits_per_symbol(mod)
    tb, g = dlsch_coding(int(tc["a"]), float(tc["rate"])), coded_bits(tc, qm)
    t = max(1, int(params["code_blocks_per_trial"]) // tb.seg.c)
    bits = rng.integers(0, 2, (t, tb.a), dtype=np.uint8)
    n0 = float(esn0_db_to_n0(ebn0_db + _esn0_minus_ebn0(tc, qm)))
    y = awgn(modulate(dlsch_encode(tb, bits, g, qm).reshape(-1), mod), n0, rng)
    res = dlsch_decode(tb, demodulate(y, mod, n0, "logmap").reshape(t, g), qm,
                       algorithm=params.get("algorithm", "bp"), max_iter=int(params.get("max_iter", 20)))
    wrong = res.bits != bits
    payload_wrong = wrong.any(axis=1)
    return {"bit_errors": int(wrong.sum()), "bits": int(wrong.size),
            "block_errors": int((~res.ok).sum()), "blocks": t,          # a NACK is a block error
            "undetected": int((payload_wrong & res.ok).sum()),
            "false_alarms": int((~payload_wrong & ~res.ok).sum()),
            "cb_errors": int((~res.cb_ok).sum()), "code_blocks": t * tb.seg.c,
            "cb_valid_but_crc_failed": int((res.cb_valid & ~res.cb_ok).sum()),
            "iterations": int(res.iterations.sum())}


def detection_trial(params: dict, esn0_db: float, rng: np.random.Generator) -> dict:
    code, e, b = ldpc_code(int(params["k_info"])), int(params["e"]), int(params["codewords_per_trial"])
    bits = rng.integers(0, 2, (b, code.k_info), dtype=np.uint8)
    n0 = float(esn0_db_to_n0(esn0_db))
    y = awgn(modulate(rate_match(code, encode(code, bits), e).reshape(-1), "QPSK"), n0, rng)
    res = decode(code, rate_recover(code, demodulate(y, "QPSK", n0, "logmap").reshape(b, e)), algorithm="bp")
    wrong = res.info_bits != bits
    blk = wrong.any(axis=1)
    slipped = wrong[blk & res.valid]
    out = {"bit_errors": int(wrong.sum()), "bits": int(wrong.size), "block_errors": int(blk.sum()), "blocks": b,
           "undetected": slipped.shape[0]}
    for name in DETECTION_CRCS:
        out[f"missed|{name}"] = int(crc_check(slipped, name).sum())
    return out


def build_points(params: dict) -> list[tuple[dict, float, dict]]:
    points = []
    for tc in params["transport_blocks"]:
        p = {k: v for k, v in params.items() if k not in ("transport_blocks", "detection")}
        p["tb"] = {k: tc[k] for k in ("a", "rate")}
        points += [(p, float(x), {"code": tc["name"]}) for x in tc["ebn0_db"]]
    return points


def tabulate(results, points, modulation: str) -> list[dict]:
    qm, rows = bits_per_symbol(modulation), []
    for r, (p, _, _) in zip(results, points):
        tc = p["tb"]
        tb, g = dlsch_coding(int(tc["a"]), float(tc["rate"])), coded_bits(tc, qm)
        esn0 = r.snr_db + _esn0_minus_ebn0(tc, qm)
        p_cb = r.extra["cb_errors"] / r.extra["code_blocks"]
        expected = 1.0 - (1.0 - p_cb) ** tb.seg.c
        sd = np.sqrt(expected * (1 - expected) / r.blocks)
        rows.append({
            "code": r.tags["code"], "decoder": "tb", "a": tb.a, "g": g, "bg": tb.bg, "c": tb.seg.c,
            "k_prime": tb.seg.k_prime, "zc": tb.seg.code.zc, "ebn0_db": r.snr_db, "esn0_db": round(esn0, 4),
            "block_errors": r.block_errors, "blocks": r.blocks, "bler": r.bler,
            "cb_errors": int(r.extra["cb_errors"]), "cb_bler": p_cb, "bler_from_cb": expected,
            "z": (r.bler - expected) / sd if sd > 0 else 0.0,
            "bler_reference": bler_reference(esn0, tb, g, modulation),
            "undetected": int(r.extra["undetected"]), "false_alarms": int(r.extra["false_alarms"]),
            "cb_valid_but_crc_failed": int(r.extra["cb_valid_but_crc_failed"]),
            "avg_iterations": r.extra["iterations"] / r.extra["code_blocks"],
            "trials": r.trials, "stopped_by": r.stopped_by,
        })
    return rows


def summarize(rows, params: dict, det: dict) -> dict:
    target, min_err = float(params["bler_target"]), int(params.get("min_errors_for_check", 20))
    mod, qm = params["modulation"], bits_per_symbol(params["modulation"])
    out, passed = {"bler_target": target, "transport_blocks": {}}, True
    for tc in params["transport_blocks"]:
        tb, g = dlsch_coding(int(tc["a"]), float(tc["rate"])), coded_bits(tc, qm)
        own = [r for r in rows if r["code"] == tc["name"]]
        ref = brentq(lambda x: np.log(max(bler_reference(x, tb, g, mod), 1e-300) / target), -15.0, 25.0)
        ref -= _esn0_minus_ebn0(tc, qm)
        at = snr_at_bler(rows, tc["name"], "tb", target, min_err)
        gap, z = at - ref, max(abs(r["z"]) for r in own)
        undetected = sum(r["undetected"] for r in own)
        ok = bool(np.isfinite(gap) and 0 <= gap <= float(params["max_gap_db"])
                  and z <= float(params["max_z"]) and undetected == 0)
        out["transport_blocks"][tc["name"]] = {
            "bg": tb.bg, "code_blocks": tb.seg.c, "k_prime": tb.seg.k_prime, "zc": tb.seg.code.zc,
            "tb_crc": tb.crc, "ebn0_reference_db": round(float(ref), 3),
            "ebn0_db": round(float(at), 3) if np.isfinite(at) else None,
            "gap_db": round(float(gap), 3) if np.isfinite(gap) else None,
            "max_abs_z_vs_cb_formula": round(float(z), 2), "undetected": int(undetected),
            "false_alarms": int(sum(r["false_alarms"] for r in own)),
            "cb_valid_but_crc_failed": int(sum(r["cb_valid_but_crc_failed"] for r in own)), "passed": ok}
        passed &= ok
    det_ok = all(n == 0 for name, n in det["missed"].items() if crc_length(name) >= 16)
    out["detection"] = {**det, "passed": det_ok}
    out["passed"] = bool(passed and det_ok)
    return out


def plot(rows, params: dict, det: dict, path):
    """Left: transport block error rate, measured, predicted and reference. Right: what each check misses."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mod, qm = params["modulation"], bits_per_symbol(params["modulation"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=150, gridspec_kw={"width_ratios": [1.5, 1]})
    _axes(a1, "Eb/N0 (dB), payload bits", "Transport block error rate")
    a1.set_title("Full DL-SCH chain, QPSK in AWGN, BP", color=INK, loc="left", fontsize=10)
    for i, tc in enumerate(params["transport_blocks"]):
        c = series_color(i)
        tb, g = dlsch_coding(int(tc["a"]), float(tc["rate"])), coded_bits(tc, qm)
        own = sorted((r for r in rows if r["code"] == tc["name"]), key=lambda r: r["ebn0_db"])
        nz = [r for r in own if r["block_errors"] > 0]
        a1.plot([r["ebn0_db"] for r in nz], [r["bler"] for r in nz], color=c, linewidth=1.0, marker=_MARKERS[i],
                markersize=6, markerfacecolor="white", markeredgewidth=1.4, label=tc["name"])
        a1.plot([r["ebn0_db"] for r in nz], [r["bler_from_cb"] for r in nz], color=c, linestyle="none",
                marker="x", markersize=5)
        x = np.linspace(own[0]["ebn0_db"] - 0.5, own[-1]["ebn0_db"], 120)
        a1.plot(x, [bler_reference(v + _esn0_minus_ebn0(tc, qm), tb, g, mod) for v in x], color=c,
                linewidth=1.3, linestyle="--", alpha=0.8)
    a1.set_ylim(1e-3, 1.0)
    key = [Line2D([], [], color=INK_2, linestyle="none", marker="x", label="1 − (1 − code block BLER)^C"),
           Line2D([], [], color=INK_2, linewidth=1.3, linestyle="--", label="normal approximation")]
    handles, labels = a1.get_legend_handles_labels()
    a1.legend(handles + key, labels + [h.get_label() for h in key], loc="lower left", frameon=True,
              facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8, labelcolor=INK_2)

    names = [n for n in DETECTION_CRCS if n in ("6", "11", "16", "24A")]
    n0 = det["syndrome_valid_errors"]
    ticks = ["all wrong\nblocks", "LDPC\nchecks"] + [f"CRC{n}" for n in names]
    count = [det["block_errors"], n0] + [det["missed"][n] for n in names]
    _axes(a2, "", "Wrong blocks that pass")
    a2.set_title(f"Error detection, K' = {det['k_info']}, E = {det['e']}", color=INK, loc="left", fontsize=10)
    x = np.arange(len(ticks))
    a2.bar(x, [v for v in count], color=series_color(0), width=0.6)
    exp = [n0 * 2.0 ** -crc_length(n) for n in names]
    a2.plot(x[2:], exp, linestyle="none", marker="_", markersize=22, markeredgewidth=2, color=INK,
            label="LDPC-valid errors × 2$^{-L}$")
    a2.set_ylim(1e-4, 5 * max(count + [1]))
    for xi, v, ref in zip(x, count, [0, 0] + exp):            # label above the bar and the reference mark
        a2.annotate(f"{v:,}", (xi, max(v, ref, 1e-4)), xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=8, color=INK_2)
    a2.set_xticks(x, ticks, fontsize=8)
    a2.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=INK_2)
    return save(fig, path)


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params, det_cfg = cfg["params"], dict(cfg["params"]["detection"])
    stop = StopRule(**{**cfg.get("stop", {}), "count": "block"})
    n_det = int(det_cfg.pop("trials"))
    if quick:
        stop, n_det = stop.scaled(0.1), max(1, n_det // 10)
    points = build_points(params)
    log(f"{len(points)} points, stop rule {stop}, workers={workers}")

    def progress(r):
        log(f"  {r.tags.get('code', 'detection'):>28s}  SNR={r.snr_db:5.2f} dB  BLER={r.bler:.3e}  "
            f"block errors={r.block_errors:<5d} blocks={r.blocks:<6d} ({r.stopped_by}, {r.elapsed_s:.1f}s)")

    seed = int(cfg.get("seed", 0))
    results = run_sweep(trial, points, stop, seed=seed, workers=workers, progress=progress)
    # One SNR, split into equal chunks so that it runs in parallel with the same result on any machine.
    chunks = min(8, n_det)
    never = StopRule(target_errors=10**12, max_trials=n_det // chunks, count="block")
    det_points = [({k: det_cfg[k] for k in ("k_info", "e", "codewords_per_trial")}, float(det_cfg["esn0_db"]), {})
                  ] * chunks
    parts = run_sweep(detection_trial, det_points, never, seed=seed + 1, workers=workers, progress=progress)
    det = {"k_info": int(det_cfg["k_info"]), "e": int(det_cfg["e"]), "esn0_db": float(det_cfg["esn0_db"]),
           "blocks": sum(r.blocks for r in parts), "block_errors": sum(r.block_errors for r in parts),
           "syndrome_valid_errors": int(sum(r.extra["undetected"] for r in parts)),
           "missed": {n: int(sum(r.extra[f"missed|{n}"] for r in parts)) for n in DETECTION_CRCS}}

    rows = tabulate(results, points, params["modulation"])
    write_csv(rows, outdir / "results.csv")
    plot(rows, params, det, outdir / "bler_transport_block.png")
    return summarize(rows, params, det)
