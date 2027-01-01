"""Residual carrier frequency offset (CFO): inter-carrier interference, its price in BLER, and compensation in the link.

Three studies. CFO is in subcarrier spacings; 0.01 is 300 Hz at 30 kHz. The decoder is normalised min-sum.

``ici``   Slots without noise and a fixed CFO. What is left of the received grid after taking away the turned and attenuated
          signal is the inter-carrier interference (ICI). Its power is compared with theory, over the CFO and across the band.

``sweep`` One coded slot with perfect timing and a fixed CFO. Every receiver and every CFO works on the same slot, channel
          and noise. Receivers:
            no correction               LMMSE channel estimate made for a slow channel, which averages the DM-RS symbols
            interpolated in time        the same with a prior for a faster channel, so the turning phase is partly followed
            phase turned back, ICI left every symbol turned back by its exact common phase after the FFT: shows the ICI alone.
                                        Its demapper knows the power of the ICI; the others are told the noise only
            DM-RS tracking              CFO measured from the DM-RS, samples turned back, second FFT
          Reference for the ICI alone: the normal approximation for the channels drawn (``coded_fading``) with the ICI of
          ``theory.ici_gains`` added to the noise. Its extra SNR is compared with the third receiver's. ICI grows with the signal,
          so its price depends on the SINR the receiver needs: the reference is given the loss of the real receiver without CFO
          (``reference_loss_db``: channel estimate, demapper, code), nothing else is fitted.

``link``  Nothing is given: an SS/PBCH block in one slot, the transport block in the next, random time, cell and CFO (+-75 kHz).
          The receiver synchronises on the block (Day 16), places its FFT windows ``timing_backoff`` samples early, turns the
          samples back and decodes, with or without DM-RS tracking. "CFO left in" uses the timing only. The LMMSE prior is
          flat from the start of the window over ``timing_backoff`` samples plus ``prior_span`` delay spreads: the first path
          may come anywhere in it, because the timing estimate is off by several samples in a fading channel.

Acceptance: ICI within ``ici_tolerance_db`` of theory; loss from the ICI alone within ``penalty_tolerance_db`` of the reference;
DM-RS tracking loses at most ``tracking_loss_db`` at any CFO in its range and in the link against known time and CFO;
without correction at ``headline_cfo`` the loss is larger; with the CFO left in the link fails; no wrong payload passes the CRCs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import ofdm
from ..channel import awgn
from ..coding import dlsch_decode, dlsch_encode
from ..modulation import bits_per_symbol, modulate
from ..nr import data_mask, extract_data, map_ssb, map_to_grid, n_data_re, scrambling_sequence, ssb_grid
from ..plotting import INK, INK_2, save, series_color
from ..receiver import (ChannelPrior, common_phase, dmrs_cfo, dmrs_cfo_range, estimate_lmmse, remove_common_phase, rotate,
                        synchronize)
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import bler_parallel_channels, cfo_coefficient, ici_gains, ici_power
from ..utils import db2lin, esn0_db_to_n0
from .coded_fading import link_coding, snr_at
from .mimo_detection import _axes
from .ofdm_awgn import make_link
from .ofdm_fading import soft_bits, transmit_slot
from .synchronization import channel_name, make_sync, propagate

NONE, INTERP, PHASE, TRACK = "no correction", "interpolated in time", "phase turned back, ICI left", "DM-RS tracking"
KNOWN, LEFT, SSB, SSB_INTERP, SSB_TRACK = ("time and CFO known", "CFO left in", "SSB", "SSB, interpolated in time",
                                          "SSB + DM-RS tracking")
LINK_RECEIVERS = (KNOWN, LEFT, SSB, SSB_INTERP, SSB_TRACK)


# --- shared receiver parts --------------------------------------------------------------------

def new_block(params: dict, rng: np.random.Generator) -> dict:
    """A random transport block of the configured size: payload, scrambled coded bits, and what the decoder needs."""
    tb, g, qm, sizes = link_coding(params)
    payload = rng.integers(0, 2, (1, tb.a), dtype=np.uint8)
    scrambling = scrambling_sequence(g)
    coded = (dlsch_encode(tb, payload, g, qm)[0] ^ scrambling).astype(np.int8)
    return {"tb": tb, "qm": qm, "sizes": sizes, "payload": payload, "coded": coded, "sign": 1.0 - 2.0 * scrambling}


def decode_grid(Y: np.ndarray, link: dict, block: dict, n0: float, prior: ChannelPrior, decoder: dict,
                ici: np.ndarray | float = 0.0) -> tuple[int, int]:
    """LMMSE estimate, equaliser, demapper, decoder on one received grid: (block error, undetected error).

    ``ici``: interference power per RE of the grid, for the demapper.
    """
    H = estimate_lmmse(Y, link["carrier"], link["pdsch"], link["slot"], n0, prior)
    noise = extract_data(np.broadcast_to(n0 + ici, Y.shape), link["carrier"], link["pdsch"])
    llr = soft_bits({**link, "Y": Y}, H, noise)
    res = dlsch_decode(block["tb"], (llr * block["sign"])[None], block["qm"], **decoder)
    return int(not res.ok[0]), int(res.ok[0] and np.any(res.bits != block["payload"]))


def track(r: np.ndarray, Y: np.ndarray, link: dict) -> tuple[np.ndarray, float]:
    """Measure the CFO left in ``Y`` from its DM-RS, turn the samples back, and demodulate again."""
    carrier, slot = link["carrier"], link["slot"]
    left = dmrs_cfo(Y, carrier, link["pdsch"], slot)
    return ofdm.demodulate(rotate(r, -left, carrier.fft_size), carrier, slot), left


# --- study 1: ICI power -----------------------------------------------------------------------

def ici_trial(params: dict, rng: np.random.Generator) -> dict:
    """Energy of the ICI and of the signal at every subcarrier, summed over the data symbols of one slot."""
    link = transmit_slot(params, 0.0, rng)
    carrier, pdsch, slot, N = link["carrier"], link["pdsch"], link["slot"], link["carrier"].fft_size
    cfo = params["cfo"]
    X = map_to_grid(modulate(link["bits"], pdsch.modulation), carrier, pdsch, slot)
    Y = ofdm.demodulate(rotate(link["r"], cfo, N), carrier, slot)
    wanted = link["H"] * X * abs(cfo_coefficient(0, cfo, N)) * np.exp(1j * common_phase(cfo, carrier, slot))
    full = data_mask(carrier, pdsch).all(axis=0)                         # symbols with data on every subcarrier
    ici = (np.abs(Y - wanted)[:, full] ** 2).sum(axis=1)
    return {"ici": ici, "signal": (np.abs(link["H"] * X)[:, full] ** 2).sum(axis=1),
            "theory": ici_gains(cfo, N, carrier.n_sc) @ (np.abs(link["H"][:, full]) ** 2).sum(axis=1)}


def ici_study(params: dict, slots: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Rows per (channel, CFO), and a profile across the band at ``profile_cfo``."""
    s, rows, profile = params["ici"], [], []
    for i, ch in enumerate(s["channels"]):
        for j, cfo in enumerate(s["cfo"]):
            rng = np.random.default_rng([seed, i, j])
            p = {**params, "modulation": "16QAM", "channel": ch, "cfo": float(cfo)}
            out = [ici_trial(p, rng) for _ in range(slots)]
            ici, signal, theory = (np.sum([o[k] for o in out], axis=0) for k in ("ici", "signal", "theory"))
            rows.append({"channel": ch["name"], "cfo": float(cfo), "slots": slots,
                         "ici_db": 10 * np.log10(ici.sum() / signal.sum()),
                         "theory_db": 10 * np.log10(theory.sum() / signal.sum()),
                         "textbook_db": 10 * np.log10(ici_power(cfo))})
            if cfo == s["profile_cfo"] and i == 0:
                carrier = make_link(p)[0]
                exact = ici_power(cfo, carrier.fft_size, carrier.n_sc)
                profile = [{"subcarrier": k, "ici_db": 10 * np.log10(ici[k] / signal.mean()),
                            "theory_db": 10 * np.log10(exact[k])}
                           for k in range(carrier.n_sc)]
    return rows, profile


# --- study 2: fixed CFO, perfect timing -------------------------------------------------------

def sweep_trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    n0 = float(esn0_db_to_n0(snr_db))
    block = new_block(params, rng)
    link = transmit_slot(params, n0, rng, block["coded"])
    carrier, pdsch, slot, N = link["carrier"], link["pdsch"], link["slot"], link["carrier"].fft_size
    m = link["model"]
    slow = ChannelPrior("exponential", m.delay_spread_s, m.max_doppler_hz, link["filter_delay_s"])
    fast = ChannelPrior("exponential", m.delay_spread_s, float(params["interpolation_doppler_hz"]), link["filter_delay_s"])
    out = {"bits": block["tb"].a, "blocks": 1, "bit_errors": 0, "undetected": 0}

    def count(name, cfo, Y, prior, ici=0.0):
        failed, undetected = decode_grid(Y, link, block, n0, prior, params["decoder"], ici)
        out[f"errors|{name}|{cfo:g}"] = failed
        out["undetected"] += undetected
        return failed

    gain = np.abs(link["H"]) ** 2
    for cfo in sorted({float(e) for v in params["cfo"].values() for e in v}):
        r = rotate(link["r"], cfo, N)
        Y = ofdm.demodulate(r, carrier, slot)
        if cfo in params["cfo"]["uncorrected"]:
            count(NONE, cfo, Y, slow)
            count(INTERP, cfo, Y, fast)
        if cfo in params["cfo"]["ici_only"]:
            ici = ici_gains(cfo, N, carrier.n_sc) @ gain
            count(PHASE, cfo, remove_common_phase(Y, cfo, carrier, slot), slow, ici)
            sinr = abs(cfo_coefficient(0, cfo, N)) ** 2 * gain / (n0 + ici) / db2lin(params["reference_loss_db"])
            out[f"reference|{cfo:g}"] = bler_parallel_channels(extract_data(sinr, carrier, pdsch), block["sizes"],
                                                               block["tb"].seg.k_prime, params["modulation"])
        if cfo in params["cfo"]["tracked"]:
            Yt, measured = track(r, Y, link)
            failed = count(TRACK, cfo, Yt, slow)
            out[f"cfo_sq|{cfo:g}"] = (measured - cfo) ** 2
            if cfo == 0:
                out["block_errors"] = failed                             # drives the stop rule
    return out


# --- study 3: the whole link ------------------------------------------------------------------

def transmit_link(params: dict, n0: float, rng: np.random.Generator, block: dict) -> dict:
    """Random slot, slot with an SS/PBCH block, PDSCH slot, and the start of another; received from a random sample on."""
    carrier, pdsch = make_link(params)
    cfg, N = make_sync(params), carrier.fft_size
    before, slot = carrier.slots_per_frame - 1, 1                        # the block is in slot 0, the PDSCH in slot 1
    shape = (carrier.n_sc, 14)
    load = lambda: ((1 - 2 * rng.integers(0, 2, shape)) + 1j * (1 - 2 * rng.integers(0, 2, shape))) / np.sqrt(2)  # noqa: E731
    cell = int(rng.integers(1008))
    cfo = float(rng.uniform(-1, 1)) * float(params["cfo_range"])
    grids = [(load(), before), (map_ssb(load(), ssb_grid(cell, rng), carrier, cfg.start_symbol, cfg.rb_start), 0),
             (map_to_grid(modulate(block["coded"], pdsch.modulation), carrier, pdsch, slot), slot), (load(), slot + 1)]
    x = np.concatenate([ofdm.modulate(g, carrier, s) for g, s in grids])
    n_before, n_block, n_pdsch = (carrier.slot_samples(s) for s in (before, 0, slot))
    lead = N // 2
    start = int(rng.integers(lead, n_before))
    x, delay = propagate(x[start - lead:n_before + n_block + n_pdsch + N], params["channel"], carrier, cfo, rng, lead)
    pss = int(carrier.symbol_starts(0)[cfg.start_symbol] + carrier.cp_lengths(0)[cfg.start_symbol])
    return {"r": awgn(x[lead:], n0, rng), "carrier": carrier, "pdsch": pdsch, "slot": slot, "sync": cfg, "cfo": cfo,
            "timing": n_before + pss + delay - start, "pss_to_pdsch": n_block - pss, "search": n_before + n_block}


def cut_slot(link: dict, timing: float, backoff: int) -> np.ndarray | None:
    """The samples of the PDSCH slot if the PSS symbol starts at ``timing``; None if they were not received."""
    first = int(round(timing)) + link["pss_to_pdsch"] - backoff
    last = first + link["carrier"].slot_samples(link["slot"])
    return link["r"][first:last] if first >= 0 and last <= link["r"].size else None


def link_trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    n0 = float(esn0_db_to_n0(snr_db))
    block = new_block(params, rng)
    link = transmit_link(params, n0, rng, block)
    carrier, pdsch, slot, N = link["carrier"], link["pdsch"], link["slot"], link["carrier"].fft_size
    backoff = int(params["timing_backoff"])
    spec = params["channel"]
    span = backoff / carrier.sample_rate + float(params["prior_span"]) * float(spec["delay_spread_ns"]) * 1e-9
    slow = ChannelPrior("uniform", span, float(spec["max_doppler_hz"]))
    fast = ChannelPrior("uniform", span, float(params["interpolation_doppler_hz"]))
    res = synchronize(link["r"][:link["search"]], carrier, link["sync"])
    after_ssb = res.cfo - link["cfo"]
    found = abs(after_ssb) <= 0.5 and abs(res.timing - link["timing"]) <= carrier.cp_lengths(slot)[1] / 2
    out = {"bits": block["tb"].a, "blocks": 1, "bit_errors": 0, "undetected": 0, "found": float(found)}

    estimates = {KNOWN: (link["timing"], link["cfo"]), LEFT: (res.timing, 0.0), SSB: (res.timing, res.cfo)}
    grids = {}
    for name, (timing, cfo) in estimates.items():
        r = cut_slot(link, timing, backoff)
        if r is not None:
            r = rotate(r, -cfo, N)
            grids[name] = (r, ofdm.demodulate(r, carrier, slot))
    grids[SSB_INTERP] = grids.get(SSB)
    if grids.get(SSB) is not None:
        Y, left = track(*grids[SSB], link)
        grids[SSB_TRACK] = (None, Y)
        if found:
            inside = abs(after_ssb) <= dmrs_cfo_range(carrier, pdsch, slot)
            out.update(ssb_sq=after_ssb**2, dmrs_sq=(after_ssb + left) ** 2 if inside else 0.0, beyond=float(not inside))
    for name in LINK_RECEIVERS:
        if grids.get(name) is None:
            failed = 1
        else:
            prior = fast if name == SSB_INTERP else slow
            failed, undetected = decode_grid(grids[name][1], link, block, n0, prior, params["decoder"])
            out["undetected"] += undetected
        out[f"errors|{name}"] = failed
    out["block_errors"] = out[f"errors|{KNOWN}"]                          # drives the stop rule
    return out


def trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict:
    return (sweep_trial if params["kind"] == "sweep" else link_trial)(params, snr_db, rng)


# --- tables and checks ------------------------------------------------------------------------

def _curve(rows, receiver: str, cfo: float | None = None) -> list[tuple[float, float, float]]:
    return [(r["snr_db"], r["bler"], r["block_errors"]) for r in rows
            if r["receiver"] == receiver and (cfo is None or r["cfo"] == cfo)]


def tabulate_sweep(results) -> list[dict]:
    rows = []
    for r in results:
        common = {"modulation": r.tags["modulation"], "snr_db": r.snr_db, "slots": r.blocks}
        for key in (k for k in r.extra if k.startswith("errors|")):
            _, name, cfo = key.split("|")
            row = {**common, "receiver": name, "cfo": float(cfo), "block_errors": int(r.extra[key]),
                   "bler": r.extra[key] / r.blocks, "bler_reference": "", "cfo_rmse": ""}
            if name == PHASE:
                row["bler_reference"] = r.extra[f"reference|{cfo}"] / r.blocks
            if name == TRACK:
                row["cfo_rmse"] = np.sqrt(r.extra[f"cfo_sq|{cfo}"] / r.blocks)
            rows.append(row)
    return rows


def tabulate_link(results) -> list[dict]:
    rows = []
    for r in results:
        found = max(r.extra["found"], 1.0)
        beyond = r.extra.get("beyond", 0.0)                              # CFO after the SSB too large for the DM-RS to tell
        rms = {"ssb": np.sqrt(r.extra.get("ssb_sq", 0.0) / found),
               "dmrs": np.sqrt(r.extra.get("dmrs_sq", 0.0) / max(found - beyond, 1.0))}
        for name in LINK_RECEIVERS:
            errors = int(r.extra[f"errors|{name}"])
            rows.append({"channel": r.tags["channel"], "snr_db": r.snr_db, "slots": r.blocks, "receiver": name,
                         "block_errors": errors, "bler": errors / r.blocks, "found": r.extra["found"] / r.blocks,
                         "cfo_rmse_after_ssb": rms["ssb"],
                         "cfo_rmse_after_dmrs": rms["dmrs"], "beyond_dmrs_range": beyond / found})
    return rows


def penalties(rows, target: float, min_errors: float) -> dict:
    """{receiver: {cfo: extra SNR in dB at the target BLER}} for one modulation, against DM-RS tracking without CFO.

    The loss of ``PHASE`` is counted from its own curve without CFO, and "reference" is the same for its theory. NaN: the curve
    does not reach the target in the simulated range.
    """
    zero = snr_at(_curve(rows, TRACK, 0.0), target, min_errors)
    out = {}
    for name in (NONE, INTERP, PHASE, TRACK):
        own = zero if name != PHASE else snr_at(_curve(rows, PHASE, 0.0), target, min_errors)
        out[name] = {c: snr_at(_curve(rows, name, c), target, min_errors) - own
                     for c in sorted({r["cfo"] for r in rows if r["receiver"] == name})}
    ref = lambda c: snr_at([(r["snr_db"], r["bler_reference"], np.inf) for r in rows  # noqa: E731
                            if r["receiver"] == PHASE and r["cfo"] == c], target)
    out["reference"] = {c: ref(c) - ref(0.0) for c in out[PHASE]}
    return out


def summarize(ici_rows, sweep_rows, link_rows, undetected: int, params: dict) -> dict:
    target, min_err = float(params["bler_target"]), float(params["min_errors_for_check"])
    head = float(params["headline_cfo"])
    rnd = lambda x, n=2: round(float(x), n) if np.isfinite(x) else None  # noqa: E731
    worst_ici = max((r["ici_db"] - r["theory_db"] for r in ici_rows), key=abs)
    ici_ok = abs(worst_ici) <= float(params["ici_tolerance_db"])

    sweep, theory_ok, track_ok, head_ok = {}, True, True, True
    for mod in dict.fromkeys(r["modulation"] for r in sweep_rows):
        own = [r for r in sweep_rows if r["modulation"] == mod]
        pen = penalties(own, target, min_err)
        gaps = [pen[PHASE][c] - pen["reference"][c] for c in pen[PHASE] if np.isfinite(pen["reference"][c])]
        start = snr_at(_curve(own, PHASE, 0.0), target, min_err)
        start_ref = snr_at([(r["snr_db"], r["bler_reference"], np.inf) for r in own
                            if r["receiver"] == PHASE and r["cfo"] == 0], target)
        theory_ok &= all(abs(g) <= float(params["penalty_tolerance_db"]) for g in [*gaps, start - start_ref])
        track_ok &= all(p <= float(params["tracking_loss_db"]) for p in pen[TRACK].values())
        lost, left = pen[NONE][head], pen[TRACK][head]
        head_ok &= bool(np.isfinite(left) and not lost <= left)          # NaN: the target is never reached
        last = max((r for r in own if r["receiver"] == NONE and r["cfo"] == head), key=lambda r: r["snr_db"])
        sweep[mod] = {
            "snr_db_without_cfo": rnd(start), "reference_snr_db_without_cfo": rnd(start_ref),
            "loss_db": {n: {f"{c:g}": rnd(v) for c, v in d.items()} for n, d in pen.items()},
            "at_headline_cfo": {"loss_without_correction_db": rnd(lost), "loss_with_tracking_db": rnd(left),
                                "recovered_db": rnd(lost - left),
                                "bler_without_correction_at_highest_snr": rnd(last["bler"], 4)}}

    link, link_ok = {}, True
    for ch in dict.fromkeys(r["channel"] for r in link_rows):
        own = [r for r in link_rows if r["channel"] == ch]
        at = {n: snr_at(_curve(own, n), target, min_err) for n in LINK_RECEIVERS}
        link_ok &= at[SSB_TRACK] - at[KNOWN] <= float(params["tracking_loss_db"])
        link_ok &= all(r["bler"] > 0.9 for r in own if r["receiver"] == LEFT)
        near = min((r for r in own if r["receiver"] == SSB_TRACK), key=lambda r: abs(r["snr_db"] - at[SSB_TRACK]))
        scs = 15e3 * 2 ** int(params.get("mu", 1))
        link[ch] = {"snr_db": {n: rnd(v) for n, v in at.items()},
                    "loss_vs_known_db": {n: rnd(at[n] - at[KNOWN]) for n in LINK_RECEIVERS[2:]},
                    "near_target": {"snr_db": near["snr_db"], "found": rnd(near["found"], 4),
                                    "cfo_rmse_after_ssb_hz": rnd(near["cfo_rmse_after_ssb"] * scs, 1),
                                    "cfo_rmse_after_dmrs_hz": rnd(near["cfo_rmse_after_dmrs"] * scs, 1),
                                    "beyond_dmrs_range": rnd(near["beyond_dmrs_range"], 4)}}
    return {"bler_target": target, "headline_cfo": head, "ici_worst_gap_to_theory_db": rnd(worst_ici, 3),
            "sweep": sweep, "link": link,
            "undetected": undetected, "ici_matches_theory": bool(ici_ok), "ici_loss_matches_reference": bool(theory_ok),
            "tracking_removes_the_loss": bool(track_ok), "correction_helps_at_headline_cfo": bool(head_ok),
            "link_with_tracking_near_known_sync": bool(link_ok),
            "passed": bool(ici_ok and theory_ok and track_ok and head_ok and link_ok and undetected == 0)}


# --- figures ----------------------------------------------------------------------------------

def _line(i: int, marker: str | None = "o", **kw) -> dict:
    return {"color": series_color(i), "marker": marker, "markersize": 5, "markerfacecolor": "white", "markeredgewidth": 1.3,
            "linewidth": 1.3, **kw}


def _cfo_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks([0.003, 0.01, 0.03, 0.1, 0.3], labels=["0.003", "0.01", "0.03", "0.1", "0.3"])


def plot_ici(rows, profile, params: dict, path):
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=150)
    scs = 15e3 * 2 ** int(params.get("mu", 1))
    _axes(a1, "CFO (subcarrier spacings)", "ICI power / signal power (dB)", logy=False)
    _axes(a2, "Subcarrier", "ICI power / signal power (dB)", logy=False)
    x = np.geomspace(min(r["cfo"] for r in rows), max(r["cfo"] for r in rows), 200)
    a1.plot(x, 10 * np.log10(ici_power(x)), color=INK_2, linewidth=1.3, label="theory, 1 − sinc²(ε)")
    a1.plot(x, 10 * np.log10(np.pi**2 * x**2 / 3), color=INK_2, linewidth=1.1, linestyle=":", label="approximation, π²ε²/3")
    for i, ch in enumerate(dict.fromkeys(r["channel"] for r in rows)):
        a1.plot(*zip(*[(r["cfo"], r["ici_db"]) for r in rows if r["channel"] == ch]),
                **_line(i, "os^"[i], linestyle="none", markersize=5 + 4 * i, markerfacecolor="none"), label=f"measured, {ch}")
    _cfo_axis(a1)
    a1.set_xlim(0.85 * x[0], 1.15 * x[-1])
    a1.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
    a1.set_title(f"Average over the band (0.01 = {0.01 * scs:g} Hz)", loc="left", fontsize=10, color=INK)
    k = [p["subcarrier"] for p in profile]
    a2.plot(k, [p["ici_db"] for p in profile], color=series_color(0), linewidth=0.8, alpha=0.8, label="measured")
    a2.plot(k, [p["theory_db"] for p in profile], color=INK_2, linewidth=1.5, label="theory with the edges of the band")
    a2.set_ylim(min(p["theory_db"] for p in profile) - 3, max(p["theory_db"] for p in profile) + 3)
    a2.legend(loc="lower center", frameon=False, fontsize=8, labelcolor=INK_2)
    a2.set_title(f"Across the band, CFO {params['ici']['profile_cfo']:g}", loc="left", fontsize=10, color=INK)
    fig.suptitle("Inter-carrier interference (ICI) caused by a carrier frequency offset", x=0.01, ha="left", fontsize=11,
                 color=INK)
    return save(fig, path)


def plot_sweep(rows, params: dict, path):
    """Left: BLER at the headline CFO. Others: extra SNR against CFO, one panel per modulation."""
    import matplotlib.pyplot as plt

    target, head = float(params["bler_target"]), float(params["headline_cfo"])
    scs = 15e3 * 2 ** int(params.get("mu", 1))
    mods = list(dict.fromkeys(r["modulation"] for r in rows))
    fig, axes = plt.subplots(1, 1 + len(mods), figsize=(5.0 * (1 + len(mods)), 4.8), dpi=150)
    own = [r for r in rows if r["modulation"] == mods[0]]
    a = axes[0]
    _axes(a, "SNR per resource element (dB)", "Transport block error rate")
    dashed = dict(color=INK, linewidth=1.3, linestyle="--")
    for name, cfo, style, label in ((NONE, head, _line(1, "s"), NONE), (INTERP, head, _line(3, "D"), INTERP),
                                    (TRACK, head, _line(0, "o"), TRACK), (TRACK, 0.0, dashed, "no CFO")):
        pts = [(x, y) for x, y, _ in _curve(own, name, cfo) if y > 0]
        a.plot(*zip(*pts), **style, label=label)
    a.axhline(target, color=INK_2, linewidth=0.8, alpha=0.6)
    a.set_ylim(3e-3, 1.05)
    a.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    a.set_title(f"{mods[0]}, CFO {head * scs:.0f} Hz = {head * scs / 3500:.1g} ppm at 3.5 GHz", loc="left", fontsize=10, color=INK)

    y_top = float(params["plot_max_loss_db"])
    for a, mod in zip(axes[1:], mods):
        _axes(a, "CFO (subcarrier spacings)", f"Extra SNR for BLER {target:g} (dB)", logy=False)
        cfos = [r["cfo"] for r in rows if r["modulation"] == mod and r["cfo"] > 0]
        pen = penalties([r for r in rows if r["modulation"] == mod], target, float(params["min_errors_for_check"]))
        ref, out_of_reach = [(c, v) for c, v in pen["reference"].items() if c > 0 and np.isfinite(v)], False
        a.plot(*zip(*ref), color=INK_2, linewidth=1.3, linestyle="--", label="ICI alone, theory")
        for name, style in ((PHASE, _line(2, "^")), (NONE, _line(1, "s")), (INTERP, _line(3, "D")), (TRACK, _line(0, "o"))):
            pts = [(c, v) for c, v in pen[name].items() if c > 0]
            good = [(c, v) for c, v in pts if np.isfinite(v)]
            if good:
                a.plot(*zip(*good), **style, label=name)
            lost = [c for c, v in pts if not np.isfinite(v)]
            if lost:                                                     # the first CFO at which the target is out of reach
                out_of_reach = True
                if good:
                    a.plot([good[-1][0], lost[0]], [good[-1][1], y_top], color=style["color"], linewidth=1.3, linestyle=":")
                a.plot(lost[0], y_top, color=style["color"], marker="^", markersize=8, clip_on=False, linestyle="none")
        if out_of_reach:
            top = max(r["snr_db"] for r in rows if r["modulation"] == mod)
            a.plot([], [], color=INK_2, marker="^", markersize=8, linestyle="none",
                   label=f"BLER {target:g} not reached by {top:g} dB")
        _cfo_axis(a)
        a.set_xlim(0.85 * min(cfos), 1.15 * max(cfos))
        a.set_ylim(-0.3, y_top)
        a.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
        rate = next(s["tb"]["target_rate"] for s in params["sweep"] if s["modulation"] == mod)
        a.set_title(f"{mod}, R = {rate:.2f}", loc="left", fontsize=10, color=INK)
    ch = params["channel"]
    fig.suptitle(f"What a residual CFO costs: {ch['profile']} {ch['delay_spread_ns']:g} ns, {ch['max_doppler_hz']:g} Hz Doppler, "
                 "perfect timing, DM-RS in symbols 2 and 11", x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, path)


def plot_link(rows, params: dict, path):
    import matplotlib.pyplot as plt

    channels = list(dict.fromkeys(r["channel"] for r in rows))
    fig, axes = plt.subplots(1, len(channels), figsize=(5.5 * len(channels), 4.8), dpi=150, sharey=True, squeeze=False)
    styles = {LEFT: _line(4, "v"), SSB: _line(1, "s"), SSB_INTERP: _line(3, "D"), SSB_TRACK: _line(0, "o"),
              KNOWN: dict(color=INK, linewidth=1.3, linestyle="--")}
    for a, ch in zip(axes[0], channels):
        _axes(a, "SNR per resource element (dB)", "Transport block error rate" if a is axes[0][0] else "")
        own = [r for r in rows if r["channel"] == ch]
        for name, style in styles.items():
            a.plot(*zip(*[(x, y) for x, y, _ in _curve(own, name) if y > 0]), **style, label=name)
        a.axhline(float(params["bler_target"]), color=INK_2, linewidth=0.8, alpha=0.6)
        a.set_ylim(3e-3, 1.1)
        a.set_title(ch, loc="left", fontsize=10, color=INK)
    axes[0][0].legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    s = params["sweep"][0]
    fig.suptitle(f"Whole link from unknown time and CFO (within ±{params['cfo_range']:g} subcarriers): one SS/PBCH block, then "
                 f"{s['modulation']} R = {s['tb']['target_rate']:.2f}", x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, path)


# --- run --------------------------------------------------------------------------------------

def build_points(params: dict) -> list[tuple[dict, float, dict]]:
    base = {k: v for k, v in params.items() if k not in ("ici", "sweep", "link")}
    first, points = params["sweep"][0], []
    for s in params["sweep"]:
        p = {**base, "kind": "sweep", "modulation": s["modulation"], "tb": s["tb"], "cfo": s["cfo"],
             "reference_loss_db": s["reference_loss_db"]}
        points += [(p, float(x), {"kind": "sweep", "modulation": s["modulation"]}) for x in s["snr_db"]]
    for ch in params["link"]["channels"]:
        p = {**base, **{k: v for k, v in params["link"].items() if k not in ("channels", "snr_db")}, "kind": "link",
             "modulation": first["modulation"], "tb": first["tb"], "channel": ch}
        points += [(p, float(x), {"kind": "link", "channel": channel_name(ch)}) for x in params["link"]["snr_db"]]
    return points


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params, seed = cfg["params"], int(cfg.get("seed", 0))
    stop = StopRule(**{**cfg.get("stop", {}), "count": "block"})
    if quick:
        stop = stop.scaled(0.1)
    ici_rows, profile = ici_study(params, max(2, int(params["ici"]["slots"]) // (10 if quick else 1)), seed)
    write_csv(ici_rows, outdir / "ici.csv")
    plot_ici(ici_rows, profile, {**params, **params["link"]}, outdir / "ici_power.png")
    for r in ici_rows:
        log(f"  ICI  {r['channel']:>14s}  CFO {r['cfo']:.3g}: {r['ici_db']:.2f} dB, theory {r['theory_db']:.2f} dB")

    points = build_points(params)
    log(f"{len(points)} points, stop rule {stop}, workers={workers}")

    def progress(r):
        what = r.tags["modulation"] if r.tags["kind"] == "sweep" else r.tags["channel"]
        log(f"  {r.tags['kind']:>5s}  {what:>14s}  SNR={r.snr_db:5.1f} dB  best receiver BLER={r.bler:.3e}  slots={r.trials} "
            f"({r.stopped_by}, {r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=seed, workers=workers, progress=progress)
    sweep_rows = tabulate_sweep([r for r in results if r.tags["kind"] == "sweep"])
    link_rows = tabulate_link([r for r in results if r.tags["kind"] == "link"])
    write_csv(sweep_rows, outdir / "sweep.csv")
    write_csv(link_rows, outdir / "link.csv")
    summary = summarize(ici_rows, sweep_rows, link_rows, int(sum(r.extra["undetected"] for r in results)), params)
    plot_sweep(sweep_rows, params, outdir / "bler_residual_cfo.png")
    plot_link(link_rows, {**params, **params["link"]}, outdir / "bler_sync_link.png")
    return summary
