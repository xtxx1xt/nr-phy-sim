"""PDSCH over CP-OFDM in a TDL fading channel, one-tap equalisation, uncoded BER.

With ideal CSI (``receiver.csi: perfect``, the Day 4 setting) the receiver is told the true H[k, l],
equalises each resource element with x = y / H and demaps with the per-RE noise N0 / |H|^2.
Each RE then sees flat Rayleigh fading, so the BER must follow the Rayleigh average-BER curve
(lecture: probability of error in fading channels). Any gap is ISI (channel longer than the CP)
or ICI (Doppler), which is what the long-delay-spread and high-speed configs show.

Validation in two parts
  * Link check (tight): every trial also returns the number of bit errors *expected* for the
    channel it actually drew, sum over REs of m * Pb_AWGN(|H|^2 Eb/N0). Measured and expected
    errors share the same channel draws, so their difference only carries the noise randomness.
    This tests noise scaling, H, equaliser and demapper to within ~0.1 dB with a few hundred slots.
  * Ensemble comparison (reported, not gating): the BER vs. the Rayleigh curve. A slot holds only
    3-4 independent fades (TDL-C at 100 ns has ~5 MHz coherence bandwidth) and at high SNR the
    errors come from rare deep fades (|H|^2 < 1/SNR), so this converges very slowly. The fading
    statistics, including that deep-fade tail, are verified directly with 10^5 channel draws in
    the ``tdl_channel`` experiment instead.

``receiver.csi: ls`` (Day 5) or ``lmmse`` (Day 6) estimates H from the DM-RS instead;
``receiver.time_interp``, ``receiver.prior`` and ``receiver.equalizer`` pick the variant. The link check only applies to ideal CSI (the expected-error
reference assumes the receiver knows H); for estimated CSI see the ``ce_compare`` experiment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import ofdm
from ..channel import TDLChannel, TDLModel, awgn
from ..modulation import bits_per_symbol, demodulate, hard_decision, modulate
from ..nr import data_mask, extract_data, map_to_grid
from ..receiver import EQUALIZERS, ChannelPrior, estimate_lmmse, estimate_ls
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import _ber_qam_awgn_lin, ber_qam_awgn, ber_qam_rayleigh, ebn0_for_ber, snr_gap_db
from ..utils import db2lin
from ..utils import ebn0_to_esn0_db, esn0_db_to_n0
from . import awgn_ber
from .ofdm_awgn import make_link


def make_channel_model(params: dict) -> TDLModel:
    c = params.get("channel", {}) or {}
    return TDLModel(
        profile=c.get("profile", "TDL-C"),
        delay_spread_s=float(c.get("delay_spread_ns", 100)) * 1e-9,
        max_doppler_hz=float(c.get("max_doppler_hz", 10)),
        n_sinusoids=int(c.get("n_sinusoids", 16)),
    )


def transmit_slot(params: dict, n0: float, rng: np.random.Generator, bits: np.ndarray | None = None) -> dict:
    """One PDSCH slot through a fresh TDL realisation plus AWGN of variance n0 per RE.

    ``bits`` are the bits to modulate (scrambled coded bits); without them random bits are sent.

    Returns what a receiver gets (samples r, grid Y) and what only the simulator knows (bits, true H).
    Shared by every experiment that runs receivers over fading, so they all see the same link.
    """
    carrier, pdsch = make_link(params)
    model = make_channel_model(params)
    m = bits_per_symbol(pdsch.modulation)
    slot = int(rng.integers(carrier.slots_per_frame))
    n_re = int(data_mask(carrier, pdsch).sum())
    if bits is None:
        bits = rng.integers(0, 2, n_re * m, dtype=np.int8)
    tx = ofdm.modulate(map_to_grid(modulate(bits, pdsch.modulation), carrier, pdsch, slot), carrier, slot)

    channel = TDLChannel(model, carrier.sample_rate, rng)        # new independent realisation
    out = channel(tx, t0=float(rng.uniform(0.0, 1.0)))
    r = awgn(out.y, n0, rng)
    Y = ofdm.demodulate(r, carrier, slot)
    H = channel.frequency_response(out.gains, carrier, slot)
    return {"carrier": carrier, "pdsch": pdsch, "slot": slot, "bits": bits, "r": r, "Y": Y, "H": H, "m": m,
            "model": model, "filter_delay_s": channel.filter_delay / carrier.sample_rate}


def make_prior(link: dict, spec) -> ChannelPrior:
    """The LMMSE prior: ``"true"`` (genie: the channel's exact TDL taps), ``"matched_exponential"``
    (smooth exponential PDP with the channel's rms delay spread and Doppler), or a dict of assumptions.

    Either way the known timing offset (the channel's filter delay) is included, unless the dict
    sets ``delay_offset_ns`` itself.
    """
    m = link["model"]
    if spec in (None, "true"):            # genie: exact TDL taps, delay spread and Doppler
        return ChannelPrior(m.profile, m.delay_spread_s, m.max_doppler_hz, link["filter_delay_s"])
    if spec == "matched_exponential":     # practical: only the rms delay spread and Doppler are known
        return ChannelPrior("exponential", m.delay_spread_s, m.max_doppler_hz, link["filter_delay_s"])
    offset = spec.get("delay_offset_ns")
    return ChannelPrior(spec.get("profile", "exponential"), float(spec["delay_spread_ns"]) * 1e-9,
                        float(spec["max_doppler_hz"]),
                        link["filter_delay_s"] if offset is None else float(offset) * 1e-9)


def estimate_channel(link: dict, receiver: dict, n0: float | None = None) -> np.ndarray:
    """H used by the receiver: the true one (``csi: perfect``) or estimated from DM-RS."""
    csi = receiver.get("csi", "perfect")
    if csi == "perfect":
        return link["H"]
    if csi == "ls":
        return estimate_ls(link["Y"], link["carrier"], link["pdsch"], link["slot"],
                           receiver.get("time_interp", "average"))
    if csi == "lmmse":
        if n0 is None:
            raise ValueError("LMMSE needs the noise variance n0")
        return estimate_lmmse(link["Y"], link["carrier"], link["pdsch"], link["slot"], n0,
                              make_prior(link, receiver.get("prior", "true")))
    raise ValueError(f"receiver.csi = {csi!r} is not implemented (perfect, ls, lmmse)")


def soft_bits(link: dict, H_hat: np.ndarray, n0, equalizer: str = "zf", method: str = "maxlog") -> np.ndarray:
    """Equalise the data REs with H_hat and demap: one LLR per modulated bit. ``n0``: one value, or one per data RE."""
    carrier, pdsch = link["carrier"], link["pdsch"]
    x_hat, n0_eff = EQUALIZERS[equalizer](extract_data(link["Y"], carrier, pdsch),
                                         extract_data(H_hat, carrier, pdsch), n0)
    return demodulate(x_hat, pdsch.modulation, n0_eff, method)


def detect(link: dict, H_hat: np.ndarray, n0: float, equalizer: str = "zf") -> int:
    """Equalise the data REs with H_hat, demap, return the number of bit errors."""
    llr = soft_bits(link, H_hat, n0, equalizer)
    return int(np.count_nonzero(hard_decision(llr) != link["bits"]))


def trial(params: dict, ebn0_db: float, rng: np.random.Generator) -> dict:
    receiver = params.get("receiver", {}) or {}
    m = bits_per_symbol(params["modulation"])
    n0 = esn0_db_to_n0(ebn0_to_esn0_db(ebn0_db, m))
    link = transmit_slot(params, n0, rng)
    errors = detect(link, estimate_channel(link, receiver, n0), n0, receiver.get("equalizer", "zf"))

    # bit errors expected for the channels actually drawn (ideal-CSI reference, see module docstring)
    h = extract_data(link["H"], link["carrier"], link["pdsch"])
    expected = m * float(np.sum(_ber_qam_awgn_lin(np.abs(h) ** 2 * db2lin(ebn0_db), params["modulation"])))
    return {"bit_errors": errors, "bits": link["bits"].size, "block_errors": int(errors > 0), "blocks": 1,
            "expected_bit_errors": expected}


def link_check(results, tol_db: float, min_errors: int) -> dict:
    """Measured vs. expected-given-the-drawn-channels BER, as a horizontal gap on the Rayleigh curve."""
    worst = None
    n = 0
    for r in results:
        exp_ber = r.extra.get("expected_bit_errors", 0.0) / r.bits
        if r.bit_errors < min_errors or not 0 < exp_ber < 0.5:
            continue
        name = r.tags["modulation"]
        gap = ebn0_for_ber(exp_ber, name, ber_qam_rayleigh) - ebn0_for_ber(r.ber, name, ber_qam_rayleigh)
        n += 1
        if worst is None or abs(gap) > abs(worst[2]):
            worst = (name, r.snr_db, gap)
    return {"link_checked_points": n,
            "link_worst_gap_db": None if worst is None else round(worst[2], 3),
            "link_worst_point": None if worst is None else f"{worst[0]} @ {worst[1]:g} dB",
            "link_tolerance_db": tol_db,
            "link_passed": bool(n) and abs(worst[2]) <= tol_db}


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    stop = StopRule(**cfg.get("stop", {}))
    if quick:
        stop = stop.scaled(0.1)

    model = make_channel_model(params)
    carrier, _ = make_link({**params, "modulation": "QPSK"})
    probe = TDLChannel(model, carrier.sample_rate, np.random.default_rng(0))
    log(f"{model}; channel spans {probe.max_lag} samples, CP is {int(carrier.cp_lengths(0)[1])}")
    points = awgn_ber.build_points(params)
    log(f"{len(points)} SNR points, stop rule {stop}, workers={workers}")

    def progress(r):
        log(f"  {r.tags['modulation']:>6s}  Eb/N0={r.snr_db:5.1f} dB  BER={r.ber:.3e}  "
            f"errors={r.bit_errors:<6d} slots={r.trials:<5d} ({r.stopped_by}, {r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=int(cfg.get("seed", 0)), workers=workers, progress=progress)

    rows = []
    for r in results:
        row = r.as_row()
        row["ber_theory_rayleigh"] = float(ber_qam_rayleigh(r.snr_db, r.tags["modulation"]))
        row["gap_db"] = snr_gap_db(r.ber, r.snr_db, r.tags["modulation"], ber_qam_rayleigh)
        row["ber_expected_given_channels"] = r.extra.get("expected_bit_errors", 0.0) / r.bits
        rows.append(row)
    write_csv(rows, outdir / "results.csv")
    title = (f"{model.profile}, DS {model.delay_spread_s * 1e9:g} ns, f_D {model.max_doppler_hz:g} Hz, "
             "ideal CSI: simulation vs. Rayleigh theory")
    awgn_ber.plot(results, outdir / "ber_ofdm_fading.png", title, curve=ber_qam_rayleigh,
                  reference=ber_qam_awgn, y_floor=float(params.get("plot_floor", 1e-4)),
                  direct_labels=False)
    ensemble = awgn_ber.summarize(results, params, curve=ber_qam_rayleigh)
    link = link_check(results, float(params.get("link_tolerance_db", 0.25)),
                      int(params.get("min_errors_for_check", 500)))
    summary = {**link,
               "ensemble_checked_points": ensemble["checked_points"],
               "ensemble_worst_gap_db": ensemble["worst_gap_db"],
               "ensemble_worst_point": ensemble["worst_point"],
               "channel_span_samples": probe.max_lag}
    summary["passed"] = bool(link["link_passed"])      # ensemble gap is informational, see docstring
    return summary
