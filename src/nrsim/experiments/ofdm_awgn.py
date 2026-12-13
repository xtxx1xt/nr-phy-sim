"""PDSCH slot through CP-OFDM over AWGN, compared against the exact single-carrier theory.

Exercises everything built on Day 3: numerology and CP lengths, DM-RS generation and mapping,
data RE mapping, OFDM modulation/demodulation and the noise normalisation. With an ideal channel
the OFDM link must reproduce the uncoded QAM BER exactly; any error in the per-RE SNR
convention, the subcarrier mapping or the RE ordering would move the points off the curve.

Also draws the slot's resource grid, which is how you check DM-RS positions by eye.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .. import ofdm
from ..channel import awgn
from ..modulation import bits_per_symbol, demodulate, hard_decision, modulate
from ..nr import Carrier, DmrsConfig, PdschConfig, data_mask, dmrs_grid, map_to_grid, extract_data
from ..plotting import INK, INK_2, new_axes, save, series_color
from ..results import write_csv
from ..sim import StopRule, run_sweep
from ..theory import ber_qam_awgn, snr_gap_db
from ..utils import ebn0_to_esn0_db, esn0_db_to_n0
from . import awgn_ber


def make_link(params: dict) -> tuple[Carrier, PdschConfig]:
    carrier = Carrier(mu=int(params.get("mu", 1)), n_rb=int(params.get("n_rb", 51)))
    dm = params.get("dmrs", {}) or {}
    pdsch = PdschConfig(
        modulation=params["modulation"],
        start_symbol=int(params.get("start_symbol", 2)),
        dmrs=DmrsConfig(**dm),
    )
    return carrier, pdsch


def trial(params: dict, ebn0_db: float, rng: np.random.Generator) -> dict:
    carrier, pdsch = make_link(params)
    m = bits_per_symbol(pdsch.modulation)
    slot = int(rng.integers(carrier.slots_per_frame))       # vary the DM-RS sequence

    n_re = int(data_mask(carrier, pdsch).sum())
    bits = rng.integers(0, 2, n_re * m, dtype=np.int8)
    grid = map_to_grid(modulate(bits, pdsch.modulation), carrier, pdsch, slot)
    tx = ofdm.modulate(grid, carrier, slot)

    n0 = esn0_db_to_n0(ebn0_to_esn0_db(ebn0_db, m))        # per RE == per time sample (unitary FFT)
    rx_grid = ofdm.demodulate(awgn(tx, n0, rng), carrier, slot)
    llr = demodulate(extract_data(rx_grid, carrier, pdsch), pdsch.modulation, n0)

    errors = int(np.count_nonzero(hard_decision(llr) != bits))
    return {"bit_errors": errors, "bits": bits.size, "block_errors": int(errors > 0), "blocks": 1}


# --- resource grid figure -------------------------------------------------------------------

_CATS = ["empty", "PDSCH data", "DM-RS port 1000"]


def _grid_codes(carrier: Carrier, pdsch: PdschConfig) -> np.ndarray:
    codes = np.zeros((carrier.n_sc, 14), dtype=int)
    codes[data_mask(carrier, pdsch)] = 1
    codes[np.abs(dmrs_grid(carrier, pdsch, 0)) > 0] = 2
    return codes


def plot_resource_grid(path: Path | None, n_rb_shown: int = 2):
    """Two panels: DM-RS with 2 vs 1 CDM groups without data, first ``n_rb_shown`` RBs."""
    import matplotlib.pyplot as plt

    carrier = Carrier(mu=1, n_rb=max(n_rb_shown, 1))
    cmap = ListedColormap(["#f3f3f3", series_color(0), series_color(1)])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.6), dpi=150, sharey=True)
    for ax, groups in zip(axes, (2, 1)):
        pdsch = PdschConfig(dmrs=DmrsConfig(additional_position=1, cdm_groups_without_data=groups))
        codes = _grid_codes(carrier, pdsch)[: 12 * n_rb_shown]
        ax.pcolormesh(np.arange(15), np.arange(codes.shape[0] + 1), codes, cmap=cmap,
                      vmin=0, vmax=2, edgecolors="white", linewidth=1.0)
        ax.set_title(f"{groups} CDM group{'s' if groups > 1 else ''} without data", loc="left",
                     fontsize=10, color=INK)
        ax.set_xticks(np.arange(14) + 0.5, [str(i) for i in range(14)], fontsize=7, color=INK_2)
        ax.set_xlabel("OFDM symbol l", color=INK_2)
        ax.tick_params(colors=INK_2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(np.arange(0, 12 * n_rb_shown + 1, 4) + 0.5,
                       [str(i) for i in range(0, 12 * n_rb_shown + 1, 4)], fontsize=7, color=INK_2)
    axes[0].set_ylabel("subcarrier k", color=INK_2)
    handles = [Patch(facecolor=c, label=lab) for c, lab in zip(cmap.colors, _CATS)]
    fig.suptitle("PDSCH slot, mapping type A, DM-RS type 1 at l = 2 and 11 (first two RBs)",
                 x=0.06, y=0.97, ha="left", fontsize=11, color=INK)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.92), ncol=3,
               frameon=False, fontsize=8, labelcolor=INK_2, handlelength=1.2, handleheight=1.0,
               handletextpad=0.5, columnspacing=1.8)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.11, top=0.80, wspace=0.06)
    if path is None:
        return fig
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# --- run --------------------------------------------------------------------------------------

def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    params = cfg["params"]
    stop = StopRule(**cfg.get("stop", {}))
    if quick:
        stop = stop.scaled(0.1)

    points = awgn_ber.build_points(params)
    carrier, pdsch = make_link({**params, "modulation": "QPSK"})
    log(f"{carrier}, FFT {carrier.fft_size}, fs {carrier.sample_rate / 1e6:.2f} MHz, "
        f"{int(data_mask(carrier, pdsch).sum())} data REs/slot, DM-RS symbols {pdsch.dmrs.symbols}")
    log(f"{len(points)} SNR points, stop rule {stop}, workers={workers}")

    def progress(r):
        log(f"  {r.tags['modulation']:>6s}  Eb/N0={r.snr_db:5.1f} dB  BER={r.ber:.3e}  "
            f"errors={r.bit_errors:<6d} slots={r.trials:<4d} ({r.stopped_by}, {r.elapsed_s:.1f}s)")

    results = run_sweep(trial, points, stop, seed=int(cfg.get("seed", 0)), workers=workers, progress=progress)

    rows = []
    for r in results:
        row = r.as_row()
        row["ber_theory"] = float(ber_qam_awgn(r.snr_db, r.tags["modulation"]))
        row["gap_db"] = snr_gap_db(r.ber, r.snr_db, r.tags["modulation"])
        rows.append(row)
    write_csv(rows, outdir / "results.csv")
    awgn_ber.plot(results, outdir / "ber_ofdm_awgn.png", "PDSCH over CP-OFDM in AWGN: simulation vs. theory")
    plot_resource_grid(outdir / "resource_grid.png")
    return awgn_ber.summarize(results, params)
