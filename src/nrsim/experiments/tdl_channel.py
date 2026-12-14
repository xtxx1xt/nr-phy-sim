"""Characterise the TDL channel model against its definition (38.901 Section 7.7.2).

Checks (all must pass for ``--check``):
  1. each table has rms delay spread 1 (catches a mistyped delay or power);
  2. measured average tap powers reproduce the scaled power-delay profile (rms delay spread);
  3. ensemble time autocorrelation of the tap gains equals J0(2 pi f_D tau) (Jakes);
  4. frequency correlation of H(f) equals the Fourier transform of the power-delay profile;
  5. a static channel shorter than the CP gives exactly Y = H X after OFDM (ideal CSI is right);
  6. |H|^2 is exponentially distributed (Rayleigh), including the deep-fade tail that sets the
     high-SNR BER: P(|H|^2 < x) = 1 - exp(-x) within 4 binomial standard deviations.

Figures: power-delay profiles, time and frequency correlation, and |H| over time and frequency.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import j0

from .. import ofdm
from ..channel import TDL_TABLES, TDLChannel, TDLModel
from ..channel.tdl import rms_delay_spread
from ..metrics import evm_db
from ..modulation import modulate
from ..nr import Carrier, PdschConfig, map_to_grid, n_data_re
from ..plotting import INK, INK_2, new_axes, save, series_color
from ..results import write_csv

PROFILES = ["TDL-A", "TDL-C"]


def _realisations(model: TDLModel, fs: float, n: int, seed: int) -> list[TDLChannel]:
    rng = np.random.default_rng(seed)
    return [TDLChannel(model, fs, rng) for _ in range(n)]


def check_tables() -> dict:
    out = {}
    for name, tab in TDL_TABLES.items():
        out[name] = rms_delay_spread(tab[:, 0], 10 ** (tab[:, 1] / 10))
    return out


def measured_pdp(model: TDLModel, fs: float, n: int, seed: int) -> np.ndarray:
    chans = _realisations(model, fs, n, seed)
    g = np.stack([c.gains_at(np.array([0.0]))[0] for c in chans])          # (n, P)
    return np.mean(np.abs(g) ** 2, axis=0)


def time_autocorrelation(model: TDLModel, fs: float, lags_s: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Ensemble E[g_p(t) g_p*(0)] / P_p, averaged over taps (real part)."""
    acc = np.zeros(lags_s.size, dtype=complex)
    for c in _realisations(model, fs, n, seed):
        g = c.gains_at(lags_s)                                              # (T, P)
        acc += np.mean(g * np.conj(g[:1]) / model.powers[None, :], axis=1)
    return (acc / n).real


def frequency_correlation(model: TDLModel, carrier: Carrier, max_shift: int, n: int, seed: int):
    """|E[H(k) H*(k+dk)]| / E|H|^2 for dk = 0..max_shift (static realisations)."""
    acc = np.zeros(max_shift + 1, dtype=complex)
    power = 0.0
    static = TDLModel(model.profile, model.delay_spread_s, 0.0, model.n_sinusoids)
    for c in _realisations(static, carrier.sample_rate, n, seed):
        h = c.frequency_response(np.repeat(c.gains_at(np.array([0.0])), carrier.slot_samples(0), 0),
                                 carrier)[:, 0]
        power += np.mean(np.abs(h) ** 2)
        for dk in range(max_shift + 1):
            acc[dk] += np.mean(h[: h.size - dk] * np.conj(h[dk:]))
    return np.abs(acc) / power


def frequency_correlation_theory(model: TDLModel, df_hz: np.ndarray) -> np.ndarray:
    return np.abs(np.exp(-2j * np.pi * df_hz[:, None] * model.delays_s[None, :]) @ model.powers)


def rayleigh_tail(model: TDLModel, carrier: Carrier, n: int, seed: int,
                  xs=(1e-3, 1e-2, 1e-1, 1.0)) -> list[dict]:
    """Empirical P(|H|^2 < x) from n static realisations, 5 subcarriers ~3.7 MHz apart each."""
    static = TDLModel(model.profile, model.delay_spread_s, 0.0, model.n_sinusoids)
    bins = carrier.fft_bins[:: max(1, carrier.n_sc // 5)][:5]
    p = []
    for c in _realisations(static, carrier.sample_rate, n, seed):
        S = np.fft.fft(c.filters, carrier.fft_size, axis=1)[:, bins]
        p.append(np.abs(c.gains_at(np.array([0.0])) @ S)[0] ** 2)
    p = np.concatenate(p)
    out = []
    for x in xs:
        expected = 1 - np.exp(-x)
        count = int(np.sum(p < x))
        sigma = np.sqrt(p.size * expected * (1 - expected))
        out.append({"x": x, "measured": count / p.size, "rayleigh": expected,
                    "z": (count - p.size * expected) / sigma})
    return out


def static_exactness(carrier: Carrier, seed: int) -> float:
    """EVM (dB) of Y vs H X for a static, short TDL-C channel (should be ~ -270 dB)."""
    rng = np.random.default_rng(seed)
    ch = TDLChannel(TDLModel("TDL-C", 30e-9, 0.0), carrier.sample_rate, rng)
    cfg = PdschConfig()
    X = map_to_grid(modulate(rng.integers(0, 2, 2 * n_data_re(carrier, cfg), dtype=np.int8), "QPSK"),
                    carrier, cfg, 0)
    out = ch(ofdm.modulate(X, carrier, 0))
    Y = ofdm.demodulate(out.y, carrier, 0)
    H = ch.frequency_response(out.gains, carrier, 0)
    m = X != 0
    return evm_db(H[m] * X[m], Y[m])


# --- figures ----------------------------------------------------------------------------------

def plot_pdp(measured: dict, ds_ns: float, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), dpi=150, sharey=True)
    for i, (ax, name) in enumerate(zip(axes, PROFILES)):
        tab = TDL_TABLES[name]
        p = 10 ** (tab[:, 1] / 10)
        p_db = 10 * np.log10(p / p.sum())
        c = series_color(i)
        ax.vlines(tab[:, 0] * ds_ns, -40, p_db, color=c, linewidth=1.5)
        ax.plot(tab[:, 0] * ds_ns, p_db, "o", color=c, markersize=4, label="38.901 table")
        ax.plot(tab[:, 0] * ds_ns, 10 * np.log10(measured[name]), "x", color=INK, markersize=5,
                label="measured mean |g|^2")
        ax.set_title(f"{name}, DS = {ds_ns:g} ns", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("delay (ns)", color=INK_2)
        ax.grid(True, color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK_2)
    axes[0].set_ylabel("tap power (dB, total = 0 dB)", color=INK_2)
    axes[0].set_ylim(-40, 0)
    axes[1].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper right")
    fig.tight_layout()
    return save(fig, path)


def plot_time_corr(x_norm: np.ndarray, rho: np.ndarray, fd: float, path):
    fig, ax = new_axes("f_D x tau", "normalised autocorrelation",
                       f"Tap-gain time correlation, f_D = {fd:g} Hz: simulation vs. J0(2 pi f_D tau)", logy=False)
    xx = np.linspace(0, x_norm.max(), 400)
    ax.plot(xx, j0(2 * np.pi * xx), color=series_color(0), linewidth=1.5, label="J0 (Jakes)")
    ax.plot(x_norm, rho, "o", markersize=5, markerfacecolor="white", markeredgecolor=series_color(0),
            markeredgewidth=1.5, label="simulation (ensemble)")
    ax.axhline(0, color="#c2c2c2", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    return save(fig, path)


def plot_freq_corr(curves: dict, scs_hz: float, path):
    fig, ax = new_axes("frequency separation (MHz)", "|frequency correlation|",
                       "Frequency correlation of H: simulation vs. Fourier transform of the PDP", logy=False)
    for i, (label, (sim, model)) in enumerate(curves.items()):
        df = np.arange(sim.size) * scs_hz
        dd = np.linspace(0, df.max(), 400)
        c = series_color(i)
        ax.plot(dd / 1e6, frequency_correlation_theory(model, dd), color=c, linewidth=1.5, label=label)
        step = max(1, sim.size // 25)
        ax.plot(df[::step] / 1e6, sim[::step], "o", markersize=4, markerfacecolor="white",
                markeredgecolor=c, markeredgewidth=1.2)
    ax.axhline(0.5, color="#c2c2c2", linewidth=0.8, linestyle="--")
    ax.annotate("0.5: coherence bandwidth", (0.02, 0.5), xycoords=("axes fraction", "data"),
                xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK_2)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    return save(fig, path)


def plot_time_frequency(model: TDLModel, carrier: Carrier, n_slots: int, seed: int, path):
    import matplotlib.pyplot as plt
    ch = TDLChannel(model, carrier.sample_rate, np.random.default_rng(seed))
    cols = []
    t0 = 0.0
    for slot in range(n_slots):
        n = carrier.slot_samples(slot)
        g = ch.sample_gains(n, t0)
        cols.append(ch.frequency_response(g, carrier, slot))
        t0 += n / carrier.sample_rate
    H = np.concatenate(cols, axis=1)
    t_ms = np.arange(H.shape[1] + 1) * (t0 / H.shape[1]) * 1e3
    f_mhz = (np.arange(carrier.n_sc + 1) - carrier.n_sc / 2) * carrier.scs_hz / 1e6
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    mesh = ax.pcolormesh(t_ms, f_mhz, 20 * np.log10(np.abs(H)), cmap="Blues", vmin=-25, vmax=8, shading="flat")
    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label("|H| (dB)", color=INK_2)
    cb.ax.tick_params(colors=INK_2)
    cb.outline.set_visible(False)
    ax.set_xlabel("time (ms)", color=INK_2)
    ax.set_ylabel("frequency (MHz)", color=INK_2)
    ax.tick_params(colors=INK_2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"One {model.profile} realisation: DS {model.delay_spread_s * 1e9:g} ns, "
                 f"f_D {model.max_doppler_hz:g} Hz, {n_slots} slots", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    return save(fig, path)


# --- run --------------------------------------------------------------------------------------

def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    p = cfg["params"]
    seed = int(cfg.get("seed", 0))
    n = int(p.get("realisations", 1000)) // (10 if quick else 1)
    ds = float(p.get("delay_spread_ns", 100)) * 1e-9
    fd = float(p.get("max_doppler_hz", 100))
    carrier = Carrier(mu=int(p.get("mu", 1)), n_rb=int(p.get("n_rb", 51)))
    tol = float(p.get("correlation_tolerance", 0.05))

    tables = check_tables()
    log("table rms delay spreads: " + ", ".join(f"{k} {v:.5f}" for k, v in tables.items()))

    rows, measured = [], {}
    for name in PROFILES:
        model = TDLModel(name, ds, fd)
        measured[name] = measured_pdp(model, carrier.sample_rate, n, seed)
        ds_meas = rms_delay_spread(model.delays_s, measured[name])
        rows.append({"check": f"{name} rms delay spread (ns)", "target": ds * 1e9, "measured": ds_meas * 1e9})
        log(f"{name}: measured rms DS {ds_meas * 1e9:.2f} ns (target {ds * 1e9:g})")

    model = TDLModel(p.get("profile", "TDL-C"), ds, fd)
    lags = np.linspace(0, 3.0 / fd, 31)
    rho = time_autocorrelation(model, carrier.sample_rate, lags, n, seed + 1)
    err_t = float(np.max(np.abs(rho - j0(2 * np.pi * fd * lags))))
    rows.append({"check": "max |time autocorrelation - J0|", "target": 0.0, "measured": err_t})
    log(f"time autocorrelation vs J0: max error {err_t:.4f}")

    max_shift = int(p.get("max_shift_subcarriers", 200))
    fcurves, err_f = {}, 0.0
    for name in PROFILES:
        m = TDLModel(name, ds, 0.0)
        sim = frequency_correlation(m, carrier, max_shift, n, seed + 2)
        th = frequency_correlation_theory(m, np.arange(max_shift + 1) * carrier.scs_hz)
        err_f = max(err_f, float(np.max(np.abs(sim - th))))
        fcurves[f"{name}, DS {ds * 1e9:g} ns"] = (sim, m)
    rows.append({"check": "max |frequency correlation - theory|", "target": 0.0, "measured": err_f})
    log(f"frequency correlation vs PDP transform: max error {err_f:.4f}")

    n_tail = int(p.get("tail_realisations", 20000)) // (10 if quick else 1)
    tail = rayleigh_tail(model, carrier, n_tail, seed + 5)
    for t in tail:
        rows.append({"check": f"P(|H|^2 < {t['x']:g})", "target": t["rayleigh"], "measured": t["measured"]})
        log(f"P(|H|^2 < {t['x']:g}) = {t['measured']:.5f} vs Rayleigh {t['rayleigh']:.5f} (z = {t['z']:+.2f})")
    max_z = float(max(abs(t["z"]) for t in tail))

    exact = static_exactness(carrier, seed + 3)
    rows.append({"check": "static channel: Y vs H X (dB)", "target": "< -200", "measured": exact})
    log(f"static channel, ideal CSI: Y vs H X = {exact:.1f} dB")

    write_csv(rows, outdir / "checks.csv")
    plot_pdp(measured, ds * 1e9, outdir / "pdp.png")
    plot_time_corr(fd * lags, rho, fd, outdir / "time_correlation.png")
    plot_freq_corr(fcurves, carrier.scs_hz, outdir / "frequency_correlation.png")
    tf = p.get("time_frequency_plot", {}) or {}
    plot_time_frequency(TDLModel(tf.get("profile", "TDL-C"), float(tf.get("delay_spread_ns", 300)) * 1e-9,
                                 float(tf.get("max_doppler_hz", 200))),
                        carrier, int(tf.get("slots", 20)), seed + 4, outdir / "channel_time_frequency.png")

    ds_ok = all(abs(r["measured"] / r["target"] - 1) < 0.05 for r in rows[:2])
    passed = (all(abs(v - 1) < 1e-3 for v in tables.values()) and ds_ok
              and err_t < tol and err_f < tol and exact < -200 and max_z < 4)
    return {"table_rms_delay_spread": {k: round(v, 5) for k, v in tables.items()},
            "time_corr_max_error": round(err_t, 4), "freq_corr_max_error": round(err_f, 4),
            "rayleigh_tail_max_z": round(max_z, 2),
            "static_exactness_db": round(exact, 1), "tolerance": tol, "passed": bool(passed)}
