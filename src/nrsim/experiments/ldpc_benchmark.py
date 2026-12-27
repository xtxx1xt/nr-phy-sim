"""Speed of the layered min-sum decoder: plain Python, NumPy and C++ on the same code words.

1. Agreement. All three decode the same noisy code words with early termination, for every variant of
   min-sum. Hard bits, a-posteriori LLRs (compared as raw bytes, so -0.0 differs from 0.0), convergence
   flags and iteration counts must be identical.
2. Speed. The time per code word for a fixed number of iterations on one core. NumPy is measured
   with one code word per call and with a batch, because its cost per call hardly depends on the batch;
   the speed-up is quoted against its best batch. Each time is the fastest of ``repeats`` runs.

Acceptance: identical outputs everywhere, and C++ at least ``min_speedup_vs_numpy`` times faster than the best
NumPy batch on every code. The times themselves depend on the machine and are reported, not checked.
"""

from __future__ import annotations

import platform
import time
from pathlib import Path

import numpy as np

from ..channel import awgn
from ..coding import cpp_available, decode, encode, ldpc_code, rate_match, rate_recover
from ..modulation import demodulate, modulate
from ..plotting import INK, INK_2, save, series_color
from ..results import write_csv
from ..utils import esn0_db_to_n0
from .ldpc_awgn import _MARKERS, _axes

BACKENDS = {"python": "plain Python", "numpy": "NumPy", "cpp": "C++"}
VARIANTS = ("nms", "oms", "ms")


def noisy_words(code_cfg: dict, rate: float, n_words: int, rng: np.random.Generator):
    """A code and decoder input for ``n_words`` random code words, QPSK over AWGN."""
    code = ldpc_code(int(code_cfg["k_info"]), bg=int(code_cfg["bg"]))
    e = 2 * round(code.k_info / rate / 2)
    tx = rate_match(code, encode(code, rng.integers(0, 2, (n_words, code.k_info), dtype=np.uint8)), e, qm=2)
    n0 = float(esn0_db_to_n0(code_cfg["ebn0_db"] + 10 * np.log10(2 * code.k_info / e)))
    y = awgn(modulate(tx.reshape(-1), "QPSK"), n0, rng)
    return code, rate_recover(code, demodulate(y, "QPSK", n0, "logmap").reshape(n_words, e), qm=2)


def identical(a, b) -> bool:
    """Bit-for-bit equality of two decoder results."""
    return bool(a.llr.tobytes() == b.llr.tobytes() and np.array_equal(a.info_bits, b.info_bits)
                and np.array_equal(a.valid, b.valid) and np.array_equal(a.iterations, b.iterations))


def seconds_per_word(code, llr: np.ndarray, repeats: int, **kwargs) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        decode(code, llr, early_stop=False, **kwargs)
        best = min(best, time.perf_counter() - t0)
    return best / llr.shape[0]


def measure(code_cfg: dict, params: dict, backends: list[str], rng: np.random.Generator) -> dict:
    batches = [int(b) for b in params["numpy_batches"]]
    n_check, n_python = int(params["check_words"]), int(params["check_words_python"])
    code, llr = noisy_words(code_cfg, float(params["rate"]), max(batches + [n_check]), rng)

    same, converged = True, 0.0
    for variant in VARIANTS:
        ref = decode(code, llr[:n_check], int(params["max_iter"]), variant, backend="numpy")
        if "cpp" in backends:
            same &= identical(ref, decode(code, llr[:n_check], int(params["max_iter"]), variant, backend="cpp"))
        few = decode(code, llr[:n_python], int(params["max_iter"]), variant, backend="numpy")
        same &= identical(few, decode(code, llr[:n_python], int(params["max_iter"]), variant, backend="python"))
        if variant == params["algorithm"]:
            converged = float(ref.valid.mean())

    kw = {"max_iter": int(params["max_iter"]), "algorithm": params["algorithm"], "alpha": float(params["alpha"])}
    repeats = int(params["repeats"])
    row = {"bg": code.bg, "k_info": code.k_info, "zc": code.zc, "converged": converged, "identical": same,
           "python_ms": 1e3 * seconds_per_word(code, llr[:1], repeats, backend="python", **kw)}
    for b in batches:
        row[f"numpy_batch{b}_ms"] = 1e3 * seconds_per_word(code, llr[:b], repeats, backend="numpy", **kw)
    row["numpy_ms"] = min(row[f"numpy_batch{b}_ms"] for b in batches)
    if "cpp" in backends:
        # The C++ core decodes word by word whatever the batch; 20 words only make the interval long enough to time.
        row["cpp_ms"] = 1e3 * seconds_per_word(code, llr[:min(20, len(llr))], repeats, backend="cpp", **kw)
        row["cpp_mbit_per_s"] = code.k_info / row["cpp_ms"] / 1e3
        row["speedup_vs_numpy"] = row["numpy_ms"] / row["cpp_ms"]
        row["speedup_vs_python"] = row["python_ms"] / row["cpp_ms"]
    return row


def summarize(rows: list[dict], params: dict) -> dict:
    out = {"machine": f"{platform.system()} {platform.machine()}", "iterations": int(params["max_iter"]),
           "cpp_built": all("cpp_ms" in r for r in rows), "identical_outputs": all(r["identical"] for r in rows),
           "codes": {f"BG{r['bg']}, K'={r['k_info']}": {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}
                     for r in rows}}
    out["passed"] = bool(out["cpp_built"] and out["identical_outputs"] and all(
        r["speedup_vs_numpy"] >= float(params["min_speedup_vs_numpy"]) for r in rows))
    return out


def plot(rows: list[dict], params: dict, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    k = [r["k_info"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)
    batch = max(int(b) for b in params["numpy_batches"])
    curves = [("python_ms", BACKENDS["python"], 0, "-"), ("numpy_batch1_ms", "NumPy, one code word per call", 1, "--"),
              (f"numpy_batch{batch}_ms", f"NumPy, {batch} code words per call", 1, "-"), ("cpp_ms", BACKENDS["cpp"], 2, "-")]
    _axes(axes[0], "Information bits per code block K'", "Decoding time per code block (ms)")
    axes[0].set_title(f"One core, {params['max_iter']} iterations of min-sum", color=INK, loc="left", fontsize=10)
    for key, label, i, style in curves:
        if key in rows[0]:
            axes[0].plot(k, [r[key] for r in rows], color=series_color(i), linewidth=1.5, linestyle=style, label=label,
                         marker=_MARKERS[i], markersize=6, markerfacecolor="white", markeredgewidth=1.4)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 12)                        # room for the legend

    _axes(axes[1], "Information bits per code block K'", "Speed-up of C++")
    axes[1].set_title("How many times faster C++ is", color=INK, loc="left", fontsize=10)
    for key, label, i in (("speedup_vs_python", "than plain Python", 0),
                          ("speedup_vs_numpy", "than NumPy at its best batch", 1)):
        if key in rows[0]:
            axes[1].plot(k, [r[key] for r in rows], color=series_color(i), linewidth=1.5, label=label,
                         marker=_MARKERS[i], markersize=6, markerfacecolor="white", markeredgewidth=1.4)
            for r in rows:
                axes[1].annotate(f"{r[key]:.0f}×" if r[key] >= 10 else f"{r[key]:.1f}×", (r["k_info"], r[key]),
                                 xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=INK_2)
    axes[1].set_ylim(1, 3000)
    if axes[1].lines:                                                       # empty without the C++ core
        axes[1].legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(k, [str(v) for v in k])
        ax.xaxis.set_minor_locator(NullLocator())
    return save(fig, path)


def run(cfg: dict, outdir: Path, quick: bool = False, workers: int = 1, log=print) -> dict:
    """``workers`` is ignored: a speed measurement needs the machine to itself."""
    params = dict(cfg["params"])
    if quick:
        params.update(repeats=1, check_words=10, check_words_python=1, codes=params["codes"][:3])
    backends = [b for b in BACKENDS if b != "cpp" or cpp_available()]
    if "cpp" not in backends:
        log("the C++ core is not built (pip install -e . --no-deps); timing Python and NumPy only")
    rng, rows = np.random.default_rng(int(cfg.get("seed", 0))), []
    for c in params["codes"]:
        r = measure(c, params, backends, rng)
        rows.append(r)
        log(f"  BG{r['bg']} K'={r['k_info']:<5d} identical={r['identical']}  python {r['python_ms']:8.1f} ms"
            f"  numpy {r['numpy_ms']:7.2f} ms  c++ {r.get('cpp_ms', float('nan')):6.3f} ms")
    write_csv(rows, outdir / "results.csv")
    plot(rows, params, outdir / "ldpc_speed.png")
    return summarize(rows, params)
