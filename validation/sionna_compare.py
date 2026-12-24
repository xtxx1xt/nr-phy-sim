"""LDPC coding chain of nrsim against NVIDIA Sionna, same configuration.

    pip install -r validation/requirements-sionna.txt && pip install --no-deps -e .
    python validation/sionna_compare.py -j 0           full run (~30 min on 4 cores; Sionna's decoder takes most of it)
    python validation/sionna_compare.py -j 0 --quick   10x fewer code words
    python validation/sionna_compare.py --vectors      only write the golden vectors for tests/

Sionna is an independent implementation of 38.212, so agreement rules out errors that a self-test
cannot see (a wrong table entry used by both encoder and decoder, a shifted LLR scale, ...).

1. Bits. CRC24A, base graph choice, LDPC encoding, RV0 rate matching and bit interleaving must give
   identical bits, for several block lengths, rates and modulation orders on both base graphs.
2. Block error rate at K' = 1024 (1000 payload bits + CRC24A), R = 1/3, 1/2, 2/3, QPSK over AWGN,
   20 layered iterations. Each simulator runs its own complete chain: CRC, encoder, rate matching,
   mapper, demapper, decoder. Both get the same payloads and the same noise samples, so the
   difference between the curves is free of most of the sampling noise.
   Acceptance: |difference| <= 0.2 dB at BLER 0.1 for every rate and decoder.

Known differences, left as each simulator has them: Sionna works in float32, clips messages to +-20
and always runs all iterations; nrsim works in float64 and stops a code word once its checks hold.
Sionna has no normalised min-sum, so its plain min-sum is scaled by 0.75 through its decoder hook.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nrsim.coding import crc_attach, decode, encode, ldpc_code, rate_match, rate_recover, select_base_graph
from nrsim.modulation import demodulate, modulate
from nrsim.results import write_csv

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD, K_PRIME, MAX_ITER, TARGET, LIMIT_DB = 1000, 1024, 20, 0.1, 0.2
RATES = {"R = 1/3": 3072, "R = 1/2": 2048, "R = 2/3": 1536}
DECODERS = {
    "BP": {"algorithm": "bp"},
    "offset min-sum, β = 0.5": {"algorithm": "oms", "beta": 0.5},
    "normalised min-sum, α = 0.75": {"algorithm": "nms", "alpha": 0.75},
}
EBN0_DB = {     # points around BLER 0.1
    ("R = 1/3", "BP"): (0.15, 0.35, 0.55),
    ("R = 1/3", "offset min-sum, β = 0.5"): (0.4, 0.6, 0.8),
    ("R = 1/3", "normalised min-sum, α = 0.75"): (0.65, 0.85, 1.05),
    ("R = 1/2", "BP"): (0.8, 1.0, 1.2),
    ("R = 1/2", "offset min-sum, β = 0.5"): (0.9, 1.1, 1.3),
    ("R = 1/2", "normalised min-sum, α = 0.75"): (1.0, 1.2, 1.4),
    ("R = 2/3", "BP"): (1.6, 1.8, 2.0),
    ("R = 2/3", "offset min-sum, β = 0.5"): (1.7, 1.9, 2.1),
    ("R = 2/3", "normalised min-sum, α = 0.75"): (1.7, 1.9, 2.1),
}
WORDS, CHUNK = 1000, 50           # code words per point, per task
BIT_CASES = [                     # (K', E, Q_m); the base graph follows from 38.212 Section 7.2.2
    (1024, 3072, 2), (1024, 2048, 2), (1024, 1536, 2), (1024, 2048, 4), (1024, 1536, 6), (1024, 2048, 8),
    (40, 120, 2), (300, 900, 4), (600, 2400, 2), (3000, 9000, 6), (3840, 7680, 2),
    (4000, 8000, 4), (8448, 25344, 2), (8448, 16896, 6), (6000, 7200, 8),
]


def _sionna():
    import torch

    torch.set_num_threads(1)
    from sionna.phy import fec, mapping

    return torch, fec, mapping


def sionna_bits(k_prime: int, e: int, qm: int, payload: np.ndarray) -> tuple[np.ndarray, int]:
    """Payload -> CRC24A -> coded bits, and the base graph Sionna chose."""
    torch, fec, _ = _sionna()
    enc = fec.ldpc.LDPC5GEncoder(k_prime, e, num_bits_per_symbol=qm)
    c = enc(fec.crc.CRCEncoder("CRC24A")(torch.tensor(payload, dtype=torch.float32)))
    return c.numpy().astype(np.uint8), (1 if enc.pcm.shape[1] == 68 * enc.z else 2)


def nrsim_bits(k_prime: int, e: int, qm: int, payload: np.ndarray) -> tuple[np.ndarray, int]:
    bg = select_base_graph(k_prime, k_prime / e)
    code = ldpc_code(k_prime, bg=bg)
    return rate_match(code, encode(code, crc_attach(payload, "24A")), e, rv=0, qm=qm), bg


def compare_bits(n_words: int = 20) -> list[dict]:
    rows = []
    for i, (k, e, qm) in enumerate(BIT_CASES):
        payload = np.random.default_rng([2026, i]).integers(0, 2, (n_words, k - 24), dtype=np.uint8)
        (a, bg_a), (b, bg_b) = sionna_bits(k, e, qm, payload), nrsim_bits(k, e, qm, payload)
        rows.append({"k_prime": k, "e": e, "qm": qm, "bg": bg_b, "code_words": n_words,
                     "identical": bool(bg_a == bg_b and np.array_equal(a, b))})
    return rows


def write_vectors(path: Path) -> None:
    """Sionna's coded bits for every bit case: tests/ checks nrsim against them without Sionna installed."""
    out = {}
    for i, (k, e, qm) in enumerate(BIT_CASES):
        payload = np.random.default_rng([38212, i]).integers(0, 2, (1, k - 24), dtype=np.uint8)
        out[f"payload_{k}_{e}_{qm}"] = np.packbits(payload[0])
        out[f"coded_{k}_{e}_{qm}"] = np.packbits(sionna_bits(k, e, qm, payload)[0][0])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)


_CACHE: dict = {}


def _sionna_chain(rate: str, decoder: str):
    """Sionna blocks for one configuration (building the decoder is slow, so once per process)."""
    if (rate, decoder) not in _CACHE:
        torch, fec, mapping = _sionna()
        from sionna.phy.fec.ldpc.decoding import cn_update_minsum

        enc = fec.ldpc.LDPC5GEncoder(K_PRIME, RATES[rate], num_bits_per_symbol=2)
        scaled = lambda msg, mask, clip=None: 0.75 * cn_update_minsum(msg, mask, clip)  # noqa: E731
        update = {"bp": "boxplus-phi", "oms": "offset-minsum", "nms": scaled}[DECODERS[decoder]["algorithm"]]
        qpsk = mapping.Constellation("qam", 2)
        _CACHE[rate, decoder] = (
            torch, fec.crc.CRCEncoder("CRC24A"), enc, mapping.Mapper(constellation=qpsk),
            mapping.Demapper("app", constellation=qpsk),
            fec.ldpc.LDPC5GDecoder(enc, cn_update=update, cn_schedule="layered", num_iter=MAX_ITER))
    return _CACHE[rate, decoder]


def bler_task(task) -> dict:
    rate, decoder, ebn0_db, n_words, seed = task
    rng = np.random.default_rng(seed)
    e = RATES[rate]
    payload = rng.integers(0, 2, (n_words, PAYLOAD), dtype=np.uint8)
    noise = (rng.standard_normal((n_words, e // 2)) + 1j * rng.standard_normal((n_words, e // 2))) / np.sqrt(2)
    n0 = 10 ** (-ebn0_db / 10) / (2 * K_PRIME / e)            # Eb counts the K' bits, as in ldpc_awgn

    torch, crc, enc, mapper, demapper, dec = _sionna_chain(rate, decoder)
    with torch.no_grad():
        x = mapper(enc(crc(torch.tensor(payload, dtype=torch.float32))))
        y = x + torch.tensor(np.sqrt(n0) * noise, dtype=x.dtype)
        wrong_s = (dec(demapper(y, torch.tensor(n0, dtype=torch.float32))).numpy()[:, :PAYLOAD] != payload).any(axis=1)

    code = ldpc_code(K_PRIME)
    tx, _ = nrsim_bits(K_PRIME, e, 2, payload)
    y = modulate(tx.reshape(-1), "QPSK") + np.sqrt(n0) * noise.reshape(-1)
    llr = demodulate(y, "QPSK", n0, "logmap").reshape(n_words, e)
    res = decode(code, rate_recover(code, llr, rv=0, qm=2), max_iter=MAX_ITER, **DECODERS[decoder])
    wrong_n = (res.info_bits[:, :PAYLOAD] != payload).any(axis=1)
    return {"rate": rate, "decoder": decoder, "ebn0_db": ebn0_db, "blocks": n_words,
            "nrsim_errors": int(wrong_n.sum()), "sionna_errors": int(wrong_s.sum()),
            "only_nrsim_wrong": int((wrong_n & ~wrong_s).sum()), "only_sionna_wrong": int((wrong_s & ~wrong_n).sum())}


def ebn0_at(points, target: float) -> float:
    """Eb/N0 where a list of (Eb/N0, BLER) crosses ``target``, log-linear interpolation."""
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if y0 >= target > y1 > 0:
            return x0 + (np.log(y0) - np.log(target)) / (np.log(y0) - np.log(y1)) * (x1 - x0)
    return float("nan")


def compare_bler(quick: bool, workers: int) -> tuple[list[dict], list[dict]]:
    words, tasks = WORDS // 10 if quick else WORDS, []
    for i, ((rate, dec), points) in enumerate(EBN0_DB.items()):
        for j, x in enumerate(points):
            tasks += [(rate, dec, x, CHUNK, (2026, i, j, c)) for c in range(words // CHUNK)]
    rows: dict = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers or os.cpu_count(), mp_context=mp.get_context("spawn")) as pool:
        for n, r in enumerate(pool.map(bler_task, tasks), 1):
            acc = rows.setdefault((r["rate"], r["decoder"], r["ebn0_db"]), {**r, **{k: 0 for k in r if k not in (
                "rate", "decoder", "ebn0_db")}})
            for k in r:
                if k not in ("rate", "decoder", "ebn0_db"):
                    acc[k] += r[k]
            if n % 50 == 0:
                print(f"  {n}/{len(tasks)} tasks, {time.perf_counter() - t0:.0f} s", flush=True)
    rows = list(rows.values())
    gaps = []
    for rate, dec in EBN0_DB:
        own = [r for r in rows if (r["rate"], r["decoder"]) == (rate, dec)]
        at = {s: ebn0_at([(r["ebn0_db"], r[f"{s}_errors"] / r["blocks"]) for r in own], TARGET)
              for s in ("nrsim", "sionna")}
        gap = at["nrsim"] - at["sionna"]
        gaps.append({"rate": rate, "decoder": dec, "nrsim_ebn0_db": round(at["nrsim"], 3),
                     "sionna_ebn0_db": round(at["sionna"], 3), "difference_db": round(gap, 3),
                     "passed": bool(abs(gap) <= LIMIT_DB)})
    return rows, gaps


def plot(rows, path: Path):
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt

    from nrsim.experiments.ldpc_awgn import _axes
    from nrsim.plotting import INK, INK_2, save, series_color

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.2), dpi=150, sharey=True)
    for ax, rate in zip(axes, RATES):
        _axes(ax, "Eb/N0 (dB)", "Block error rate" if rate == "R = 1/3" else "")
        ax.set_title(f"{rate}, E = {RATES[rate]}", color=INK, loc="left", fontsize=10)
        for i, dec in enumerate(DECODERS):
            own = [r for r in rows if (r["rate"], r["decoder"]) == (rate, dec)]
            x = [r["ebn0_db"] for r in own]
            ax.plot(x, [r["nrsim_errors"] / r["blocks"] for r in own], color=series_color(i), linewidth=1.3)
            ax.plot(x, [r["sionna_errors"] / r["blocks"] for r in own], color=series_color(i), linestyle="none",
                    marker="o", markersize=6, markerfacecolor="none", markeredgewidth=1.4)
        ax.axhline(TARGET, color=INK_2, linewidth=0.8, linestyle=":")
        ax.set_ylim(8e-3, 1.0)
    key = [Line2D([], [], color=series_color(i), linewidth=3, label=d) for i, d in enumerate(DECODERS)]
    key += [Line2D([], [], color=INK_2, linewidth=1.3, label="nrsim"),
            Line2D([], [], color=INK_2, linestyle="none", marker="o", markerfacecolor="none", label="Sionna")]
    axes[0].legend(handles=key, loc="lower left", frameon=False, fontsize=8, labelcolor=INK_2)
    return save(fig, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-j", "--workers", type=int, default=1, help="processes; 0 = all cores")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--vectors", action="store_true", help="write tests/data/sionna_ldpc_vectors.npz and stop")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sionna_compare")
    args = ap.parse_args()
    if args.vectors:
        write_vectors(ROOT / "tests" / "data" / "sionna_ldpc_vectors.npz")
        return 0
    import matplotlib
    import sionna

    matplotlib.use("Agg")
    t0 = time.perf_counter()
    bits = compare_bits()
    print(f"coded bits identical in {sum(r['identical'] for r in bits)} of {len(bits)} configurations", flush=True)
    rows, gaps = compare_bler(args.quick, args.workers)
    for g in gaps:
        print(f"  {g['rate']}  {g['decoder']:30s} nrsim {g['nrsim_ebn0_db']:.3f} dB  Sionna {g['sionna_ebn0_db']:.3f} dB  "
              f"difference {g['difference_db']:+.3f} dB")
    write_csv(rows, args.out / "results.csv")
    plot(rows, args.out / "bler_vs_sionna.png")
    summary = {"sionna_version": sionna.__version__, "quick": args.quick, "bler_target": TARGET, "limit_db": LIMIT_DB,
               "coded_bits": bits, "bler": gaps,
               "passed": all(r["identical"] for r in bits) and all(g["passed"] for g in gaps),
               "elapsed_s": round(time.perf_counter() - t0, 1)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PASS" if summary["passed"] else "FAIL")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
