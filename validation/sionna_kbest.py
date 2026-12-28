"""K-best LLRs of NVIDIA Sionna, stored as golden vectors for tests/test_kbest.py.

    pip install -r validation/requirements-sionna.txt && pip install --no-deps -e .
    python validation/sionna_kbest.py              writes tests/data/sionna_kbest_vectors.npz (a few seconds)

Sionna's detector sorts the columns of H by falling norm, uses a plain QR and keeps K leaves; the test gives nrsim the same
order, no sorting of its own, and cuts its list to K. Both then have to produce the same LLRs, clipped to +-20.

Sionna 2.2.1 needs a correction in its real-valued mode (``use_real_rep=True``): it normalises the amplitudes with
``torch.std``, which divides by L - 1 instead of L, so 16QAM comes out smaller by sqrt(3/4) (0.274 instead of 0.316). The
script puts the right amplitudes back. The complex mode is not affected and serves as the check: with K at its maximum
both modes are the maximum-likelihood detector and must agree, which they do only after the correction.

I and Q columns of one stream have the same norm, so rounding decides which of them Sionna searches first. nrsim always
takes I as the outer column; the few REs (about 1 in 40) where Sionna does not are left out, as the lists may differ.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sionna.phy.mimo import KBestDetector

from nrsim.modulation import bits_per_symbol, constellation

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "sionna_kbest_vectors.npz"
CASES = [("16QAM", 2, 256, 0.05), ("16QAM", 4, 4, 0.03), ("16QAM", 4, 16, 0.03), ("64QAM", 2, 16, 0.01),
         ("QPSK", 4, 8, 0.2)]                                                    # modulation, antennas, K, N0
RES, DRAWN = 40, 80


def sionna_llr(y, H, n0: float, name: str, k: int, real: bool) -> np.ndarray:
    points, _ = constellation(name)
    nt = H.shape[-1]
    det = KBestDetector("bit", nt, k, constellation_type="qam", num_bits_per_symbol=bits_per_symbol(name),
                        use_real_rep=real, precision="double")
    if real:
        fix = np.abs(points.real).min() / det._constellation.abs().min().item()
        det._constellation, det._sym_pattern = det._constellation * fix, det._sym_pattern * fix
    cov = noise_covariance(H, n0)
    return -det(torch.tensor(y), torch.tensor(H), torch.tensor(cov)).cpu().numpy()      # Sionna: ln P(1) / P(0)


def noise_covariance(H, n0: float) -> np.ndarray:
    return np.broadcast_to(n0 * np.eye(H.shape[1], dtype=complex), (len(H), H.shape[1], H.shape[1])).copy()


def i_before_q(H, n0: float) -> np.ndarray:
    """REs where Sionna's real-valued column order has I before Q for every stream."""
    nt = H.shape[-1]
    det = KBestDetector("bit", nt, 1, constellation_type="qam", num_bits_per_symbol=2, use_real_rep=True,
                        precision="double")
    y = torch.zeros(H.shape[:2], dtype=torch.complex128)
    order = det._preprocessing(y, torch.tensor(H), torch.tensor(noise_covariance(H, n0)))[2]
    place = np.argsort(order.cpu().numpy(), axis=1)
    return np.all(place[:, :nt] < place[:, nt:], axis=1)


def main():
    rng = np.random.default_rng(15)
    cn = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)) / np.sqrt(2)  # noqa: E731
    data = {}
    for name, nt, k, n0 in CASES:
        points, _ = constellation(name)
        H = cn(DRAWN, nt, nt) / np.sqrt(nt)
        H = H[i_before_q(H, n0)][:RES]
        assert len(H) == RES
        y = np.einsum("srt,st->sr", H, points[rng.integers(0, len(points), (RES, nt))]) + np.sqrt(n0) * cn(RES, nt)
        llr = sionna_llr(y, H, n0, name, k, real=True)
        if k >= len(points) ** nt:
            assert np.allclose(llr, sionna_llr(y, H, n0, name, k, real=False), atol=1e-9), "real and complex mode differ"
        key = f"{name}_{nt}_{k}"
        data.update({f"y_{key}": y, f"H_{key}": H, f"n0_{key}": n0, f"llr_{key}": llr})
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
