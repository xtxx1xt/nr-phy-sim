"""Linear MIMO detectors for spatial multiplexing: zero forcing and MMSE, with soft-output scaling.

    y = H x + w,   H (Nr x Nt), E[x x^H] = I, w ~ CN(0, N0 I)      (one such equation per resource element)

ZF    x_hat = (H^H H)^-1 H^H y                    interference removed completely, noise amplified:
          noise variance of stream k:  N0 [(H^H H)^-1]_kk

MMSE  z = A H^H y,  A = (H^H H + N0 I)^-1         minimises E|z - x|^2, balances noise against interference:
          z_k = beta_k x_k + (interference + noise),   beta_k = 1 - N0 A_kk,   E|z_k - x_k|^2 = N0 A_kk
          SINR_k = beta_k / (1 - beta_k) = 1 / (N0 A_kk) - 1

The MMSE output is biased (beta_k < 1), and a demapper needs an unbiased symbol, so ``mimo_mmse`` returns
z_k / beta_k with the noise variance 1 / SINR_k. What is left of the other streams is treated as Gaussian noise,
which is an approximation: the interference is a sum of a few QAM symbols. For ZF there is none and the noise
variance is exact.

With one stream both reduce to the one-tap equalisers of ``equalization.py`` (after maximum ratio combining if
Nr > 1), and to each other. With several, SINR_MMSE >= SNR_ZF for every channel, stream and N0.

H must contain the transmit scaling: if the total power is split over Nt layers, pass H / sqrt(Nt).
Both functions work on any batch shape: y (..., Nr), H (..., Nr, Nt) -> x_hat, n0_eff, both (..., Nt).
"""

from __future__ import annotations

import numpy as np


def _gram(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(H^H, H^H H); refuses more layers than receive antennas, where H^H H is singular."""
    H = np.asarray(H)
    if H.ndim < 2 or H.shape[-1] > H.shape[-2]:
        raise ValueError(f"need H of shape (..., Nr, Nt) with Nt <= Nr, got {H.shape}")
    Hh = np.conj(np.swapaxes(H, -1, -2))
    return Hh, Hh @ H


def _diag(A: np.ndarray) -> np.ndarray:
    return np.real(np.diagonal(A, axis1=-2, axis2=-1))


def mimo_zf(y: np.ndarray, H: np.ndarray, n0: float) -> tuple[np.ndarray, np.ndarray]:
    Hh, G = _gram(H)
    G_inv = np.linalg.inv(G)
    x_hat = (G_inv @ (Hh @ np.asarray(y)[..., None]))[..., 0]
    return x_hat, n0 * _diag(G_inv)


def mimo_mmse_biased(y: np.ndarray, H: np.ndarray, n0: float) -> tuple[np.ndarray, np.ndarray]:
    """The textbook MMSE estimate z and its bias beta (E|z_k - x_k|^2 = 1 - beta_k)."""
    Hh, G = _gram(H)
    A = np.linalg.inv(G + n0 * np.eye(G.shape[-1]))
    z = (A @ (Hh @ np.asarray(y)[..., None]))[..., 0]
    return z, 1.0 - n0 * _diag(A)


def mimo_mmse(y: np.ndarray, H: np.ndarray, n0: float) -> tuple[np.ndarray, np.ndarray]:
    z, beta = mimo_mmse_biased(y, H, n0)
    return z / beta, (1.0 - beta) / beta


MIMO_DETECTORS = {"zf": mimo_zf, "mmse": mimo_mmse}


def mimo_sinr(H: np.ndarray, n0: float, detector: str) -> np.ndarray:
    """Post-detection SINR (linear) of every stream, from the channel alone: the formulas in the module docstring."""
    _, G = _gram(H)
    if detector == "zf":
        return 1.0 / (n0 * _diag(np.linalg.inv(G)))
    if detector == "mmse":
        return 1.0 / (n0 * _diag(np.linalg.inv(G + n0 * np.eye(G.shape[-1])))) - 1.0
    raise ValueError(f"detector must be one of {sorted(MIMO_DETECTORS)}")
