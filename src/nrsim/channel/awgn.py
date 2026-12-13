"""Additive white Gaussian noise."""

from __future__ import annotations

import numpy as np


def awgn(x: np.ndarray, n0, rng: np.random.Generator) -> np.ndarray:
    """Return x + n with n ~ CN(0, n0), i.e. variance n0/2 per real dimension.

    ``n0`` may be a scalar or broadcastable to ``x`` (e.g. per-resource-element noise).
    """
    x = np.asarray(x)
    sigma = np.sqrt(np.asarray(n0, dtype=float) / 2.0)
    noise = rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
    return x + sigma * noise
