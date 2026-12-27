"""Layered min-sum decoding in plain Python: one check at a time, no arrays, no SIMD.

This is the algorithm as a textbook writes it. It is far too slow for simulations and exists for two reasons:
as an implementation simple enough to check by eye, which the NumPy and C++ decoders must match bit for
bit, and as the baseline of ``configs/ldpc_benchmark.yaml``.
"""

from __future__ import annotations

import numpy as np


def _decode_word(post: list[float], checks: list[list[int]], max_iter: int, alpha: float, beta: float, clip: float,
                 early_stop: bool) -> tuple[bool, int]:
    """Decodes ``post`` in place. ``checks`` lists the variables of every parity check, layer by layer."""
    msgs = [[0.0] * len(variables) for variables in checks]
    for it in range(1, max_iter + 1):
        for variables, r in zip(checks, msgs):
            m1 = m2 = float("inf")                       # smallest and second smallest |q|
            odd = False                                  # parity of the number of negative inputs
            q = []
            for v, old in zip(variables, r):
                x = post[v] - old
                q.append(x)
                a = abs(x)
                if a < m1:
                    m1, m2 = a, m1
                elif a < m2:
                    m2 = a
                if x < 0:
                    odd = not odd
            for e, (v, x) in enumerate(zip(variables, q)):
                m = max(alpha * (m2 if abs(x) == m1 else m1) - beta, 0.0)
                r[e] = -m if (x < 0) != odd else m       # the sign of the product of all other inputs
                post[v] = min(max(x + r[e], -clip), clip)
        if (early_stop or it == max_iter) and all(sum(post[v] < 0 for v in vs) % 2 == 0 for vs in checks):
            return True, it
    return False, max_iter


def decode_min_sum(code, llr: np.ndarray, max_iter: int, alpha: float, beta: float, clip: float,
                   early_stop: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LLRs (B, n_full) -> (posterior LLRs, all checks satisfied, iterations used), one word at a time."""
    z = code.zc
    checks = [[int(j) * z + (k + int(p)) % z for j, p in zip(cols, shifts)]
              for cols, shifts in code.layers for k in range(z)]
    words = [row.tolist() for row in llr]                # Python floats, the same 64-bit numbers
    status = [_decode_word(w, checks, max_iter, alpha, beta, clip, early_stop) for w in words]
    return (np.array(words).reshape(llr.shape), np.array([ok for ok, _ in status], dtype=bool),
            np.array([it for _, it in status], dtype=int))
