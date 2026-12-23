"""Cyclic redundancy checks, 3GPP TS 38.212 Section 5.1.

The parity bits p_0 .. p_{L-1} make the polynomial

    a_0 D^{A+L-1} + ... + a_{A-1} D^L + p_0 D^{L-1} + ... + p_{L-1}

divisible by the generator g(D) over GF(2): p is the remainder of a(D) D^L, highest power first.
The registers start at zero and nothing is inverted, so the CRC is linear:
crc(a ^ b) = crc(a) ^ crc(b). Two consequences used elsewhere:

  * the all-zero block has an all-zero CRC and passes the check;
  * whether a received block passes depends only on its error pattern e, never on the data: the
    error goes undetected exactly when g(D) divides e(D).

Implementation: by linearity the remainder is the XOR of the remainders of D^{L+i} over the set bits,
so one table of A remainders handles a whole batch without a loop over bits.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Exponents of every generator polynomial of Section 5.1.
CRC_EXPONENTS = {
    "24A": (24, 23, 18, 17, 14, 11, 10, 7, 6, 5, 4, 3, 1, 0),     # transport block, A > 3824
    "24B": (24, 23, 6, 5, 1, 0),                                  # code block
    "24C": (24, 23, 21, 20, 17, 15, 13, 12, 8, 4, 2, 1, 0),       # BCH, DCI (polar)
    "16": (16, 12, 5, 0),                                         # transport block, A <= 3824
    "11": (11, 10, 9, 5, 0),                                      # UCI (polar)
    "6": (6, 5, 0),                                               # UCI (polar)
}


def crc_length(name: str) -> int:
    if name not in CRC_EXPONENTS:
        raise ValueError(f"unknown CRC {name!r}; choose from {', '.join(CRC_EXPONENTS)}")
    return CRC_EXPONENTS[name][0]


@lru_cache(maxsize=64)
def _remainders(name: str, n: int, shift: int) -> np.ndarray:
    """D^{shift + n - 1 - i} mod g for i = 0 .. n-1 (bit i of an n-bit block), as integers."""
    length = crc_length(name)
    poly = sum(1 << e for e in CRC_EXPONENTS[name])
    out = np.empty(n, dtype=np.uint32)
    r = 1                                          # D^0; every generator has degree > 0
    for power in range(shift + n):
        if power >= shift:
            out[n - 1 - (power - shift)] = r
        r <<= 1
        if r >> length:
            r ^= poly
    out.flags.writeable = False
    return out


def _remainder(bits: np.ndarray, name: str, shift: int) -> np.ndarray:
    bits = np.asarray(bits)
    table = _remainders(name, bits.shape[-1], shift)
    return np.bitwise_xor.reduce(np.where(bits != 0, table, np.uint32(0)), axis=-1)


def crc_parity(bits: np.ndarray, name: str) -> np.ndarray:
    """Parity bits p_0 .. p_{L-1} of blocks along the last axis: (..., A) -> (..., L)."""
    length = crc_length(name)
    rem = np.asarray(_remainder(bits, name, length))
    return ((rem[..., None] >> np.arange(length - 1, -1, -1, dtype=np.uint32)) & 1).astype(np.uint8)


def crc_attach(bits: np.ndarray, name: str) -> np.ndarray:
    """(..., A) -> (..., A + L): the block followed by its CRC."""
    bits = np.asarray(bits, dtype=np.uint8)
    return np.concatenate([bits, crc_parity(bits, name)], axis=-1)


def crc_check(bits: np.ndarray, name: str) -> np.ndarray:
    """True where a block with its CRC attached, (..., A + L), is divisible by the generator."""
    return _remainder(bits, name, 0) == 0
