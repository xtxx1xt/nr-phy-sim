"""SS/PBCH block: PSS, SSS and their mapping, 38.211 Sections 7.4.2 and 7.4.3.

The cell identity is N_ID = 3 N1 + N2 with N1 = 0..335 (carried by the SSS) and N2 = 0..2 (by the PSS). Both signals are
BPSK sequences of length 127 on subcarriers 56..182 of a block of 240 subcarriers by 4 OFDM symbols:

    symbol 0: PSS, the rest of the block empty
    symbol 1, 3: PBCH and its DM-RS on all 240 subcarriers
    symbol 2: SSS, PBCH on subcarriers 0..47 and 192..239, a guard of 8 or 9 empty subcarriers next to the SSS

Simplifications: every signal of the block has the same energy per RE (beta = 1), and the PBCH with its DM-RS is random QPSK,
because synchronisation uses only its cyclic prefix. The block sits on whole resource blocks of the carrier (k_SSB = 0).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .numerology import SC_PER_RB, SYMBOLS_PER_SLOT, Carrier

SSB_RB = 20
SSB_SC = SSB_RB * SC_PER_RB
SSB_SYMBOLS = 4
SYNC_LENGTH = 127
SYNC_START = 56                       # first subcarrier of PSS and SSS inside the block


def _m_sequence(taps: tuple[int, ...], init: tuple[int, ...]) -> np.ndarray:
    """x(i + 7) = sum of x(i + t) over ``taps``, mod 2; ``init`` is x(0), ..., x(6)."""
    x = np.zeros(SYNC_LENGTH, dtype=np.int8)
    x[:7] = init
    for i in range(SYNC_LENGTH - 7):
        x[i + 7] = sum(x[i + t] for t in taps) % 2
    return x


@lru_cache(maxsize=None)
def pss_sequence(n2: int) -> np.ndarray:
    """d_PSS(0..126) for N2 = 0, 1, 2 (Section 7.4.2.2.1): one m-sequence, cyclically shifted by 43 N2."""
    if n2 not in (0, 1, 2):
        raise ValueError("N2 must be 0, 1 or 2")
    x = _m_sequence((4, 0), (0, 1, 1, 0, 1, 1, 1))              # the specification lists x(6) first: 1 1 1 0 1 1 0
    d = 1.0 - 2.0 * x[(np.arange(SYNC_LENGTH) + 43 * n2) % SYNC_LENGTH]
    d.setflags(write=False)
    return d


@lru_cache(maxsize=None)
def sss_sequence(n1: int, n2: int) -> np.ndarray:
    """d_SSS(0..126) (Section 7.4.2.3.1): the product of two shifted m-sequences."""
    if not 0 <= n1 <= 335 or n2 not in (0, 1, 2):
        raise ValueError("N1 must be 0..335 and N2 0..2")
    one = (1, 0, 0, 0, 0, 0, 0)
    x0, x1 = _m_sequence((4, 0), one), _m_sequence((1, 0), one)
    n = np.arange(SYNC_LENGTH)
    m0, m1 = 15 * (n1 // 112) + 5 * n2, n1 % 112
    d = (1.0 - 2.0 * x0[(n + m0) % SYNC_LENGTH]) * (1.0 - 2.0 * x1[(n + m1) % SYNC_LENGTH])
    d.setflags(write=False)
    return d


def ssb_grid(cell_id: int, rng: np.random.Generator) -> np.ndarray:
    """The block of cell ``cell_id`` (0..1007) as (240, 4) resource elements (Table 7.4.3.1-1)."""
    if not 0 <= cell_id <= 1007:
        raise ValueError("cell identity must be 0..1007")
    n1, n2 = divmod(cell_id, 3)
    qpsk = lambda *s: ((1 - 2 * rng.integers(0, 2, s)) + 1j * (1 - 2 * rng.integers(0, 2, s))) / np.sqrt(2)  # noqa: E731
    grid = np.zeros((SSB_SC, SSB_SYMBOLS), dtype=complex)
    sync = slice(SYNC_START, SYNC_START + SYNC_LENGTH)
    grid[sync, 0] = pss_sequence(n2)
    grid[:, 1] = qpsk(SSB_SC)
    grid[:, 3] = qpsk(SSB_SC)
    grid[sync, 2] = sss_sequence(n1, n2)
    grid[:48, 2] = qpsk(48)
    grid[192:, 2] = qpsk(48)
    return grid


def ssb_first_subcarrier(carrier: Carrier, rb_start: int | None = None) -> int:
    """Grid subcarrier of the block's subcarrier 0; by default the block is centred (rounded down to a whole RB)."""
    rb = (carrier.n_rb - SSB_RB) // 2 if rb_start is None else rb_start
    if carrier.n_rb < SSB_RB or not 0 <= rb <= carrier.n_rb - SSB_RB:
        raise ValueError(f"the 20 RB of the block do not fit at RB {rb} of a carrier with {carrier.n_rb} RB")
    return rb * SC_PER_RB


def map_ssb(grid: np.ndarray, block: np.ndarray, carrier: Carrier, start_symbol: int = 2,
            rb_start: int | None = None) -> np.ndarray:
    """A copy of the slot ``grid`` (n_sc, 14) with the block written over its 20 RB by 4 symbols."""
    if not 0 <= start_symbol <= SYMBOLS_PER_SLOT - SSB_SYMBOLS:
        raise ValueError("the block must lie inside the slot")
    k0 = ssb_first_subcarrier(carrier, rb_start)
    out = np.array(grid, dtype=complex)
    out[k0:k0 + SSB_SC, start_symbol:start_symbol + SSB_SYMBOLS] = block
    return out
