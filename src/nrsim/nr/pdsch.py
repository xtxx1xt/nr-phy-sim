"""PDSCH scrambling, layer and resource mapping for one slot (38.211 Sections 7.3.1.1, 7.3.1.3, 7.3.1.5-7.3.1.6).

The coded bits of code word q are scrambled with a Gold sequence that depends on the user and the cell,
    c_init = n_RNTI 2^15 + q 2^14 + n_ID,
so interference from other cells and users looks like noise to the decoder.

Data symbols go to the allocated REs that are not reserved for DM-RS, in increasing order of
first the subcarrier index k and then the symbol index l. Symbols before ``start_symbol`` stay
empty (that is where PDCCH would be).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import dmrs as _dmrs
from .dmrs import DmrsConfig
from .numerology import SC_PER_RB, SYMBOLS_PER_SLOT, Carrier
from .sequences import gold_sequence


@dataclass(frozen=True)
class PdschConfig:
    modulation: str = "QPSK"
    start_symbol: int = 2              # S; mapping type A allows 0..3 and S <= l0
    prb_start: int = 0
    n_prb: int | None = None           # None: all RBs of the carrier
    port: int = 1000
    dmrs: DmrsConfig = field(default_factory=DmrsConfig)

    def __post_init__(self):
        if not 0 <= self.start_symbol <= 3:
            raise ValueError("start_symbol must be 0..3 for mapping type A")
        if self.start_symbol > self.dmrs.type_a_position:
            raise ValueError("the first DM-RS symbol must lie inside the PDSCH (S <= l0)")
        _dmrs.check_port(self.port, self.dmrs)

    def prbs(self, carrier: Carrier) -> tuple[int, int]:
        n = carrier.n_rb - self.prb_start if self.n_prb is None else self.n_prb
        if self.prb_start < 0 or n < 1 or self.prb_start + n > carrier.n_rb:
            raise ValueError("PRB allocation outside the carrier")
        return self.prb_start, n


def scrambling_sequence(length: int, n_rnti: int = 1, n_id: int = 0, codeword: int = 0) -> np.ndarray:
    """c(0) .. c(length-1): XOR with the coded bits; at the receiver, flip the LLRs where c = 1."""
    if not 0 <= n_rnti <= 65535 or not 0 <= n_id <= 1023 or codeword not in (0, 1):
        raise ValueError("need n_rnti in 0..65535, n_id in 0..1023 and codeword 0 or 1")
    return gold_sequence((n_rnti << 15) + (codeword << 14) + n_id, length)


def layer_map(symbols: np.ndarray, n_layers: int) -> np.ndarray:
    """One code word onto 1 to 4 layers (Table 7.3.1.3-1): x^(l)(i) = d(v i + l). Returns (n_layers, S)."""
    d = np.asarray(symbols)
    if not 1 <= n_layers <= 4:
        raise ValueError("one code word uses 1 to 4 layers")
    if d.ndim != 1 or d.size % n_layers:
        raise ValueError(f"need a 1-D array with a length divisible by {n_layers}, got shape {d.shape}")
    return d.reshape(-1, n_layers).T


def layer_demap(layers: np.ndarray) -> np.ndarray:
    """Inverse of :func:`layer_map`: (n_layers, S) back to one stream in code word order."""
    return np.asarray(layers).T.reshape(-1)


def data_mask(carrier: Carrier, cfg: PdschConfig) -> np.ndarray:
    """Bool (n_sc, 14): REs that carry PDSCH data."""
    p0, n = cfg.prbs(carrier)
    mask = np.zeros((carrier.n_sc, SYMBOLS_PER_SLOT), dtype=bool)
    mask[p0 * SC_PER_RB:(p0 + n) * SC_PER_RB, cfg.start_symbol:] = True
    return mask & ~_dmrs.reserved_mask(carrier.n_sc, cfg.dmrs, p0, n)


def n_data_re(carrier: Carrier, cfg: PdschConfig) -> int:
    return int(data_mask(carrier, cfg).sum())


def dmrs_grid(carrier: Carrier, cfg: PdschConfig, slot: int) -> np.ndarray:
    """Complex (n_sc, 14) grid holding only the DM-RS of ``cfg.port`` in ``slot``."""
    p0, n = cfg.prbs(carrier)
    grid = np.zeros((carrier.n_sc, SYMBOLS_PER_SLOT), dtype=complex)
    for l in cfg.dmrs.symbols:
        k, a = _dmrs.symbol_values(cfg.port, slot, l, cfg.dmrs, p0, n)
        grid[k, l] = a
    return grid


def map_to_grid(data: np.ndarray, carrier: Carrier, cfg: PdschConfig, slot: int) -> np.ndarray:
    """Build the slot's resource grid: DM-RS plus ``data`` on the data REs (k first, then l)."""
    mask = data_mask(carrier, cfg)
    if data.size != mask.sum():
        raise ValueError(f"expected {int(mask.sum())} data symbols, got {data.size}")
    grid = dmrs_grid(carrier, cfg, slot)
    grid.T[mask.T] = data            # transposed views give k-first-then-l order
    return grid


def extract_data(grid: np.ndarray, carrier: Carrier, cfg: PdschConfig) -> np.ndarray:
    """Inverse of :func:`map_to_grid` for the data REs. Works on (..., n_sc, 14) arrays."""
    mask = data_mask(carrier, cfg)
    return np.swapaxes(grid, -1, -2)[..., mask.T]
