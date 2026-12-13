"""PDSCH DM-RS, configuration type 1, single symbol: 3GPP TS 38.211 Section 7.4.1.1.

Sequence (7.4.1.1.1)
    r(n) = [(1 - 2 c(2n)) + j (1 - 2 c(2n+1))] / sqrt(2)
    c_init = (2^17 (14 n_s + l + 1)(2 N_ID + 1) + 2^17 floor(lambda/2) + 2 N_ID + n_SCID) mod 2^31
For configuration type 1, lambda is 0 or 1, so the floor term is always 0 (Rel-15 and Rel-16
formulas coincide).

Mapping (7.4.1.1.2)
    a_{k,l} = beta * w_f(k') * w_t(l') * r(2n + k'),   k = 4n + 2k' + Delta,  k' in {0, 1},  l = l_bar + l'
Port table (Table 7.4.1.1.2-1, single-symbol ports 1000-1003):
    port  CDM group lambda  Delta  w_f(0), w_f(1)
    1000        0            0       +1, +1
    1001        0            0       +1, -1
    1002        1            1       +1, +1
    1003        1            1       +1, -1
Ports in the same CDM group share REs and are separated by the length-2 frequency OCC w_f.

Time positions l_bar (Table 7.4.1.1.2-3, PDSCH mapping type A, l_d = 14, single symbol), relative
to the start of the slot, with l0 = dmrs-TypeA-Position:
    pos0: l0     pos1: l0, 11     pos2: l0, 7, 11     pos3: l0, 5, 8, 11   (pos3 only with l0 = 2)

Simplifications, stated so they are not mistaken for the full spec:
  * the bandwidth part starts at common resource block 0, so k and n count from grid subcarrier 0;
  * PDSCH mapping type A occupying the slot to its last symbol (l_d = 14);
  * single-symbol DM-RS (maxLength = 1), configuration type 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .numerology import SC_PER_RB, SYMBOLS_PER_SLOT
from .sequences import gold_sequence

PORT_TABLE = {
    #       lambda, Delta, w_f
    1000: (0, 0, (1, 1)),
    1001: (0, 0, (1, -1)),
    1002: (1, 1, (1, 1)),
    1003: (1, 1, (1, -1)),
}

_TYPE_A_ADDITIONAL = {0: (), 1: (11,), 2: (7, 11), 3: (5, 8, 11)}


@dataclass(frozen=True)
class DmrsConfig:
    type_a_position: int = 2          # l0: dmrs-TypeA-Position, 2 or 3
    additional_position: int = 1      # dmrs-AdditionalPosition, 0..3
    n_id: int = 0                     # N_ID^{n_SCID} (defaults to the cell ID in practice), 0..65535
    n_scid: int = 0                   # 0 or 1
    cdm_groups_without_data: int = 2  # 1: odd subcarriers of DM-RS symbols carry data; 2: none do

    def __post_init__(self):
        if self.type_a_position not in (2, 3):
            raise ValueError("type_a_position must be 2 or 3")
        if self.additional_position not in _TYPE_A_ADDITIONAL:
            raise ValueError("additional_position must be 0..3")
        if self.additional_position == 3 and self.type_a_position != 2:
            raise ValueError("pos3 is only allowed with dmrs-TypeA-Position = 2 (38.211 7.4.1.1.2)")
        if not 0 <= self.n_id <= 65535 or self.n_scid not in (0, 1):
            raise ValueError("n_id must be 0..65535 and n_scid 0 or 1")
        if self.cdm_groups_without_data not in (1, 2):
            raise ValueError("cdm_groups_without_data must be 1 or 2 for configuration type 1")

    @property
    def symbols(self) -> tuple[int, ...]:
        """l_bar: DM-RS symbol indices in the slot."""
        return (self.type_a_position, *_TYPE_A_ADDITIONAL[self.additional_position])

    @property
    def amplitude(self) -> float:
        """beta: DM-RS EPRE relative to PDSCH EPRE, 38.214 Table 4.1-1.

        With 2 CDM groups without data, the empty group's power moves onto the DM-RS: +3 dB.
        """
        return float(np.sqrt(2.0)) if self.cdm_groups_without_data == 2 else 1.0


def check_port(port: int, cfg: DmrsConfig) -> None:
    if port not in PORT_TABLE:
        raise ValueError(f"port must be one of {sorted(PORT_TABLE)} for single-symbol type 1")
    lam = PORT_TABLE[port][0]
    if lam + 1 > cfg.cdm_groups_without_data:
        raise ValueError(f"port {port} is in CDM group {lam}; it needs cdm_groups_without_data = 2")


def c_init(slot: int, symbol: int, n_id: int, n_scid: int, lam: int = 0) -> int:
    val = (2**17 * (SYMBOLS_PER_SLOT * slot + symbol + 1) * (2 * n_id + 1)
           + 2**17 * (lam // 2) + 2 * n_id + n_scid)
    return val % 2**31


@lru_cache(maxsize=4096)
def _sequence(slot: int, symbol: int, n_id: int, n_scid: int, length: int) -> np.ndarray:
    c = gold_sequence(c_init(slot, symbol, n_id, n_scid), 2 * length).astype(np.int8)
    r = ((1 - 2 * c[0::2]) + 1j * (1 - 2 * c[1::2])) / np.sqrt(2.0)
    r.setflags(write=False)
    return r


def sequence(slot: int, symbol: int, cfg: DmrsConfig, length: int) -> np.ndarray:
    """r(0), ..., r(length-1) for one DM-RS symbol (cached: identical every frame)."""
    return _sequence(slot, symbol, cfg.n_id, cfg.n_scid, length)


def subcarriers(port: int, prb_start: int, n_prb: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid subcarriers k of a port's DM-RS in the allocated PRBs, and the sequence index 2n + k'."""
    lam, delta, _ = PORT_TABLE[port]
    n = np.arange(3 * prb_start, 3 * (prb_start + n_prb))       # 3 values of n per RB
    kp = np.array([0, 1])
    k = (4 * n[:, None] + 2 * kp[None, :] + delta).reshape(-1)
    idx = (2 * n[:, None] + kp[None, :]).reshape(-1)
    return k, idx


def symbol_values(port: int, slot: int, symbol: int, cfg: DmrsConfig,
                  prb_start: int, n_prb: int) -> tuple[np.ndarray, np.ndarray]:
    """(k, a_k): subcarriers and complex values of a port's DM-RS in one DM-RS symbol."""
    check_port(port, cfg)
    _, _, wf = PORT_TABLE[port]
    k, idx = subcarriers(port, prb_start, n_prb)
    r = sequence(slot, symbol, cfg, int(idx.max()) + 1)
    w = np.tile(np.asarray(wf, dtype=float), k.size // 2)   # w_f(k') alternates with k'
    return k, cfg.amplitude * w * r[idx]


def reserved_mask(n_sc: int, cfg: DmrsConfig, prb_start: int, n_prb: int) -> np.ndarray:
    """Bool (n_sc, 14): REs of DM-RS symbols that PDSCH data may not use.

    CDM group 0 occupies even subcarriers, group 1 odd ones; the first
    ``cdm_groups_without_data`` groups are kept free of data.
    """
    mask = np.zeros((n_sc, SYMBOLS_PER_SLOT), dtype=bool)
    rows = np.arange(prb_start * SC_PER_RB, (prb_start + n_prb) * SC_PER_RB)
    if cfg.cdm_groups_without_data == 1:
        rows = rows[rows % 2 == 0]
    for l in cfg.symbols:
        mask[rows, l] = True
    return mask
