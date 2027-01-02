"""MCS tables and transport block size of the PDSCH, 3GPP TS 38.214 Section 5.1.3.

The scheduler signals an MCS index I_MCS. It selects a modulation order Q_m and a target code rate R
(Section 5.1.3.1, Tables 5.1.3.1-1 to -3). With the allocation they give the transport block size
(Section 5.1.3.2):

    1.  N'_RE = 12 N_symb - N_DMRS - N_oh  per PRB,   N_RE = min(156, N'_RE) n_PRB
    2.  N_info = N_RE R Q_m v                          (v layers)
    3.  N_info <= 3824:  N'_info = max(24, 2^n floor(N_info / 2^n)),  n = max(3, floor(log2 N_info) - 6)
                         TBS = the smallest entry of Table 5.1.3.2-1 that is >= N'_info
    4.  N_info >  3824:  N'_info = max(3840, 2^n round((N_info - 24) / 2^n)),
                         n = floor(log2(N_info - 24)) - 5, ties rounded up
                         C = ceil((N'_info + 24) / 3816) if R <= 1/4;  ceil((N'_info + 24) / 8424) if
                         N'_info > 8424;  1 otherwise
                         TBS = 8 C ceil((N'_info + 24) / (8 C)) - 24

Step 4 makes TBS + 24 a multiple of 8 C, which is why segmentation (38.212 Section 5.2.2) needs no
padding. N_DMRS counts every RE of the DM-RS CDM groups without data, whether or not a port uses them.

TBS_LBRM (38.212 Section 5.4.2.1) is the largest transport block of the carrier: the same
calculation at R = 948/1024, 156 REs per PRB, the highest modulation order and number of layers
configured, and n_PRB rounded up to one of seven values. It sizes the receiver's soft buffer.

All arithmetic is exact (integers and fractions), so no size depends on floating-point rounding.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction

from .numerology import SC_PER_RB, SYMBOLS_PER_SLOT, Carrier
from .pdsch import PdschConfig

_MODULATION = {2: "QPSK", 4: "16QAM", 6: "64QAM", 8: "256QAM"}

# (Q_m, R x 1024) for I_MCS = 0, 1, ...; the reserved entries at the end are left out.
MCS_TABLES: dict[int, tuple[tuple[int, float], ...]] = {
    1: tuple((2, r) for r in (120, 157, 193, 251, 308, 379, 449, 526, 602, 679))         # up to 64QAM
    + tuple((4, r) for r in (340, 378, 434, 490, 553, 616, 658))
    + tuple((6, r) for r in (438, 466, 517, 567, 616, 666, 719, 772, 822, 873, 910, 948)),
    2: tuple((2, r) for r in (120, 193, 308, 449, 602))                                  # up to 256QAM
    + tuple((4, r) for r in (378, 434, 490, 553, 616, 658))
    + tuple((6, r) for r in (466, 517, 567, 616, 666, 719, 772, 822, 873))
    + tuple((8, r) for r in (682.5, 711, 754, 797, 841, 885, 916.5, 948)),
    3: tuple((2, r) for r in (30, 40, 50, 64, 78, 99, 120, 157, 193, 251, 308, 379, 449, 526, 602))
    + tuple((4, r) for r in (340, 378, 434, 490, 553, 616))                              # low spectral efficiency
    + tuple((6, r) for r in (438, 466, 517, 567, 616, 666, 719, 772)),
}

# Table 5.1.3.2-1: transport block sizes for N_info <= 3824
SMALL_TBS = (
    24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 208, 224,
    240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 408, 432, 456, 480, 504, 528, 552, 576, 608, 640, 672, 704,
    736, 768, 808, 848, 888, 928, 984, 1032, 1064, 1128, 1160, 1192, 1224, 1256, 1288, 1320, 1352, 1416, 1480,
    1544, 1608, 1672, 1736, 1800, 1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408, 2472, 2536, 2600, 2664, 2728,
    2792, 2856, 2976, 3104, 3240, 3368, 3496, 3624, 3752, 3824,
)

MAX_RE_PER_PRB = 156
LBRM_PRBS = (32, 66, 107, 135, 162, 217, 273)          # 38.212 Table 5.4.2.1-1


@dataclass(frozen=True)
class Mcs:
    index: int
    table: int
    qm: int
    rate_x1024: float

    @property
    def rate(self) -> float:
        return self.rate_x1024 / 1024

    @property
    def modulation(self) -> str:
        return _MODULATION[self.qm]


def mcs(index: int, table: int = 1) -> Mcs:
    """Modulation and target code rate of I_MCS (tables 1: 64QAM, 2: 256QAM, 3: low spectral efficiency)."""
    if table not in MCS_TABLES:
        raise ValueError("MCS table must be 1, 2 or 3")
    if not 0 <= index < len(MCS_TABLES[table]):
        raise ValueError(f"I_MCS must be 0..{len(MCS_TABLES[table]) - 1} in table {table}")
    qm, r = MCS_TABLES[table][index]
    return Mcs(index=int(index), table=int(table), qm=qm, rate_x1024=r)


def transport_block_size(n_re: int, qm: int, rate_x1024: float, n_layers: int = 1) -> int:
    """TBS in bits for N_RE resource elements (steps 2 to 4)."""
    rate = Fraction(rate_x1024) / 1024                          # exact: rates are multiples of 0.5 / 1024
    n_info = n_re * rate * qm * n_layers
    if n_info <= 0:
        raise ValueError("the allocation carries no bits")
    if n_info <= 3824:
        step = 1 << max(3, int(n_info).bit_length() - 1 - 6)    # bit_length - 1 = floor(log2)
        return SMALL_TBS[bisect_left(SMALL_TBS, max(24, step * (n_info // step)))]
    step = 1 << (int(n_info - 24).bit_length() - 1 - 5)
    n_info_q = max(3840, step * int((n_info - 24) / step + Fraction(1, 2)))
    if rate <= Fraction(1, 4):
        c = -(-(n_info_q + 24) // 3816)
    elif n_info_q > 8424:
        c = -(-(n_info_q + 24) // 8424)
    else:
        c = 1
    return 8 * c * -(-(n_info_q + 24) // (8 * c)) - 24


def tbs_re_per_prb(pdsch: PdschConfig, n_oh: int = 0) -> int:
    """min(156, N'_RE): the REs per PRB that count towards the TBS (step 1). ``n_oh``: xOverhead."""
    dm = pdsch.dmrs
    n_dmrs = 6 * dm.cdm_groups_without_data * len(dm.symbols)   # type 1: 6 REs per PRB, symbol and group
    return min(MAX_RE_PER_PRB, SC_PER_RB * (SYMBOLS_PER_SLOT - pdsch.start_symbol) - n_dmrs - n_oh)


def pdsch_tbs(carrier: Carrier, pdsch: PdschConfig, entry: Mcs, n_layers: int = 1, n_oh: int = 0) -> int:
    """Transport block size of a PDSCH allocation at the given MCS."""
    if entry.modulation != pdsch.modulation.upper():
        raise ValueError(f"MCS {entry.index} uses {entry.modulation}, the PDSCH {pdsch.modulation}")
    return transport_block_size(tbs_re_per_prb(pdsch, n_oh) * pdsch.prbs(carrier)[1], entry.qm,
                                entry.rate_x1024, n_layers)


def tbs_lbrm(n_prb: int, max_qm: int = 6, max_layers: int = 1) -> int:
    """TBS_LBRM for a bandwidth part of ``n_prb`` PRBs (38.212 Section 5.4.2.1).

    ``max_qm`` is 8 if the 256QAM MCS table is configured, otherwise 6; ``max_layers`` is at most 4.
    """
    if not 1 <= n_prb <= LBRM_PRBS[-1]:
        raise ValueError(f"n_prb must be 1..{LBRM_PRBS[-1]}")
    if max_qm not in (6, 8) or not 1 <= max_layers <= 4:
        raise ValueError("max_qm must be 6 or 8 and max_layers 1..4")
    prb = LBRM_PRBS[bisect_left(LBRM_PRBS, n_prb)]
    return transport_block_size(MAX_RE_PER_PRB * prb, max_qm, 948, max_layers)
