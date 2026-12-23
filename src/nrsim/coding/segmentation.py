"""Base graph selection, code block segmentation and concatenation, 3GPP TS 38.212.

Base graph (Section 7.2.2), from the payload A and the code rate R indicated by the MCS:
    BG2 if A <= 292, or A <= 3824 and R <= 0.67, or R <= 0.25;  else BG1.

Segmentation (Section 5.2.2) of the B = A + L_TB bits of a transport block with its CRC:
    B <= K_cb:  C = 1, no code block CRC, K' = B
    B >  K_cb:  C = ceil(B / (K_cb - 24)), each block ends in its own CRC24B, K' = (B + 24 C) / C
with K_cb = 8448 (BG1) or 3840 (BG2). K' is the same for every block. The spec has no padding step:
the transport block sizes of 38.214 Section 5.1.3.2 make B + 24 C a multiple of C, and sizes that do
not are refused here. Filler bits up to K = 22 Z_c or 10 Z_c are added by the LDPC encoder.

Rate-matched sizes (Section 5.4.2.1): the G coded bits are shared in units of N_L Q_m, so that no
modulation symbol is split between blocks; when G / (N_L Q_m) is not a multiple of C the *last*
blocks get one unit more. Concatenation (Section 5.5) appends the blocks in order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .crc import crc_attach, crc_length
from .ldpc import K_CB, LDPCCode, ldpc_code

CB_CRC = "24B"


def select_base_graph(a: int, rate: float) -> int:
    """Base graph for a payload of ``a`` bits at target code rate ``rate`` (Section 7.2.2)."""
    if a <= 292 or (a <= 3824 and rate <= 0.67) or rate <= 0.25:
        return 2
    return 1


@dataclass(frozen=True)
class Segmentation:
    b: int              # transport block bits including its CRC
    c: int              # number of code blocks
    k_prime: int        # K': bits per code block including its CRC24B, without filler
    code: LDPCCode      # the LDPC code of every block

    @property
    def cb_crc_len(self) -> int:
        return crc_length(CB_CRC) if self.c > 1 else 0

    @property
    def payload(self) -> int:           # transport block bits per code block
        return self.k_prime - self.cb_crc_len


def segmentation(b: int, bg: int) -> Segmentation:
    """Section 5.2.2 parameters for a transport block of ``b`` bits, CRC included."""
    if b < 1:
        raise ValueError("B must be positive")
    if bg not in K_CB:
        raise ValueError("bg must be 1 or 2")
    if b <= K_CB[bg]:
        c, b_prime = 1, b
    else:
        crc = crc_length(CB_CRC)
        c = -(-b // (K_CB[bg] - crc))
        b_prime = b + c * crc
    if b_prime % c:
        raise ValueError(f"B = {b} does not split into {c} equal code blocks; "
                         "use a transport block size of 38.214 Section 5.1.3.2")
    k_prime = b_prime // c
    return Segmentation(b=b, c=c, k_prime=k_prime, code=ldpc_code(k_prime, bg=bg))


def segment(seg: Segmentation, bits: np.ndarray) -> np.ndarray:
    """Transport blocks with CRC (..., B) -> code blocks (..., C, K'), CRC24B attached if C > 1."""
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.shape[-1] != seg.b:
        raise ValueError(f"expected {seg.b} bits, got {bits.shape[-1]}")
    blocks = bits.reshape(bits.shape[:-1] + (seg.c, seg.payload))
    return crc_attach(blocks, CB_CRC) if seg.c > 1 else blocks


def desegment(seg: Segmentation, blocks: np.ndarray) -> np.ndarray:
    """Inverse of ``segment``: (..., C, K') -> (..., B), dropping the code block CRCs unchecked."""
    blocks = np.asarray(blocks)
    return blocks[..., :seg.payload].reshape(blocks.shape[:-2] + (seg.b,))


def rate_matched_sizes(g: int, c: int, qm: int, n_layers: int = 1) -> np.ndarray:
    """E_r for r = 0 .. C-1 (Section 5.4.2.1, every code block scheduled)."""
    unit = n_layers * qm
    if g <= 0 or g % unit:
        raise ValueError(f"G = {g} must be a positive multiple of N_L Q_m = {unit}")
    symbols = g // unit
    if symbols < c:
        raise ValueError(f"G = {g} is too small for {c} code blocks")
    e = np.full(c, unit * (symbols // c), dtype=int)
    if symbols % c:
        e[c - symbols % c:] += unit
    return e
