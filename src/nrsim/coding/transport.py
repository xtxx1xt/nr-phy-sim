"""Downlink shared channel (DL-SCH) coding chain of one transport block, 3GPP TS 38.212 Section 7.2.

    TX:  A bits -> transport block CRC (7.2.1) -> base graph (7.2.2) -> segmentation + CRC24B (7.2.3)
                -> LDPC (7.2.4) -> rate matching per block (7.2.5) -> concatenation (7.2.6) -> G bits
    RX:  G LLRs -> split -> rate recovery -> layered decoding -> CRC24B per block
                -> desegmentation -> transport block CRC -> A bits

Transport block CRC: CRC24A for A > 3824, CRC16 otherwise.

The receiver learns the outcome from the CRCs alone. ``DecodedTransportBlock.ok`` (the ACK) needs the
transport block CRC and every code block CRC to pass. The code block CRCs tell which block failed, so
a receiver can stop early or ask for that block only; the transport block CRC covers the whole.

Every method works on a batch of transport blocks of the same size (leading axis).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .crc import crc_attach, crc_check, crc_length
from .ldpc import decode, encode
from .rate_matching import limited_buffer_size, rate_match, rate_recover
from .segmentation import CB_CRC, Segmentation, desegment, rate_matched_sizes, segment, segmentation, select_base_graph


def transport_block_crc(a: int) -> str:
    """CRC of a transport block with ``a`` payload bits (Section 7.2.1)."""
    return "24A" if a > 3824 else "16"


@dataclass(frozen=True)
class TransportBlockCoding:
    a: int                      # payload bits (the transport block size)
    crc: str                    # transport block CRC, "24A" or "16"
    seg: Segmentation
    n_cb: int                   # circular buffer size per code block

    @property
    def bg(self) -> int:
        return self.seg.code.bg


@dataclass
class DecodedTransportBlock:
    bits: np.ndarray            # (T, A) decoded payload
    ok: np.ndarray              # (T,) every CRC passed: the ACK
    cb_ok: np.ndarray           # (T, C) CRC24B per block; for C = 1 the transport block CRC
    cb_valid: np.ndarray        # (T, C) LDPC parity checks satisfied
    cb_bits: np.ndarray         # (T, C, K') decoded code blocks with their CRC
    iterations: np.ndarray      # (T, C) decoder iterations


def dlsch_coding(a: int, rate: float, bg: int | None = None, tbs_lbrm: int | None = None) -> TransportBlockCoding:
    """Coding parameters for ``a`` payload bits at target code rate ``rate`` (from the MCS).

    ``bg`` overrides the base graph rule (studies only). ``tbs_lbrm`` turns on limited-buffer rate
    matching; without it the buffer holds the whole code word.
    """
    if a < 1:
        raise ValueError("the payload needs at least one bit")
    crc = transport_block_crc(a)
    seg = segmentation(a + crc_length(crc), select_base_graph(a, rate) if bg is None else bg)
    n_cb = seg.code.n if tbs_lbrm is None else limited_buffer_size(seg.code, tbs_lbrm, seg.c)
    return TransportBlockCoding(a=a, crc=crc, seg=seg, n_cb=n_cb)


def _split(tb: TransportBlockCoding, g: int, qm: int, n_layers: int):
    """(E, block indices, columns of the G bits) for each distinct E_r, so equal blocks batch."""
    sizes = rate_matched_sizes(g, tb.seg.c, qm, n_layers)
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    for e in np.unique(sizes):
        r = np.flatnonzero(sizes == e)
        yield int(e), r, start[r][:, None] + np.arange(e)


def dlsch_encode(tb: TransportBlockCoding, bits: np.ndarray, g: int, qm: int, n_layers: int = 1,
                 rv: int = 0) -> np.ndarray:
    """Payload (T, A) -> coded bits (T, G), ready for scrambling and modulation."""
    bits = np.atleast_2d(np.asarray(bits, dtype=np.uint8))
    if bits.shape[1] != tb.a:
        raise ValueError(f"expected {tb.a} payload bits, got {bits.shape[1]}")
    words = encode(tb.seg.code, segment(tb.seg, crc_attach(bits, tb.crc)))       # (T, C, N + 2 Z_c)
    out = np.empty((bits.shape[0], g), dtype=np.uint8)
    for e, r, cols in _split(tb, g, qm, n_layers):
        out[:, cols] = rate_match(tb.seg.code, words[:, r], e, rv, qm, tb.n_cb)
    return out


def dlsch_decode(tb: TransportBlockCoding, llr: np.ndarray, qm: int, n_layers: int = 1, rv: int = 0,
                 **decoder) -> DecodedTransportBlock:
    """Channel LLRs (T, G) -> payload and CRC results. ``decoder`` goes to ``ldpc.decode``."""
    llr = np.atleast_2d(np.asarray(llr, dtype=float))
    t, c, code = llr.shape[0], tb.seg.c, tb.seg.code
    dec_in = np.empty((t, c, code.n_full))
    for e, r, cols in _split(tb, llr.shape[1], qm, n_layers):
        dec_in[:, r] = rate_recover(code, llr[:, cols].reshape(-1, e), rv, qm,
                                    n_cb=tb.n_cb).reshape(t, r.size, code.n_full)
    res = decode(code, dec_in.reshape(t * c, code.n_full), **decoder)
    blocks = res.info_bits.reshape(t, c, code.k_info)
    with_crc = desegment(tb.seg, blocks)
    tb_ok = crc_check(with_crc, tb.crc)
    cb_ok = crc_check(blocks, CB_CRC) if c > 1 else tb_ok[:, None]
    return DecodedTransportBlock(bits=with_crc[:, :tb.a], ok=tb_ok & cb_ok.all(axis=1), cb_ok=cb_ok,
                                 cb_valid=res.valid.reshape(t, c), cb_bits=blocks,
                                 iterations=res.iterations.reshape(t, c))
