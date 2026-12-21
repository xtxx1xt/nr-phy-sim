"""5G NR LDPC base graph 2: lifting, encoding and layered decoding (3GPP TS 38.212 Section 5.3.2).

Code construction
-----------------
Base graph 2 is a 42 x 52 matrix. For a lifting size Z_c from set i_LS (Table 5.3.2-1) every
non-zero entry becomes the Z_c x Z_c identity cyclically shifted to the right by
P_ij = V_ij mod Z_c, every zero entry a Z_c x Z_c zero block, giving H of size 42 Z_c x 52 Z_c.
Row k of a block shifted by P has its 1 in column (k + P) mod Z_c, so check (i, k) involves
variable (j, (k + P_ij) mod Z_c).

Columns 0-9 carry the K = 10 Z_c systematic bits c (for BG2, K = 10 Z_c whatever K_b is), the
K' information bits first and K - K' filler bits (zeros, known to the receiver) after them.
Columns 10-13 are the dual-diagonal core parity, columns 14-51 the extension parity (one identity
per row 4..41). The encoder (Section 5.3.2) finds the parity w such that H [c; w] = 0:

    rows 0..3 summed:  the core columns 11-13 cancel, column 10 leaves one shift  ->  p_10
    row 0, 1, 2:       each then has exactly one unknown core column              ->  p_11, p_12, p_13
    rows 4..41:        each defines one extension column                          ->  p_14 .. p_51

The first 2 Z_c systematic bits are never transmitted (d_k = c_{k + 2 Z_c}): N = 50 Z_c coded bits
enter rate matching. ``encode`` returns the full 52 Z_c word; ``rate_matching`` does the rest.

Parameter selection (Section 5.2.2, one code block)
---------------------------------------------------
    K_b = 10 if K' > 640,  9 if K' > 560,  8 if K' > 192,  else 6
    Z_c = the smallest lifting size (any set) with K_b Z_c >= K'
Code block segmentation (K' > K_cb = 3840) and the code-block CRC are not implemented yet.

Decoding: layered belief propagation
------------------------------------
Each base-graph row is a layer of Z_c parity checks with no variable in common, so a layer is
processed in parallel. Per layer, with posterior L_v and the layer's old check messages R_cv:

    Q_cv = L_v - R_cv                    (extrinsic input to the check)
    R_cv = CN(Q_c\\v)                     (new check-to-variable message)
    L_v  = Q_cv + R_cv

with CN one of
    "bp":  2 atanh( prod_{v' != v} tanh(Q_v' / 2) )                 (sum-product, exact)
    "nms": alpha * prod_{v' != v} sign(Q_v') * min_{v' != v} |Q_v'|    (normalised min-sum)
    "oms": prod sign * max(min |Q| - beta, 0)                         (offset min-sum)
    "ms":  plain min-sum (alpha = 1)
Layered scheduling uses each update within the same iteration and converges in about half the
iterations of flooding. Decoding stops per code word as soon as the hard decision satisfies all
42 Z_c checks (early termination), or after ``max_iter`` iterations.

LLR convention as everywhere in nrsim: L = ln P(b=0)/P(b=1), hard decision ``L < 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .ldpc_tables import BG2, BG2_COLS, BG2_ROWS, LIFTING_SETS

K_CB_BG2 = 3840            # maximum code block size of BG2 (38.212 Section 5.2.2)
N_SYS_COLS = 10            # systematic columns of BG2
N_PUNCTURED_COLS = 2       # the first 2 Z_c systematic bits are not transmitted
KNOWN_LLR = 1e3            # LLR given to filler bits, known zeros (finite, so BP's tanh stays exact)
_LLR_CLIP = 1e4            # posterior clip, far beyond any channel LLR
_TANH_EPS = 1e-15          # keeps atanh finite in the BP check node (|R| <= ~35)


def lifting_sizes() -> np.ndarray:
    return np.array(sorted(z for s in LIFTING_SETS for z in s))


def set_index(zc: int) -> int:
    for i, s in enumerate(LIFTING_SETS):
        if zc in s:
            return i
    raise ValueError(f"{zc} is not a lifting size of 38.212 Table 5.3.2-1")


def select_kb(k_info: int) -> int:
    """K_b for base graph 2 (38.212 Section 5.2.2)."""
    if k_info > 640:
        return 10
    if k_info > 560:
        return 9
    if k_info > 192:
        return 8
    return 6


@dataclass(frozen=True, eq=False)   # identity hash: ldpc_code() caches one object per code
class LDPCCode:
    """One lifted BG2 code: everything the encoder, rate matching and decoder need."""

    k_info: int                         # K': information bits (code block incl. its CRC)
    zc: int                             # lifting size Z_c
    i_ls: int                           # set index of Z_c
    kb: int                             # K_b used to select Z_c
    layers: tuple                       # per base row: (columns (d,), shifts (d,)) with P = V mod Z_c

    @property
    def k(self) -> int:                 # K = 10 Z_c systematic bits incl. filler
        return N_SYS_COLS * self.zc

    @property
    def n_filler(self) -> int:
        return self.k - self.k_info

    @property
    def n_full(self) -> int:            # 52 Z_c: every column of H
        return BG2_COLS * self.zc

    @property
    def n(self) -> int:                 # N = 50 Z_c bits after removing the punctured 2 Z_c
        return (BG2_COLS - N_PUNCTURED_COLS) * self.zc

    @property
    def n_checks(self) -> int:
        return BG2_ROWS * self.zc

    @property
    def filler_slice(self) -> slice:    # filler positions in the full 52 Z_c word
        return slice(self.k_info, self.k)

    def base_matrix(self) -> np.ndarray:
        """42 x 52 shift matrix P_ij (-1 for a zero block)."""
        b = -np.ones((BG2_ROWS, BG2_COLS), dtype=int)
        for i, (cols, shifts) in enumerate(self.layers):
            b[i, cols] = shifts
        return b


@lru_cache(maxsize=None)
def ldpc_code(k_info: int, zc: int | None = None) -> LDPCCode:
    """The BG2 code for K' information bits; ``zc`` forces a lifting size (tests use small ones)."""
    if not 1 <= k_info <= K_CB_BG2:
        raise ValueError(f"K' = {k_info}: one BG2 code block holds 1..{K_CB_BG2} bits "
                         "(code block segmentation is not implemented)")
    kb = select_kb(k_info)
    if zc is None:
        zs = lifting_sizes()
        zc = int(zs[np.searchsorted(zs, -(-k_info // kb))])   # smallest Z with K_b Z >= K'
    if N_SYS_COLS * zc < k_info:
        raise ValueError(f"Z_c = {zc} is too small for K' = {k_info}")
    i_ls = set_index(zc)
    rows: list[list[tuple[int, int]]] = [[] for _ in range(BG2_ROWS)]
    for i, j, v in BG2:
        rows[i].append((j, v[i_ls] % zc))
    layers = tuple((np.array([j for j, _ in r]), np.array([p for _, p in r])) for r in rows)
    return LDPCCode(k_info=k_info, zc=zc, i_ls=i_ls, kb=kb, layers=layers)


def parity_check_matrix(code: LDPCCode):
    """H (42 Z_c x 52 Z_c) as a scipy CSR matrix of 0/1, built literally from the spec definition."""
    from scipy.sparse import csr_matrix

    z = code.zc
    r, c = [], []
    k = np.arange(z)
    for i, (cols, shifts) in enumerate(code.layers):
        for j, p in zip(cols, shifts):
            r.append(i * z + k)
            c.append(j * z + (k + p) % z)
    r, c = np.concatenate(r), np.concatenate(c)
    return csr_matrix((np.ones(r.size, dtype=np.int8), (r, c)), shape=(code.n_checks, code.n_full))


def _shift(x: np.ndarray, p: int) -> np.ndarray:
    """(I_P x)[k] = x[(k + P) mod Z] along the last axis: the lifted block times a vector."""
    return np.roll(x, -int(p), axis=-1)


def encode(code: LDPCCode, info_bits: np.ndarray) -> np.ndarray:
    """Systematic BG2 encoding. ``info_bits`` (..., K') -> full code word (..., 52 Z_c) of 0/1.

    The word holds [information, filler zeros, core parity, extension parity]; it satisfies
    H c = 0 including the 2 Z_c bits that rate matching later punctures.
    """
    info_bits = np.asarray(info_bits)
    lead = info_bits.shape[:-1]
    if info_bits.shape[-1] != code.k_info:
        raise ValueError(f"expected {code.k_info} information bits, got {info_bits.shape[-1]}")
    z = code.zc
    cw = np.zeros(lead + (BG2_COLS, z), dtype=np.uint8)
    sys = np.zeros(lead + (code.k,), dtype=np.uint8)
    sys[..., :code.k_info] = info_bits
    cw[..., :N_SYS_COLS, :] = sys.reshape(lead + (N_SYS_COLS, z))

    def row_sum(i: int, skip: int | None = None) -> np.ndarray:
        cols, shifts = code.layers[i]
        acc = np.zeros(lead + (z,), dtype=np.uint8)
        for j, p in zip(cols, shifts):
            if j != skip:
                acc ^= _shift(cw[..., j, :], p)
        return acc

    # Core: summing rows 0..3 cancels columns 11-13; column 10's shifts leave one block I_b.
    lam = [row_sum(i, skip=None) for i in range(4)]       # parity columns still zero here
    s = lam[0] ^ lam[1] ^ lam[2] ^ lam[3]
    p10 = [p for i in range(4) for j, p in zip(*code.layers[i]) if j == 10]
    counts = {p: p10.count(p) for p in p10}
    odd = [p for p, n in counts.items() if n % 2]
    if len(odd) != 1:
        raise AssertionError("base graph core is not of the 38.212 dual-diagonal form")
    cw[..., 10, :] = np.roll(s, int(odd[0]), axis=-1)     # solve I_b p = s  ->  p = roll(s, +b)
    for i, col in ((0, 11), (1, 12), (2, 13)):            # one new core column per row, shift 0
        cw[..., col, :] = row_sum(i, skip=col)
    for i in range(4, BG2_ROWS):                          # extension: column 10 + i, shift 0
        cw[..., 10 + i, :] = row_sum(i, skip=10 + i)
    return cw.reshape(lead + (code.n_full,))


# ----------------------------------------------------------------------------------- decoding


@lru_cache(maxsize=None)
def _decoder_tables(code: LDPCCode):
    """Flat variable index of every edge, per layer (d, Z), and the edge order for syndromes."""
    z = code.zc
    k = np.arange(z)
    layer_idx = tuple((cols[:, None] * z + (k[None, :] + shifts[:, None]) % z) for cols, shifts in code.layers)
    # Syndrome: edges grouped by check (layer, k), contiguous, for np.add.reduceat.
    edge_var, starts, pos = [], [], 0
    for idx in layer_idx:
        d = idx.shape[0]
        edge_var.append(idx.T.reshape(-1))                # check k of this layer: idx[:, k]
        starts.append(pos + d * k)
        pos += d * z
    return layer_idx, np.concatenate(edge_var), np.concatenate(starts)


def syndrome(code: LDPCCode, hard: np.ndarray) -> np.ndarray:
    """H c mod 2 for hard bits (B, 52 Z_c) -> (B, 42 Z_c)."""
    return _syndrome_t(code, np.ascontiguousarray(np.asarray(hard, dtype=np.uint8).T)).T


def _syndrome_t(code: LDPCCode, hard_t: np.ndarray) -> np.ndarray:
    """Same, with code words along the last axis: (52 Z_c, B) uint8 -> (42 Z_c, B)."""
    _, edge_var, starts = _decoder_tables(code)
    return np.bitwise_xor.reduceat(hard_t[edge_var], starts, axis=0)


def check_node(q: np.ndarray, algorithm: str = "nms", alpha: float = 0.75, beta: float = 0.5) -> np.ndarray:
    """Check-to-variable messages for checks along axis 0: q (d, ...) -> r (d, ...).

    Entry v of the result uses every input except q[v] (extrinsic), as in the module docstring.
    """
    if algorithm == "bp":
        t = np.tanh(np.clip(q, -60.0, 60.0) / 2.0)
        ones = np.ones_like(t[:1])
        pre = np.cumprod(np.concatenate([ones, t[:-1]]), axis=0)               # prod over v' < v
        suf = np.cumprod(np.concatenate([ones, t[:0:-1]]), axis=0)[::-1]       # prod over v' > v
        return 2.0 * np.arctanh(np.clip(pre * suf, -1.0 + _TANH_EPS, 1.0 - _TANH_EPS))
    if algorithm not in ("nms", "oms", "ms"):
        raise ValueError(f"unknown decoder {algorithm!r}; choose bp, nms, oms or ms")
    mag = np.abs(q)
    m1 = np.full(q.shape[1:], np.inf)
    m2 = np.full(q.shape[1:], np.inf)
    for x in mag:                                   # running smallest and second smallest
        np.minimum(m2, np.maximum(m1, x), out=m2)
        np.minimum(m1, x, out=m1)
    m = np.where(mag == m1, m2, m1)
    if algorithm == "nms":
        m *= alpha
    elif algorithm == "oms":
        m = np.maximum(m - beta, 0.0)
    neg = q < 0
    parity = np.logical_xor.reduce(neg, axis=0)                                  # sign of the product
    return np.where(neg ^ parity, -m, m)


@dataclass
class DecodeResult:
    info_bits: np.ndarray     # (B, K') hard decisions
    llr: np.ndarray           # (B, 52 Z_c) a-posteriori LLRs
    valid: np.ndarray         # (B,) bool: all parity checks satisfied
    iterations: np.ndarray    # (B,) iterations used


def decode(code: LDPCCode, llr: np.ndarray, max_iter: int = 20, algorithm: str = "nms",
           alpha: float = 0.75, beta: float = 0.5, early_stop: bool = True) -> DecodeResult:
    """Layered decoding of channel LLRs (B, 52 Z_c): 0 for punctured bits, +large for filler.

    ``rate_matching.rate_recover`` produces exactly this input. Internally the code words are the
    last (contiguous) axis, so gathering a layer's variables copies whole rows.
    """
    llr = np.atleast_2d(np.asarray(llr, dtype=float))
    if llr.shape[1] != code.n_full:
        raise ValueError(f"expected {code.n_full} LLRs per code word, got {llr.shape[1]}")
    layer_idx, _, _ = _decoder_tables(code)
    b_total = llr.shape[0]
    post_out = llr.copy()
    iters_out = np.full(b_total, max_iter, dtype=int)
    valid_out = np.zeros(b_total, dtype=bool)

    active = np.arange(b_total)
    post = np.ascontiguousarray(llr.T)                                  # (52 Z_c, B)
    msgs = [np.zeros(idx.shape + (b_total,)) for idx in layer_idx]      # (d, Z_c, B) per layer
    for it in range(1, max_iter + 1):
        for idx, r in zip(layer_idx, msgs):
            q = post[idx] - r
            r_new = check_node(q, algorithm, alpha, beta)
            post[idx] = np.clip(q + r_new, -_LLR_CLIP, _LLR_CLIP)
            r[...] = r_new
        if early_stop or it == max_iter:
            hard = post < 0
            ok = np.ones(post.shape[1], dtype=bool)
            for idx in layer_idx:
                ok &= ~np.logical_xor.reduce(hard[idx], axis=0).any(axis=0)
            done = ok if it < max_iter else np.ones_like(ok)
            if done.any():
                sel = active[done]
                post_out[sel] = post[:, done].T
                iters_out[sel] = it
                valid_out[sel] = ok[done]
                keep = ~done
                active, post = active[keep], np.ascontiguousarray(post[:, keep])
                msgs = [np.ascontiguousarray(r[..., keep]) for r in msgs]
            if active.size == 0:
                break
    info = (post_out[:, :code.k_info] < 0).astype(np.uint8)
    return DecodeResult(info_bits=info, llr=post_out, valid=valid_out, iterations=iters_out)
