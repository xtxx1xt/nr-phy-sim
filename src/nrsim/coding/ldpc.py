"""5G NR LDPC codes: lifting, encoding and layered decoding (3GPP TS 38.212 Section 5.3.2).

Code construction
-----------------
A base graph is a small matrix; for a lifting size Z_c from set i_LS (Table 5.3.2-1) every non-zero
entry becomes the Z_c x Z_c identity cyclically shifted to the right by P_ij = V_ij mod Z_c, every
zero entry a Z_c x Z_c zero block. Row k of a block shifted by P has its 1 in column (k + P) mod Z_c,
so check (i, k) involves variable (j, (k + P_ij) mod Z_c).

                                      base graph 1            base graph 2
    rows x columns                    46 x 68                 42 x 52
    systematic columns (K / Z_c)      22                      10
    core parity columns               22-25                   10-13
    extension parity columns          26-67                   14-51
    coded bits N = (columns - 2) Z_c  66 Z_c                  50 Z_c
    largest code block K_cb           8448                    3840
    lowest rate without repetition    1/3                     1/5

The K systematic bits c are the K' information bits followed by K - K' filler bits (zeros, known to
the receiver). With s systematic columns, the encoder finds the parity w such that H [c; w] = 0:

    rows 0..3 summed:  core columns s+1 .. s+3 cancel, column s leaves one shift  ->  p_s
    row 0, 1, 2:       each then has exactly one unknown core column              ->  p_s+1 .. p_s+3
    rows 4..:          each defines one extension column, s + i for row i

The shift left in column s is 0 or 1 except for BG1 with i_LS = 6, where it is 105 mod Z_c.

The first 2 Z_c systematic bits are never transmitted (d_k = c_{k + 2 Z_c}): N bits enter rate
matching. ``encode`` returns the full N + 2 Z_c word; ``rate_matching`` does the rest.

Parameter selection (Section 5.2.2)
-----------------------------------
    BG1: K_b = 22
    BG2: K_b = 10 if B > 640,  9 if B > 560,  8 if B > 192,  else 6
    Z_c = the smallest lifting size (any set) with K_b Z_c >= K'
The spec selects K_b from B, the transport block size with its CRC, and this module from K'. The two
agree: B = K' for one code block, and with several (B > 3840) K' > 640 as well. Longer blocks are
split by ``segmentation``.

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
checks (early termination), or after ``max_iter`` iterations.

Three implementations return the same bits, LLRs and iteration counts (``decode(..., backend=...)``):
    "cpp"      _ldpc_core.cpp, the min-sum family only; the default where it applies
    "numpy"    this file, every algorithm; one array operation per layer for the whole batch
    "python"   ldpc_python.py, one check at a time in plain Python; the slow, readable reference
BP stays in NumPy: its tanh and atanh are library functions whose last bit differs between NumPy and the
C++ library, so a C++ version could not be compared bit for bit.

``decode(..., fixed=FixedPoint(bits, step))`` runs the min-sum family on small integers, as hardware does. The
number format is described in ``fixed_point.py``; it exists in C++ and NumPy, again with identical results.

LLR convention as everywhere in nrsim: L = ln P(b=0)/P(b=1), hard decision ``L < 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial

import numpy as np

from . import ldpc_python
from .fixed_point import FixedPoint, check_node_fixed, integer_rule
from .ldpc_tables import BG1, BG1_COLS, BG1_ROWS, BG2, BG2_COLS, BG2_ROWS, LIFTING_SETS

try:
    from . import _ldpc_core            # built by ``pip install -e .``, see setup.py
except ImportError:
    _ldpc_core = None

K_CB = {1: 8448, 2: 3840}  # maximum code block size per base graph (38.212 Section 5.2.2)
N_SYS_COLS = {1: 22, 2: 10}                                 # systematic columns
_BASE_GRAPHS = {1: (BG1, BG1_ROWS, BG1_COLS), 2: (BG2, BG2_ROWS, BG2_COLS)}
N_PUNCTURED_COLS = 2       # the first 2 Z_c systematic bits are not transmitted
KNOWN_LLR = 1e3            # LLR given to filler bits, known zeros (finite, so BP's tanh stays exact); channel LLRs are limited to it
_LLR_CLIP = 1e4            # posterior clip. A posterior is channel LLR + messages, and clipping breaks that sum, so channel LLRs must stay below
_TANH_EPS = 1e-15          # keeps atanh finite in the BP check node (|R| <= ~35)
_NOT_BUILT = "the C++ decoder core is not built or out of date; run: pip install -e . --no-deps"


def lifting_sizes() -> np.ndarray:
    return np.array(sorted(z for s in LIFTING_SETS for z in s))


def set_index(zc: int) -> int:
    for i, s in enumerate(LIFTING_SETS):
        if zc in s:
            return i
    raise ValueError(f"{zc} is not a lifting size of 38.212 Table 5.3.2-1")


def select_kb(k_info: int, bg: int = 2) -> int:
    """K_b (38.212 Section 5.2.2)."""
    if bg == 1:
        return N_SYS_COLS[1]
    if k_info > 640:
        return 10
    if k_info > 560:
        return 9
    if k_info > 192:
        return 8
    return 6


@dataclass(frozen=True, eq=False)   # identity hash: ldpc_code() caches one object per code
class LDPCCode:
    """One lifted base graph: everything the encoder, rate matching and decoder need."""

    bg: int                             # base graph, 1 or 2
    k_info: int                         # K': information bits (code block incl. its CRC)
    zc: int                             # lifting size Z_c
    i_ls: int                           # set index of Z_c
    kb: int                             # K_b used to select Z_c
    layers: tuple                       # per base row: (columns (d,), shifts (d,)) with P = V mod Z_c

    @property
    def n_sys_cols(self) -> int:        # systematic base-graph columns: 22 or 10
        return N_SYS_COLS[self.bg]

    @property
    def n_rows(self) -> int:
        return _BASE_GRAPHS[self.bg][1]

    @property
    def n_cols(self) -> int:
        return _BASE_GRAPHS[self.bg][2]

    @property
    def k(self) -> int:                 # K = 22 Z_c or 10 Z_c systematic bits incl. filler
        return self.n_sys_cols * self.zc

    @property
    def n_filler(self) -> int:
        return self.k - self.k_info

    @property
    def n_full(self) -> int:            # every column of H: 68 Z_c or 52 Z_c
        return self.n_cols * self.zc

    @property
    def n(self) -> int:                 # N = 66 Z_c or 50 Z_c: without the punctured 2 Z_c
        return (self.n_cols - N_PUNCTURED_COLS) * self.zc

    @property
    def n_checks(self) -> int:
        return self.n_rows * self.zc

    @property
    def filler_slice(self) -> slice:    # filler positions in the full word
        return slice(self.k_info, self.k)

    def base_matrix(self) -> np.ndarray:
        """Base-graph-sized shift matrix P_ij (-1 for a zero block)."""
        b = -np.ones((self.n_rows, self.n_cols), dtype=int)
        for i, (cols, shifts) in enumerate(self.layers):
            b[i, cols] = shifts
        return b


@lru_cache(maxsize=None)
def ldpc_code(k_info: int, zc: int | None = None, bg: int = 2) -> LDPCCode:
    """The code for one block of K' bits; ``zc`` forces a lifting size (tests use small ones)."""
    if bg not in _BASE_GRAPHS:
        raise ValueError("bg must be 1 or 2")
    if not 1 <= k_info <= K_CB[bg]:
        raise ValueError(f"K' = {k_info}: one BG{bg} code block holds 1..{K_CB[bg]} bits "
                         "(longer transport blocks go through segmentation)")
    kb = select_kb(k_info, bg)
    if zc is None:
        zs = lifting_sizes()
        zc = int(zs[np.searchsorted(zs, -(-k_info // kb))])   # smallest Z with K_b Z >= K'
    if N_SYS_COLS[bg] * zc < k_info:
        raise ValueError(f"Z_c = {zc} is too small for K' = {k_info}")
    i_ls = set_index(zc)
    entries, n_rows, _ = _BASE_GRAPHS[bg]
    rows: list[list[tuple[int, int]]] = [[] for _ in range(n_rows)]
    for i, j, v in entries:
        rows[i].append((j, v[i_ls] % zc))
    layers = tuple((np.array([j for j, _ in r]), np.array([p for _, p in r])) for r in rows)
    return LDPCCode(bg=bg, k_info=k_info, zc=zc, i_ls=i_ls, kb=kb, layers=layers)


def parity_check_matrix(code: LDPCCode):
    """H (n_checks x n_full) as a scipy CSR matrix of 0/1, built literally from the spec definition."""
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
    """Systematic encoding. ``info_bits`` (..., K') -> full code word (..., N + 2 Z_c) of 0/1.

    The word holds [information, filler zeros, core parity, extension parity]; it satisfies
    H c = 0 including the 2 Z_c bits that rate matching later punctures.
    """
    info_bits = np.asarray(info_bits)
    lead = info_bits.shape[:-1]
    if info_bits.shape[-1] != code.k_info:
        raise ValueError(f"expected {code.k_info} information bits, got {info_bits.shape[-1]}")
    z, n_sys = code.zc, code.n_sys_cols
    cw = np.zeros(lead + (code.n_cols, z), dtype=np.uint8)
    sys = np.zeros(lead + (code.k,), dtype=np.uint8)
    sys[..., :code.k_info] = info_bits
    cw[..., :n_sys, :] = sys.reshape(lead + (n_sys, z))

    def row_sum(i: int, skip: int | None = None) -> np.ndarray:
        cols, shifts = code.layers[i]
        acc = np.zeros(lead + (z,), dtype=np.uint8)
        for j, p in zip(cols, shifts):
            if j != skip:
                acc ^= _shift(cw[..., j, :], p)
        return acc

    # Core: summing rows 0..3 cancels the last three core columns; the first leaves one block I_b.
    lam = [row_sum(i, skip=None) for i in range(4)]       # parity columns still zero here
    s = lam[0] ^ lam[1] ^ lam[2] ^ lam[3]
    first = [p for i in range(4) for j, p in zip(*code.layers[i]) if j == n_sys]
    counts = {p: first.count(p) for p in first}
    odd = [p for p, n in counts.items() if n % 2]
    if len(odd) != 1:
        raise AssertionError("base graph core is not of the 38.212 dual-diagonal form")
    cw[..., n_sys, :] = np.roll(s, int(odd[0]), axis=-1)  # solve I_b p = s  ->  p = roll(s, +b)
    for i in range(3):                                    # one new core column per row, shift 0
        col = n_sys + 1 + i
        cw[..., col, :] = row_sum(i, skip=col)
    for i in range(4, code.n_rows):                       # extension: column n_sys + i, shift 0
        cw[..., n_sys + i, :] = row_sum(i, skip=n_sys + i)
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
    """H c mod 2 for hard bits (B, n_full) -> (B, n_checks)."""
    return _syndrome_t(code, np.ascontiguousarray(np.asarray(hard, dtype=np.uint8).T)).T


def _syndrome_t(code: LDPCCode, hard_t: np.ndarray) -> np.ndarray:
    """Same, with code words along the last axis: (n_full, B) uint8 -> (n_checks, B)."""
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
    llr: np.ndarray           # (B, n_full) a-posteriori LLRs
    valid: np.ndarray         # (B,) bool: all parity checks satisfied
    iterations: np.ndarray    # (B,) iterations used


def cpp_available() -> bool:
    """True if the C++ decoder core has been built (``pip install -e . --no-deps`` builds it)."""
    return _ldpc_core is not None


def _min_sum_rule(algorithm: str, alpha: float, beta: float) -> tuple[float, float]:
    """The (scale, offset) with which |R| = max(scale * min|Q| - offset, 0) is the given variant."""
    return {"nms": (float(alpha), 0.0), "oms": (1.0, float(beta)), "ms": (1.0, 0.0)}[algorithm]


def decode(code: LDPCCode, llr: np.ndarray, max_iter: int = 20, algorithm: str = "nms", alpha: float = 0.75,
           beta: float = 0.5, early_stop: bool = True, backend: str = "auto",
           fixed: FixedPoint | None = None) -> DecodeResult:
    """Layered decoding of channel LLRs (B, n_full): 0 for punctured bits, +large for filler.

    ``rate_matching.rate_recover`` produces exactly this input. ``backend`` only changes the speed, see
    the module docstring; "auto" is "cpp" for the min-sum family if it has been built, else "numpy".
    ``fixed`` quantises the LLRs and decodes in fixed point; the returned LLRs are integers times ``fixed.step``.
    """
    llr = np.atleast_2d(np.asarray(llr, dtype=float))
    if llr.shape[1] != code.n_full:
        raise ValueError(f"expected {code.n_full} LLRs per code word, got {llr.shape[1]}")
    if not np.isfinite(llr).all():
        raise ValueError(f"LLRs must be finite; a known bit gets +-{KNOWN_LLR:g}")
    llr = np.clip(llr, -KNOWN_LLR, KNOWN_LLR)               # QPSK at 33 dB reaches 15000; without this, min-sum then loses slots
    if algorithm not in ("bp", "nms", "oms", "ms"):
        raise ValueError(f"unknown decoder {algorithm!r}; choose bp, nms, oms or ms")
    if backend not in ("auto", "cpp", "numpy", "python"):
        raise ValueError(f"unknown backend {backend!r}; choose auto, cpp, numpy or python")
    if backend == "auto":
        backend = "cpp" if algorithm != "bp" and cpp_available() else "numpy"
    if backend != "numpy" and algorithm == "bp":
        raise ValueError(f"the {backend} backend has the min-sum family only; use numpy for bp")

    if fixed is not None:
        post, valid, iterations = _decode_fixed(code, llr, max_iter, algorithm, alpha, beta, early_stop, backend, fixed)
    elif backend == "numpy":
        check = partial(check_node, algorithm=algorithm, alpha=alpha, beta=beta)
        post, valid, iterations = _decode_numpy(code, llr, max_iter, check, _LLR_CLIP, early_stop)
    elif backend == "python":
        post, valid, iterations = ldpc_python.decode_min_sum(
            code, llr, max_iter, *_min_sum_rule(algorithm, alpha, beta), _LLR_CLIP, early_stop)
    else:
        if _ldpc_core is None:
            raise RuntimeError(_NOT_BUILT)
        post, valid, iterations = _ldpc_core.decode_min_sum(
            llr, *_edge_list(code), code.zc, max_iter, *_min_sum_rule(algorithm, alpha, beta), _LLR_CLIP, early_stop)
    info = (post[:, :code.k_info] < 0).astype(np.uint8)
    return DecodeResult(info_bits=info, llr=post, valid=valid, iterations=iterations)


@lru_cache(maxsize=None)
def _edge_list(code: LDPCCode) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The base graph for the C++ core: edges ptr[i]..ptr[i+1]-1 of row i, their columns and shifts."""
    ptr = np.cumsum([0] + [cols.size for cols, _ in code.layers])
    return tuple(a.astype(np.int32) for a in (ptr, np.concatenate([c for c, _ in code.layers]),
                                              np.concatenate([p for _, p in code.layers])))


def _decode_fixed(code: LDPCCode, llr: np.ndarray, max_iter: int, algorithm: str, alpha: float, beta: float,
                  early_stop: bool, backend: str, fixed: FixedPoint) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if algorithm == "bp" or backend == "python":
        raise ValueError("fixed point exists for the min-sum family, in the cpp and numpy backends")
    alpha16, offset = integer_rule(algorithm, alpha, beta, fixed.step)
    x = fixed.quantize(llr, fixed.channel_limit(alpha16, offset))
    x[:, code.filler_slice] = fixed.post_max                            # known zeros
    if backend == "cpp":
        if not hasattr(_ldpc_core, "decode_fixed"):                     # missing, or an older build
            raise RuntimeError(_NOT_BUILT)
        post, valid, iterations = _ldpc_core.decode_fixed(
            x, *_edge_list(code), code.zc, max_iter, alpha16, offset, fixed.msg_max, fixed.post_max, early_stop)
    else:
        check = partial(check_node_fixed, alpha16=alpha16, offset=offset, msg_max=fixed.msg_max)
        post, valid, iterations = _decode_numpy(code, x, max_iter, check, fixed.post_max, early_stop)
    return post * fixed.step, valid, iterations


def _decode_numpy(code: LDPCCode, llr: np.ndarray, max_iter: int, check, clip, early_stop: bool,
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched layered decoder, floating or fixed point: ``check`` maps the inputs of a layer to its messages and
    ``clip`` bounds the posteriors. Internally the code words are the last (contiguous) axis, so gathering a
    layer's variables copies whole rows."""
    layer_idx, _, _ = _decoder_tables(code)
    b_total = llr.shape[0]
    post_out = llr.copy()
    iters_out = np.full(b_total, max_iter, dtype=int)
    valid_out = np.zeros(b_total, dtype=bool)

    active = np.arange(b_total)
    # A copy, always: with B = 1 the transpose is contiguous already and would be the caller's own array.
    post = np.array(llr.T, order="C")                                   # (n_full, B)
    msgs = [np.zeros(idx.shape + (b_total,), llr.dtype) for idx in layer_idx]   # (d, Z_c, B) per layer
    for it in range(1, max_iter + 1):
        for idx, r in zip(layer_idx, msgs):
            q = post[idx] - r
            r_new = check(q)
            post[idx] = np.clip(q + r_new, -clip, clip)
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
    return post_out, valid_out, iters_out
