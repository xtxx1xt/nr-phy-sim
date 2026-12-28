"""Soft-output K-best detection for spatial multiplexing (breadth-first tree search with a candidate list).

The maximum-likelihood detector looks for the x that minimises |y - H x|^2 over all M^Nt symbol vectors. K-best
searches the same metric level by level and keeps only the K best partial vectors at each level.

Preprocessing (per channel matrix). H = Q R turns the metric into |z - R x|^2 with z = Q^H y and R upper triangular, so
the metric can be built up one stream at a time, starting from the last column. Two refinements decide how large K has
to be, because a path thrown away at an early level is lost for good:
  * ``sort``: sorted QR decomposition (Wuebben et al. 2001). The columns are orthogonalised weakest first, which leaves
    a strong stream for the top of the tree, where errors would propagate.
  * ``mmse``: QR of the extended matrix [H; sqrt(N0) I] (Wuebben et al. 2003). The tree metric becomes
    |y - H x|^2 + N0 |x|^2: directions in which H is weak no longer steer the search. The term N0 |x|^2 is subtracted
    again before LLRs are formed, so the LLRs use the true likelihood of every candidate.

Search. For square QAM the diagonal of R is real and I and Q of a symbol do not interact, so every complex level splits
into two real ones with sqrt(M) amplitudes: 2 Nt levels. Each level evaluates the metric of all children of the
survivors and keeps the K smallest. The last level keeps all its children: they are evaluated anyway and make the list
up to sqrt(M) times longer.

K = 1 is ordered successive interference cancellation with hard decisions (on I and Q in turn). K >= sqrt(M)^(2 Nt - 1)
never discards anything: the output is then the exact max-log maximum-likelihood LLR.

Soft output (max-log, over the candidate list L; Hochwald and ten Brink 2003):

    LLR(b) = [min_{x in L, b=1} |y - H x|^2 - min_{x in L, b=0} |y - H x|^2] / N0

If all candidates agree on a bit, one of the minima does not exist. The list then only says that the bit is reliable, not
how reliable, and the LLR is set to +-``llr_clip``; all other LLRs are clipped to the same value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..modulation import _axis_table


@dataclass(frozen=True)
class KBest:
    """Detector settings; call it like the linear detectors, with the modulation added."""

    k: int
    sort: bool = True
    mmse: bool = True
    llr_clip: float = 8.0

    def __post_init__(self):
        if self.k < 1 or self.llr_clip <= 0:
            raise ValueError("need k >= 1 and llr_clip > 0")

    def __call__(self, y: np.ndarray, H: np.ndarray, n0: float, modulation: str) -> np.ndarray:
        """y (S, Nr), H (S, Nr, Nt) -> LLRs (S, Nt, bits per symbol)."""
        return kbest_llr(y, H, n0, modulation, self)


def qr_decompose(H: np.ndarray, n0: float = 0.0, sort: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """QR of [H; sqrt(n0) I] by modified Gram-Schmidt: H[:, perm] ~ Q1 R.

    Returns Q1 (S, Nr, Nt), the upper Nr rows of Q (all of Q if n0 = 0), R (S, Nt, Nt) with a real positive diagonal, and
    perm (S, Nt): column i of R belongs to stream perm[:, i]. With ``sort`` each step takes the remaining column with the
    smallest norm.
    """
    H = np.asarray(H)
    if H.ndim != 3 or H.shape[2] > H.shape[1]:
        raise ValueError(f"need H of shape (S, Nr, Nt) with Nt <= Nr, got {H.shape}")
    s, nr, nt = H.shape
    rows = np.arange(s)
    Q = H.astype(complex)
    if n0 > 0:
        Q = np.concatenate([Q, np.broadcast_to(np.sqrt(n0) * np.eye(nt), (s, nt, nt))], axis=1)
    R = np.zeros((s, nt, nt), dtype=complex)
    perm = np.tile(np.arange(nt), (s, 1))
    for i in range(nt):
        if sort:
            j = i + np.argmin(np.sum(np.abs(Q[:, :, i:]) ** 2, axis=1), axis=1)
            for A in (Q, R):
                A[rows, :, i], A[rows, :, j] = A[rows, :, j], A[rows, :, i].copy()
            perm[rows, i], perm[rows, j] = perm[rows, j], perm[rows, i].copy()
        R[:, i, i] = np.sqrt(np.sum(np.abs(Q[:, :, i]) ** 2, axis=1))
        Q[:, :, i] /= R[:, i, i, None]
        R[:, i, i + 1:] = np.einsum("sr,srj->sj", Q[:, :, i].conj(), Q[:, :, i + 1:])
        Q[:, :, i + 1:] -= Q[:, :, i, None] * R[:, i, None, i + 1:]
    return Q[:, :nr], R, perm


def _real_tree(z: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The complex triangular system as a real one of twice the size, unknowns in the order Re x0, Im x0, Re x1, ..."""
    s, nt = z.shape
    zr = np.stack([z.real, z.imag], axis=-1).reshape(s, 2 * nt)
    Rr = np.empty((s, 2 * nt, 2 * nt))
    Rr[:, 0::2, 0::2] = Rr[:, 1::2, 1::2] = R.real
    Rr[:, 0::2, 1::2], Rr[:, 1::2, 0::2] = -R.imag, R.imag
    return zr, Rr


def candidate_list(z: np.ndarray, R: np.ndarray, amplitudes: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """K-best search in the real triangular system z = R x + noise, x_i from ``amplitudes`` (L values).

    Returns the P = min(k, L^(n-1)) survivors of the last selection as labels (S, P, n), with column 0 still open, and
    the metrics |z - R x|^2 (S, P, L) of their children: the list holds P L candidates, x_0 being the last index.
    """
    s, n = z.shape
    levels = amplitudes.size
    labels = np.zeros((s, 1, n), dtype=np.int8)
    dist = np.zeros((s, 1))
    residual = z[:, None, :].copy()                                # z - R x for the streams decided so far
    for i in range(n - 1, -1, -1):
        step = residual[:, :, i, None] - R[:, i, i, None, None] * amplitudes
        children = dist[:, :, None] + step * step                                # (S, P, L)
        if i == 0:
            return labels, children
        children = children.reshape(s, -1)
        if children.shape[1] <= k:
            keep = np.broadcast_to(np.arange(children.shape[1]), children.shape)
        else:
            keep = np.argpartition(children, k - 1, axis=1)[:, :k]
        dist = np.take_along_axis(children, keep, axis=1)
        parent, label = keep // levels, keep % levels
        labels = np.take_along_axis(labels, parent[:, :, None], axis=1)
        labels[:, :, i] = label
        residual = np.take_along_axis(residual[:, :, :i], parent[:, :, None], axis=1)
        residual -= amplitudes[label][:, :, None] * R[:, None, :i, i]


def list_llrs(labels: np.ndarray, dist: np.ndarray, table, n0: float, clip: float) -> np.ndarray:
    """Max-log LLRs (S, n, bits per axis) from the output of :func:`candidate_list`."""
    s, _, n = labels.shape
    best = np.empty((s, n, table.amp.size))                        # smallest metric with amplitude a on axis i
    best[:, 0] = dist.min(axis=1)
    path = dist.min(axis=2)[:, :, None]
    for a in range(table.amp.size):
        best[:, 1:, a] = np.where(labels[:, :, 1:] == a, path, np.inf).min(axis=1)
    out = np.empty((s, n, table.q))
    for b in range(table.q):
        one = table.bits[:, b] == 1
        d0, d1 = best[:, :, ~one].min(axis=2), best[:, :, one].min(axis=2)       # at most one of them is infinite
        out[:, :, b] = np.clip((d1 - d0) / n0, -clip, clip)
    return out


def _search(y, H, n0: float, table, cfg: KBest) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(labels, metrics, perm): the candidate list in the order of the tree; the metrics are |y - H x|^2 + constant."""
    Q, R, perm = qr_decompose(H, n0 if cfg.mmse else 0.0, cfg.sort)
    labels, dist = candidate_list(*_real_tree(np.einsum("srt,sr->st", Q.conj(), y), R), table.amp, cfg.k)
    if cfg.mmse:
        energy = table.amp**2
        dist -= n0 * (energy[labels[:, :, 1:]].sum(axis=2)[:, :, None] + energy)
    return labels, dist, perm


def kbest_llr(y: np.ndarray, H: np.ndarray, n0: float, modulation: str, cfg: KBest, chunk: int = 2048) -> np.ndarray:
    """LLRs (S, Nt, bits per symbol) in the order of 38.211; positive favours 0. H includes the transmit scaling."""
    y, H, table = np.asarray(y), np.asarray(H), _axis_table(modulation)
    s, nt = H.shape[0], H.shape[-1]
    out = np.empty((s, nt, 2 * table.q))
    for lo in range(0, s, chunk):                                  # keeps the work arrays small
        part = slice(lo, lo + chunk)
        labels, dist, perm = _search(y[part], H[part], n0, table, cfg)
        llr = list_llrs(labels, dist, table, n0, cfg.llr_clip)     # (S, 2 Nt, q), axes I and Q in turn
        llr = llr.reshape(-1, nt, 2, table.q).swapaxes(2, 3).reshape(-1, nt, 2 * table.q)
        np.put_along_axis(out[part], perm[:, :, None], llr, axis=1)
    return out


def search_metrics(y: np.ndarray, H: np.ndarray, n0: float, modulation: str, cfg: KBest) -> np.ndarray:
    """|y - H x|^2 of every candidate in the list, shape (S, candidates)."""
    y, H = np.asarray(y), np.asarray(H)
    labels, _, perm = _search(y, H, n0, _axis_table(modulation), cfg)
    amp = _axis_table(modulation).amp
    x = np.repeat(amp[labels][:, :, None], amp.size, axis=2)                     # (S, P, L, 2 Nt)
    x[..., 0] = amp
    x = (x[..., 0::2] + 1j * x[..., 1::2]).reshape(len(y), -1, H.shape[-1])
    Hp = np.take_along_axis(H, perm[:, None, :], axis=2)
    return np.sum(np.abs(y[:, None] - np.einsum("srt,sct->scr", Hp, x)) ** 2, axis=2)


# --- complexity --------------------------------------------------------------------------------

def visited_nodes(k: int, n_layers: int, modulation: str) -> int:
    """Partial metrics evaluated per received vector: every child of every survivor on the 2 Nt real levels."""
    levels, paths, total = _axis_table(modulation).amp.size, 1, 0
    for _ in range(2 * n_layers):
        total += paths * levels
        paths = min(k, paths * levels)
    return total


def real_multiplications(k: int, n_layers: int, n_rx: int, modulation: str) -> int:
    """Real multiplications of the search per received vector (QR decomposition not included).

    Q^H y takes 4 Nr Nt. At the level with m streams already decided, each survivor subtracts m products R_ij x_j, and
    each child squares one difference; the L products R_ii a are formed once per level. Nothing is credited for
    the simple values of a.
    """
    levels, paths, total = _axis_table(modulation).amp.size, 1, 4 * n_rx * n_layers
    for decided in range(2 * n_layers):
        total += levels + paths * decided + paths * levels
        paths = min(k, paths * levels)
    return total


def linear_multiplications(n_layers: int, n_rx: int, modulation: str) -> int:
    """The same count for ZF / MMSE with a precomputed filter: x_hat = W y, then one max-log metric (a square and a
    division by the noise level) per amplitude and axis."""
    return 4 * n_rx * n_layers + 2 * 2 * n_layers * _axis_table(modulation).amp.size
