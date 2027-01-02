"""MCS table 1 and transport block sizes of py3gpp, an independent implementation of 38.214, stored as golden vectors for tests/test_tbs.py.

    pip install py3gpp==0.6.0           (in its own environment; nrsim is not needed)
    python validation/py3gpp_tbs.py     writes tests/data/py3gpp_tbs_vectors.npz (a few seconds)

Allocations with fewer than 24 information bits before quantisation are left out: py3gpp takes an absolute value in the exponent of
step 3 and quantises those too coarsely. The smallest transport block has 24 bits, so nothing is lost.
"""

from pathlib import Path

import numpy as np
from py3gpp import nrPDSCHMCSTables, nrTBS

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "py3gpp_tbs_vectors.npz"
NAMES = {2: "QPSK", 4: "16QAM", 6: "64QAM"}
PRBS = (1, 2, 3, 5, 8, 11, 17, 24, 32, 51, 66, 79, 106, 133, 162, 217, 245, 273)
RES_PER_PRB = (36, 120, 132, 156, 168)          # 168: capped at 156
LAYERS = (1, 2, 3, 4)


def main():
    _, qm, rate_x1024, _ = nrPDSCHMCSTables().QAM64Table._table
    tbs = np.zeros((qm.size, len(PRBS), len(RES_PER_PRB), len(LAYERS)), dtype=np.int32)      # 0: left out
    for i, p, r, v in np.ndindex(tbs.shape):
        args = LAYERS[v], PRBS[p], RES_PER_PRB[r]
        if args[0] * args[1] * min(156, args[2]) * qm[i] * rate_x1024[i] >= 24 * 1024:
            tbs[i, p, r, v] = nrTBS(NAMES[int(qm[i])], *args, float(rate_x1024[i]) / 1024)
    np.savez_compressed(OUT, qm=qm.astype(np.int8), rate_x1024=rate_x1024.astype(np.int16), prbs=PRBS, res_per_prb=RES_PER_PRB,
                        layers=LAYERS, tbs=tbs)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB), {np.count_nonzero(tbs)} transport block sizes")


if __name__ == "__main__":
    main()
