"""PSS and SSS of py3gpp, an independent implementation of 38.211, stored as golden vectors for tests/test_sync.py.

    pip install py3gpp==0.6.0           (in its own environment; nrsim is not needed)
    python validation/py3gpp_sync.py    writes tests/data/py3gpp_sync_vectors.npz (a few seconds)
"""

from pathlib import Path

import numpy as np
from py3gpp.nrPSS import nrPSS
from py3gpp.nrSSS import nrSSS

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "py3gpp_sync_vectors.npz"


def main():
    bits = lambda d: np.packbits(np.asarray(d) < 0, axis=-1)  # noqa: E731    -1 is stored as 1
    np.savez_compressed(OUT, pss=bits([nrPSS(c) for c in range(3)]), sss=bits([nrSSS(c) for c in range(1008)]))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
