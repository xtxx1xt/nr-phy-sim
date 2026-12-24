"""Coded bits against golden vectors from NVIDIA Sionna (written by validation/sionna_compare.py --vectors)."""

from pathlib import Path

import numpy as np
import pytest

from nrsim.coding import crc_attach, encode, ldpc_code, rate_match, select_base_graph

VECTORS = np.load(Path(__file__).parent / "data" / "sionna_ldpc_vectors.npz")
CASES = [tuple(int(v) for v in name.split("_")[1:]) for name in VECTORS.files if name.startswith("coded_")]


def test_vectors_cover_both_base_graphs_and_every_modulation_order():
    assert {select_base_graph(k, k / e) for k, e, _ in CASES} == {1, 2}
    assert {qm for _, _, qm in CASES} == {2, 4, 6, 8}
    assert {(1024, 3072, 2), (1024, 2048, 2), (1024, 1536, 2)} <= set(CASES)      # R = 1/3, 1/2, 2/3


@pytest.mark.parametrize("k_prime, e, qm", CASES)
def test_crc_encoder_and_rate_matching_equal_sionna(k_prime, e, qm):
    payload = np.unpackbits(VECTORS[f"payload_{k_prime}_{e}_{qm}"], count=k_prime - 24)
    expect = np.unpackbits(VECTORS[f"coded_{k_prime}_{e}_{qm}"], count=e)
    code = ldpc_code(k_prime, bg=select_base_graph(k_prime, k_prime / e))
    assert np.array_equal(rate_match(code, encode(code, crc_attach(payload, "24A")), e, rv=0, qm=qm), expect)
