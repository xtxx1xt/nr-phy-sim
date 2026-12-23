"""CRC (38.212 Section 5.1) against long division, published check values and its algebra."""

import numpy as np
import pytest

from nrsim.coding import crc_attach, crc_check, crc_length, crc_parity
from nrsim.coding.crc import CRC_EXPONENTS

ALL = list(CRC_EXPONENTS)


def _long_division(bits, name) -> np.ndarray:
    """Remainder of a(D) D^L, dividing bit by bit as on paper."""
    exps = CRC_EXPONENTS[name]
    length = exps[0]
    g = np.zeros(length + 1, dtype=int)
    g[[length - e for e in exps]] = 1                     # highest power first
    r = np.concatenate([np.asarray(bits, dtype=int), np.zeros(length, dtype=int)])
    for i in range(len(bits)):
        if r[i]:
            r[i:i + length + 1] ^= g
    return r[-length:]


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("a", [1, 7, 24, 100, 1001])
def test_parity_is_the_remainder_of_long_division(name, a):
    bits = np.random.default_rng(a).integers(0, 2, a)
    assert np.array_equal(crc_parity(bits, name), _long_division(bits, name))


@pytest.mark.parametrize("name, value", [
    ("24A", 0xCDE703), ("24B", 0x23EF52), ("24C", 0xF48279), ("16", 0x31C3), ("11", 0x5CA), ("6", 0x15),
])
def test_standard_check_values(name, value):
    """CRC of the ASCII string '123456789', the check input of the usual CRC catalogues."""
    bits = np.unpackbits(np.frombuffer(b"123456789", dtype=np.uint8))
    assert int("".join(map(str, crc_parity(bits, name))), 2) == value


@pytest.mark.parametrize("name", ALL)
def test_attach_check_batches_and_linearity(name):
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 2, (2, 3, 5, 200), dtype=np.uint8)
    coded = crc_attach(a, name)
    assert coded.shape == (3, 5, 200 + crc_length(name))
    assert np.array_equal(coded[..., :200], a)
    assert crc_check(coded, name).shape == (3, 5) and crc_check(coded, name).all()
    assert np.array_equal(crc_parity(a ^ b, name), crc_parity(a, name) ^ crc_parity(b, name))
    assert crc_check(np.zeros(300, np.uint8), name)       # the all-zero block passes: no inversion
    e = (rng.random(coded.shape) < 0.01).astype(np.uint8)   # the verdict depends on the error only
    assert np.array_equal(crc_check(coded ^ e, name), crc_check(e, name))


@pytest.mark.parametrize("name", ALL)
def test_single_errors_and_bursts_up_to_l_are_always_detected(name):
    n, length = 300, crc_length(name)
    assert not crc_check(np.eye(n, dtype=np.uint8), name).any()
    rng = np.random.default_rng(2)
    bursts = np.zeros((500, n), np.uint8)
    for row in bursts:
        width = rng.integers(2, length + 1)
        start = rng.integers(0, n - width + 1)
        row[start:start + width] = rng.integers(0, 2, width)
        row[start] = row[start + width - 1] = 1
    assert not crc_check(bursts, name).any()


@pytest.mark.parametrize("name, n", [("6", 14), ("11", 17)])
def test_undetected_fraction_is_two_to_the_minus_l(name, n):
    """Over all 2^n error patterns exactly 2^(n - L) are multiples of the generator."""
    patterns = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    assert crc_check(patterns, name).sum() == 2 ** (n - crc_length(name))


def test_unknown_crc():
    with pytest.raises(ValueError):
        crc_length("32")
