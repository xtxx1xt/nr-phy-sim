"""Registry of runnable experiments: ``experiment:`` in a config picks one."""

from . import awgn_ber, ofdm_awgn

EXPERIMENTS = {
    "awgn_ber": awgn_ber,
    "ofdm_awgn": ofdm_awgn,
}
