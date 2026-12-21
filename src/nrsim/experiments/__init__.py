"""Registry of runnable experiments: ``experiment:`` in a config picks one."""

from . import awgn_ber, ce_compare, ldpc_awgn, ofdm_awgn, ofdm_fading, tdl_channel

EXPERIMENTS = {
    "awgn_ber": awgn_ber,
    "ofdm_awgn": ofdm_awgn,
    "tdl_channel": tdl_channel,
    "ofdm_fading": ofdm_fading,
    "ce_compare": ce_compare,
    "ldpc_awgn": ldpc_awgn,
}
