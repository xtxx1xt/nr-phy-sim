"""Registry of runnable experiments: ``experiment:`` in a config picks one."""

from . import awgn_ber, bg_compare, ce_compare, coded_fading, ldpc_awgn, nms_study, ofdm_awgn, ofdm_fading
from . import fixed_point, kbest_detection, ldpc_benchmark, link_adaptation, mimo_detection, residual_cfo, synchronization, tb_awgn, tdl_channel

EXPERIMENTS = {
    "awgn_ber": awgn_ber,
    "ofdm_awgn": ofdm_awgn,
    "tdl_channel": tdl_channel,
    "ofdm_fading": ofdm_fading,
    "ce_compare": ce_compare,
    "ldpc_awgn": ldpc_awgn,
    "ldpc_benchmark": ldpc_benchmark,
    "nms_study": nms_study,
    "fixed_point": fixed_point,
    "bg_compare": bg_compare,
    "tb_awgn": tb_awgn,
    "coded_fading": coded_fading,
    "mimo_detection": mimo_detection,
    "kbest_detection": kbest_detection,
    "synchronization": synchronization,
    "residual_cfo": residual_cfo,
    "link_adaptation": link_adaptation,
}
