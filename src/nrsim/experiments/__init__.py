"""Registry of runnable experiments: ``experiment:`` in a config picks one."""

from . import awgn_ber

EXPERIMENTS = {
    "awgn_ber": awgn_ber,
}
