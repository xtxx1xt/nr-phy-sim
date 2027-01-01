"""The SNR loss caused by the headline CFO of configs/residual_cfo.yaml, with ten times the slots of that experiment.

    python validation/residual_cfo_headline.py -j 0           ~13 min on 4 cores
    python validation/residual_cfo_headline.py --slots 200    trial run

The experiment draws whole curves with at most 800 slots per point, which leaves about 0.3 dB of uncertainty in each loss.
Here only the two SNRs around a BLER of 0.1 are simulated, without CFO and with the headline CFO left uncorrected.
"""

import argparse
from pathlib import Path

import numpy as np

from nrsim.config import load_config
from nrsim.experiments.residual_cfo import NONE, TRACK, sweep_trial
from nrsim.sim import StopRule, run_sweep

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "residual_cfo.yaml"
SNRS = {"16QAM": ((11.5, 12.0), (16.0, 17.0)), "64QAM": ((20.0, 21.0), (28.0, 28.5))}      # without CFO, with it


def crossing(points, slots: int, target: float) -> tuple[float, float]:
    """SNR at the target BLER on the line through two points in log BLER, and its standard error from the error counts."""
    (x0, n0), (x1, n1) = points
    slope = np.log(n0 / n1) / (x1 - x0)
    w = np.log(n0 / (slots * target)) / np.log(n0 / n1)
    spread = np.hypot((1 - w) * np.sqrt(1 / n0 - 1 / slots), w * np.sqrt(1 / n1 - 1 / slots)) / abs(slope)
    return float(x0 + w * (x1 - x0)), float(spread)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=int, default=8000, help="slots per point")
    ap.add_argument("--seed", type=int, default=1717)
    ap.add_argument("-j", "--workers", type=int, default=1, help="0 = all cores")
    args = ap.parse_args()

    params = load_config(CONFIG)["params"]
    head, target = float(params["headline_cfo"]), float(params["bler_target"])
    points = []
    for spec in params["sweep"]:
        for cfo, snrs in zip((0.0, head), SNRS[spec["modulation"]]):
            sets = {"uncorrected": [cfo] if cfo else [], "ici_only": [], "tracked": [] if cfo else [0.0]}
            points += [({**params, **spec, "cfo": sets}, snr, {"modulation": spec["modulation"], "cfo": cfo}) for snr in snrs]
    stop = StopRule(target_errors=args.slots + 1, max_trials=args.slots, min_trials=args.slots, count="block")
    results = run_sweep(sweep_trial, points, stop, args.seed, args.workers)

    errors = {}
    for r in results:
        name = NONE if r.tags["cfo"] else TRACK
        n = int(r.extra[f"errors|{name}|{r.tags['cfo']:g}"])
        errors.setdefault((r.tags["modulation"], r.tags["cfo"]), []).append((r.snr_db, n))
        print(f"{r.tags['modulation']}  CFO {r.tags['cfo']:<8g} SNR {r.snr_db:4g} dB  BLER {n / args.slots:.4f}  ({n} errors)")

    for mod in SNRS:
        (free, e0), (left, e1) = (crossing(errors[mod, cfo], args.slots, target) for cfo in (0.0, head))
        print(f"{mod}: BLER {target:g} at {free:.2f} dB without CFO, at {left:.2f} dB with CFO {head:g} left in: "
              f"{left - free:.2f} dB, standard error {np.hypot(e0, e1):.2f} dB")


if __name__ == "__main__":
    main()
