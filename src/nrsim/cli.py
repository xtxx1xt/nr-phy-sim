"""Command-line entry point.

    nrsim run configs/awgn_ber.yaml                 # full run, results/<name>/
    nrsim run configs/awgn_ber.yaml --quick         # ~10x fewer trials, for debugging
    nrsim run configs/awgn_ber.yaml -j 0            # all CPU cores
    nrsim run configs/awgn_ber.yaml --set seed=3 --set stop.target_errors=300
    nrsim list                                      # available experiments
    nrsim reproduce                                 # every README experiment + figures (~10 min)
    nrsim reproduce --quick                         # the same as a fast smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless figures for terminal, SSH and CI runs

from .config import dump_config, load_config  # noqa: E402
from .experiments import EXPERIMENTS  # noqa: E402


def _cmd_run(args) -> int:
    cfg = load_config(args.config, args.set)
    name = cfg.get("experiment")
    if name not in EXPERIMENTS:
        print(f"unknown experiment {name!r}; available: {sorted(EXPERIMENTS)}", file=sys.stderr)
        return 2

    outdir = Path(args.out or cfg.get("output_dir") or f"results/{name}")
    outdir.mkdir(parents=True, exist_ok=True)
    workers = args.workers if args.workers is not None else int(cfg.get("workers", 1))
    dump_config({**cfg, "_run": {"quick": args.quick, "workers": workers}}, outdir / "config_used.yaml")

    t0 = time.perf_counter()
    summary = EXPERIMENTS[name].run(cfg, outdir, quick=args.quick, workers=workers)
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"results written to {outdir}/")
    if args.check and not summary.get("passed", True):
        return 1
    return 0


def _cmd_reproduce(args) -> int:
    from .reproduce import reproduce

    out = reproduce(args.manifest, quick=args.quick, workers=args.workers, only=args.only or None,
                    out_root=args.out)
    return 1 if out["failed"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nrsim", description="5G NR link-level simulator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run an experiment from a YAML config")
    run.add_argument("config")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="override a config entry, e.g. stop.target_errors=200 (repeatable)")
    run.add_argument("--quick", action="store_true", help="scale the stop rule by 0.1 for fast debugging")
    run.add_argument("-j", "--workers", type=int, default=None, help="processes; 0 = all cores")
    run.add_argument("--out", default=None, help="output directory (default: output_dir in the config)")
    run.add_argument("--check", action="store_true",
                     help="exit with status 1 if the experiment's acceptance check fails")
    run.set_defaults(func=_cmd_run)

    rep = sub.add_parser("reproduce", help="re-run every README experiment and refresh docs/figures")
    rep.add_argument("--manifest", default="docs/figures.yaml")
    rep.add_argument("--quick", action="store_true", help="fast smoke run; leaves docs/ untouched")
    rep.add_argument("-j", "--workers", type=int, default=0, help="processes; 0 = all cores (default)")
    rep.add_argument("--only", nargs="*", help="config names to run, e.g. awgn_ber ce_compare")
    rep.add_argument("--out", default=None, help="output root (default results/reproduce[_quick])")
    rep.set_defaults(func=_cmd_reproduce)

    lst = sub.add_parser("list", help="list experiments")
    lst.set_defaults(func=lambda a: print("\n".join(sorted(EXPERIMENTS))) or 0)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
