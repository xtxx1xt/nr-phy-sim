"""Re-run every experiment behind the README and refresh its figures.

The manifest (``docs/figures.yaml``) lists, in order, each config and the figures it contributes.
A full run executes each experiment with its acceptance check, copies the figures into
``docs/figures/`` and writes ``docs/summaries.json`` (one summary per experiment). A quick run
is a smoke test: it writes under ``results/reproduce_quick/`` and leaves ``docs/`` alone, because
quick figures are too noisy to publish, and it only fails if an experiment crashes: with ~10x
fewer trials the statistical acceptance checks are reported but cannot be judged.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import yaml

from .config import dump_config, load_config
from .experiments import EXPERIMENTS


def load_manifest(path: str | Path) -> tuple[Path, list[dict]]:
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        entries = yaml.safe_load(f)
    root = path.parent.parent                       # docs/figures.yaml -> project root
    for e in entries:
        if not (root / e["config"]).exists():
            raise FileNotFoundError(f"manifest lists a missing config: {e['config']}")
    return root, entries


def reproduce(manifest: str | Path = "docs/figures.yaml", quick: bool = False, workers: int = 0,
              only: list[str] | None = None, out_root: str | Path | None = None, log=print) -> dict:
    root, entries = load_manifest(manifest)
    out_root = Path(out_root) if out_root else root / ("results/reproduce_quick" if quick else "results/reproduce")
    docs_figs = root / "docs" / "figures"
    summaries, failed = {}, []
    t_all = time.perf_counter()

    for e in entries:
        name = Path(e["config"]).stem
        if only and name not in only:
            continue
        cfg = load_config(root / e["config"])
        outdir = out_root / name
        outdir.mkdir(parents=True, exist_ok=True)
        dump_config({**cfg, "_run": {"quick": quick, "workers": workers}}, outdir / "config_used.yaml")
        log(f"=== {name} ({'quick' if quick else 'full'}) ===")
        t0 = time.perf_counter()
        summary = EXPERIMENTS[cfg["experiment"]].run(cfg, outdir, quick=quick, workers=workers,
                                                     log=lambda *a, **k: None)
        summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summaries[name] = summary
        ok = summary.get("passed", True)
        if quick:
            log(f"    ran in {summary['elapsed_s']} s (checks {'pass' if ok else 'fail'}; not judged on a quick run)")
        else:
            log(f"    {'PASS' if ok else 'FAIL'} in {summary['elapsed_s']} s")
            if not ok:
                failed.append(name)
        if not quick:
            docs_figs.mkdir(parents=True, exist_ok=True)
            for src, dst in e["figures"].items():
                shutil.copyfile(outdir / src, docs_figs / dst)

    total = round(time.perf_counter() - t_all, 1)
    if not quick and not only:
        (root / "docs" / "summaries.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    log(f"{len(summaries)} experiments in {total} s; " + ("all passed" if not failed else f"FAILED: {failed}"))
    return {"experiments": list(summaries), "failed": failed, "elapsed_s": total, "quick": quick}
