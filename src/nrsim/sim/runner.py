"""Monte Carlo engine shared by every experiment.

An experiment supplies a *trial function*

    trial(params: dict, snr_db: float, rng: np.random.Generator) -> dict

that simulates one batch (a frame, a slot, or a block of symbols) and returns
counts with the keys ``bit_errors``, ``bits``, ``block_errors``, ``blocks``.
Any other numeric key (e.g. ``expected_bit_errors``) is summed into ``PointResult.extra``.
The engine repeats trials at each SNR point until a stopping rule fires, and
runs SNR points in parallel.

Reproducibility: each point gets its own child of ``np.random.SeedSequence(seed)``,
spawned in task order, so results do not depend on the number of workers.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

TrialFn = Callable[[dict, float, np.random.Generator], dict]
_COUNT_KEYS = ("bit_errors", "bits", "block_errors", "blocks")


@dataclass(frozen=True)
class StopRule:
    """When to stop simulating one SNR point.

    Stops as soon as ``target_errors`` errors of kind ``count`` ("bit" or "block")
    have been collected (after at least ``min_trials``), or after ``max_trials``.
    100 errors gives roughly +/-20% relative accuracy at 95% confidence.
    """

    target_errors: int = 100
    max_trials: int = 1000
    min_trials: int = 1
    count: str = "bit"

    def __post_init__(self):
        if self.count not in ("bit", "block"):
            raise ValueError("StopRule.count must be 'bit' or 'block'")
        if self.min_trials < 1 or self.max_trials < self.min_trials:
            raise ValueError("need 1 <= min_trials <= max_trials")

    def scaled(self, factor: float) -> "StopRule":
        """A cheaper rule for quick debugging runs: every budget, the minimum included, scaled."""
        min_trials = max(1, int(self.min_trials * factor))
        return StopRule(
            target_errors=max(1, int(self.target_errors * factor)),
            max_trials=max(min_trials, int(self.max_trials * factor)),
            min_trials=min_trials,
            count=self.count,
        )


@dataclass
class PointResult:
    snr_db: float
    bit_errors: int = 0
    bits: int = 0
    block_errors: int = 0
    blocks: int = 0
    trials: int = 0
    stopped_by: str = ""
    elapsed_s: float = 0.0
    tags: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    @property
    def ber(self) -> float:
        return self.bit_errors / self.bits if self.bits else float("nan")

    @property
    def bler(self) -> float:
        return self.block_errors / self.blocks if self.blocks else float("nan")

    def as_row(self) -> dict[str, Any]:
        row = {k: v for k, v in asdict(self).items() if k not in ("tags", "extra")}
        row.update(ber=self.ber, bler=self.bler, **self.extra)
        return {**self.tags, **row}


def run_point(
    trial: TrialFn,
    params: dict,
    snr_db: float,
    stop: StopRule,
    seed: int | np.random.SeedSequence,
    tags: dict | None = None,
) -> PointResult:
    rng = np.random.default_rng(seed)
    res = PointResult(snr_db=float(snr_db), tags=dict(tags or {}))
    err_key = "bit_errors" if stop.count == "bit" else "block_errors"
    t0 = time.perf_counter()
    while True:
        out = trial(params, float(snr_db), rng)
        for k, v in out.items():
            if k in _COUNT_KEYS:
                setattr(res, k, getattr(res, k) + int(v))
            else:
                res.extra[k] = res.extra.get(k, 0.0) + float(v)
        res.trials += 1
        if res.trials >= stop.min_trials and getattr(res, err_key) >= stop.target_errors:
            res.stopped_by = "errors"
            break
        if res.trials >= stop.max_trials:
            res.stopped_by = "max_trials"
            break
    res.elapsed_s = time.perf_counter() - t0
    return res


def _run_task(task):
    return run_point(*task)


def run_sweep(
    trial: TrialFn,
    points: Sequence[tuple[dict, float, dict]],
    stop: StopRule,
    seed: int = 0,
    workers: int = 1,
    progress: Callable[[PointResult], None] | None = None,
) -> list[PointResult]:
    """Simulate a list of ``(params, snr_db, tags)`` points.

    ``workers=1`` runs in-process (easiest to debug); ``workers=0`` uses all cores.
    Results come back in the same order as ``points``.
    """
    seeds = np.random.SeedSequence(seed).spawn(len(points))
    tasks = [(trial, p, snr, stop, s, tags) for (p, snr, tags), s in zip(points, seeds)]

    if workers == 0:
        workers = os.cpu_count() or 1
    if workers == 1 or len(tasks) == 1:
        results = []
        for t in tasks:
            r = _run_task(t)
            if progress:
                progress(r)
            results.append(r)
        return results

    # "spawn" behaves the same on macOS (its default) and Linux, so local runs and CI match.
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        results = []
        for r in pool.map(_run_task, tasks):
            if progress:
                progress(r)
            results.append(r)
    return results
