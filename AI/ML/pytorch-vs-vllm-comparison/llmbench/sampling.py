"""How much to measure: adaptive repeats and a running ETA.

Every (config, workload) gets at least `min_repeats` measured runs. More are added only while
the runs disagree: when the coefficient of variation (stdev / mean) of output throughput is
above `target_cv`, another repeat is run, up to `max_repeats`. Quiet measurements stop at the
minimum; noisy ones get the samples they need. The reported value is the median of the good
repeats, so one outlier can't drag it.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

from .util import is_num


@dataclass
class Policy:
    min_repeats: int = 1
    max_repeats: int = 3
    target_cv: float = 0.05        # 5% run-to-run spread on output throughput

    def __post_init__(self):
        self.min_repeats = max(1, self.min_repeats)
        self.max_repeats = max(self.min_repeats, self.max_repeats)


def good(row: dict) -> bool:
    return not row.get("bench_rc") and is_num(row.get("output_throughput"))


def cv(vals: list[float]) -> float:
    vals = [v for v in vals if is_num(v)]
    if len(vals) < 2:
        return float("nan")
    m = statistics.fmean(vals)
    return statistics.stdev(vals) / m if m else float("nan")


def need_more(rows: list[dict], attempted: int, p: Policy, force_extra: int = 0) -> bool:
    """rows = every repeat so far (good or failed); attempted = runs made in this session."""
    ok = [r for r in rows if good(r)]
    if attempted >= p.max_repeats + force_extra:
        return False
    if len(ok) < p.min_repeats + force_extra:
        return True
    if p.min_repeats == 1 and p.max_repeats == 1:
        return False
    c = cv([r["output_throughput"] for r in ok])
    if len(ok) == 1:                          # can't judge noise from one sample
        return p.max_repeats > 1 and p.min_repeats > 1
    return c == c and c > p.target_cv


# Floors on repeats per cell, whatever the preset asks for. One repeat can't show its own spread,
# low concurrency and speculative decoding are the noisiest cells, and the old "quiet" downshift
# (1 repeat once two workloads agreed) left 86% of a full run at n=1.
MIN_REPEATS = 2
MIN_REPEATS_NOISY = 3       # closed loop at c <= 2, and every speculative config


def is_spec_config(cfg) -> bool:
    return "--speculative-config" in (cfg.args or []) or bool((cfg.pt or {}).get("assisted"))


def cell_policy(base: Policy, cfg, w) -> Policy:
    """`base` raised to the floor for this (config, workload)."""
    noisy = is_spec_config(cfg) or (w.closed_loop and 0 < w.concurrency <= 2)
    lo = max(base.min_repeats, MIN_REPEATS_NOISY if noisy else MIN_REPEATS)
    return Policy(lo, max(base.max_repeats, lo), base.target_cv)


class ETA:
    """Remaining-time estimate from the average wall time of the runs done so far."""

    def __init__(self, planned_runs: int):
        self.planned = max(1, planned_runs)
        self.done = 0
        self.t0 = time.time()

    def tick(self) -> None:
        self.done += 1

    def add(self, n: int) -> None:
        self.planned += n

    def __str__(self) -> str:
        if not self.done:
            return "ETA –"
        per = (time.time() - self.t0) / self.done
        left = max(0, self.planned - self.done) * per
        h, m = divmod(int(left / 60), 60)
        return f"ETA ~{h}h{m:02d}m" if h else f"ETA ~{m}m"
