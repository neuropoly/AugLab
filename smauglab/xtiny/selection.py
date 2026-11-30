"""Collapse detection: from one sensitivity score per candidate to the chosen candidate.

Sec. 2.2 of the paper, as the authors' release computes it (commit 2b3654a, "align the
config selection with the simplified paper equations"). With the N candidates ordered
widest first, ``i = 0 .. N-1``, and ``S_i`` their sensitivity scores:

    S~_i       = (S_i - min S) / (max S - min S)        (all zero if max S == min S)
    d_i        = |S~_{i+1} - S~_i|                      i = 0 .. N-2
    TV_pre(k)  = mean(d_0 .. d_k)
    TV_post(k) = mean(d_{k+1} .. d_{N-2})               k = 1 .. N-4
    k*         = argmax_k TV_post(k) - TV_pre(k)        first maximum, i.e. the widest, on a tie

and the chosen network is candidate ``k*``. Both windows hold at least two steps, so at
least five candidates must have a finite score. A candidate whose score is not finite is
left out before normalizing.

The arXiv text (v2) writes the two windows as sums, ``sum_{i<k} d_i`` and
``sum_{i>=k} d_i`` over ``k = 2 .. N-1``. The release uses the means above, and this
module follows the release.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from smauglab.xtiny.family import cap_of

#: Fewest finite scores the split needs: two steps on each side of it.
MIN_CANDIDATES = 5


@dataclass(frozen=True)
class Selection:
    """Every quantity the choice was made from, candidates widest first."""

    configs: list[str]
    params: list[int]
    scores: list[float]
    normalized: list[float]
    steps: list[float]
    #: ``TV_post(k) - TV_pre(k)`` for each admissible split ``k``.
    objective: dict[int, float]
    k: int

    @property
    def chosen(self) -> str:
        return self.configs[self.k]


def normalize(scores: ArrayLike) -> np.ndarray:
    """Min-max normalize to [0, 1]; a constant sequence maps to zeros."""
    values = np.asarray(scores, dtype=float)
    low, high = values.min(), values.max()
    if high == low:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def split_objective(normalized: ArrayLike) -> dict[int, float]:
    """``TV_post(k) - TV_pre(k)`` for ``k = 1 .. N-4`` (see the module docstring)."""
    steps = np.abs(np.diff(np.asarray(normalized, dtype=float)))
    return {k: float(np.mean(steps[k + 1 :]) - np.mean(steps[: k + 1])) for k in range(1, len(steps) - 2)}


def select(configs: Sequence[str], params: Sequence[int], scores: Sequence[float]) -> Selection:
    """Choose a candidate. All three sequences are ordered widest first."""
    kept = [i for i, score in enumerate(scores) if math.isfinite(score)]
    if len(kept) < MIN_CANDIDATES:
        raise ValueError(f"the collapse split needs at least {MIN_CANDIDATES} candidates with a finite score, got {len(kept)}")
    configs = [configs[i] for i in kept]
    params = [int(params[i]) for i in kept]
    scores = [float(scores[i]) for i in kept]

    normalized = normalize(scores)
    objective = split_objective(normalized)
    # max() keeps the first of equal values, and the keys run widest first.
    k = max(objective, key=lambda split: objective[split])
    return Selection(
        configs=configs,
        params=params,
        scores=scores,
        normalized=normalized.tolist(),
        steps=np.abs(np.diff(normalized)).tolist(),
        objective=objective,
        k=k,
    )


def select_from_rows(rows: Iterable[Mapping[str, str]], configuration: str) -> Selection:
    """Choose from score rows with ``cfg``, ``params`` and ``jacobian`` columns.

    Rows of other configurations and rows with a non-finite score are ignored, and a
    candidate listed twice keeps its last finite row, as in the release. The release writes
    the same three columns, so its CSVs replay here too.
    """
    by_cap: dict[int, tuple[str, int, float]] = {}
    for row in rows:
        cap = cap_of(row["cfg"], configuration)
        score = float(row["jacobian"])
        if cap is not None and math.isfinite(score):
            by_cap[cap] = (row["cfg"], int(float(row["params"])), score)
    ordered = [by_cap[cap] for cap in sorted(by_cap, reverse=True)]
    return select([c for c, _, _ in ordered], [p for _, p, _ in ordered], [s for _, _, s in ordered])


def report(selection: Selection) -> str:
    """The table the choice was made from, and the choice."""
    lines = [f"{'candidate':<32} {'params':>12} {'S':>12} {'S~':>7} {'d':>7} {'TVpost-TVpre':>13}"]
    for i, config in enumerate(selection.configs):
        step = f"{selection.steps[i]:7.4f}" if i < len(selection.steps) else " " * 7
        split = f"{selection.objective[i]:13.4f}" if i in selection.objective else ""
        mark = "  <-" if i == selection.k else ""
        lines.append(
            f"{config:<32} {selection.params[i]:>12,} {selection.scores[i]:12.5g} {selection.normalized[i]:7.4f} {step} {split}{mark}".rstrip()
        )
    lines.append(f"XTinyU-Net: {selection.chosen} ({selection.params[selection.k]:,} parameters)")
    return "\n".join(lines)
