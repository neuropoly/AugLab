"""Locating the collapse by bisection over the cap, instead of scoring a fixed ladder.

The sweep (`selection`) scores every rung of the halving ladder, so it resolves the collapse to
one octave of cap and cannot answer between rungs. Here the cap is any integer in
``[min_cap, max_cap]`` and only the probed candidates are scored:

1. Score both ends, ``max_cap`` first. They bracket the search, ``lo = min_cap`` (the
   collapsed side) and ``hi = max_cap`` (the stable side).
2. Up to ``max_iterations`` times, and only while a cap lies strictly inside the bracket:
   score the geometric midpoint ``m = round(sqrt(lo * hi))``, then keep the half whose two
   ends differ more in log score, ``|ln S(lo) - ln S(m)|`` against ``|ln S(m) - ln S(hi)|``.
   On a tie the wide half is kept, which moves the answer wider.
3. The final ``hi`` is the boundary: the narrowest probe on the stable side of the largest
   change found. The answer is ``safety_offset`` halving rungs above it,
   ``min(hi * 2**safety_offset, max_cap)``, the margin the paper's rule carries (see
   `selection`).

Like the paper's split this needs no threshold. Comparing in log makes it scale-free and
catches a collapse either way: a narrow network's score can blow up (Dataset804, cap 1:
1.5e6 against a plateau of 2e4 to 9e4) or vanish (the same case, another seed: 7.5). A score
that is not finite or not positive counts as collapsed, infinitely far from every finite
score and at no distance from another such score.

What it assumes is one collapse, larger in log than any step of the plateau. Where the score
does not collapse anywhere in the range, the search follows the plateau's noise, and so does
the paper's split.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Probe:
    """One scored candidate, and the bracket the search held after it."""

    cap: int
    score: float
    #: ``"upper"`` and ``"lower"`` for the two ends, ``"midpoint"`` for a bisection step.
    role: str
    lo: int
    hi: int
    #: For a midpoint: ``|ln S(lo) - ln S(m)|`` and ``|ln S(m) - ln S(hi)|`` over the bracket it split.
    narrow_change: float | None = None
    wide_change: float | None = None
    #: For a midpoint: ``"narrow"`` or ``"wide"``, the half kept.
    kept: str | None = None


@dataclass(frozen=True)
class Bisection:
    probes: list[Probe]
    min_cap: int
    max_cap: int
    max_iterations: int
    safety_offset: int

    @property
    def lo(self) -> int:
        return self.probes[-1].lo

    @property
    def boundary(self) -> int:
        """The narrowest probe on the stable side: the final ``hi``."""
        return self.probes[-1].hi

    @property
    def chosen(self) -> int:
        return answer(self.boundary, self.safety_offset, self.max_cap)

    @property
    def converged(self) -> bool:
        """Whether no cap was left inside the bracket, as opposed to the budget running out."""
        return self.boundary - self.lo <= 1

    @property
    def scores(self) -> dict[int, float]:
        return {probe.cap: probe.score for probe in self.probes}


def log_change(a: float, b: float) -> float:
    """``|ln a - ln b|``; a non-finite or non-positive score is infinitely far from a finite one."""
    a_ok, b_ok = math.isfinite(a) and a > 0, math.isfinite(b) and b > 0
    if a_ok and b_ok:
        return abs(math.log(a) - math.log(b))
    return 0.0 if a_ok == b_ok else math.inf


def midpoint(lo: int, hi: int) -> int:
    """The geometric midpoint of ``(lo, hi)``, rounded to a cap strictly inside it."""
    return min(max(round(math.sqrt(lo * hi)), lo + 1), hi - 1)


def keeps_narrow(score_lo: float, score_mid: float, score_hi: float) -> bool:
    """Whether the larger log change of the split bracket lies in its narrow half."""
    return log_change(score_lo, score_mid) > log_change(score_mid, score_hi)


def answer(boundary: int, safety_offset: int, max_cap: int) -> int:
    """``safety_offset`` halving rungs above ``boundary``, within the range searched."""
    return min(boundary * 2**safety_offset, max_cap)


def bisect(score: Callable[[int], float], min_cap: int, max_cap: int, max_iterations: int, safety_offset: int) -> Bisection:
    """Bisect ``[min_cap, max_cap]`` for the collapse, calling ``score(cap)`` once per probed cap."""
    if not 1 <= min_cap < max_cap:
        raise ValueError(f"the caps searched must satisfy 1 <= min_cap < max_cap, got {min_cap} and {max_cap}")
    lo, hi = min_cap, max_cap
    scores = {hi: score(hi)}
    probes = [Probe(cap=hi, score=scores[hi], role="upper", lo=lo, hi=hi)]
    scores[lo] = score(lo)
    probes.append(Probe(cap=lo, score=scores[lo], role="lower", lo=lo, hi=hi))
    for _ in range(max_iterations):
        if hi - lo <= 1:
            break
        m = midpoint(lo, hi)
        scores[m] = score(m)
        narrow, wide = log_change(scores[lo], scores[m]), log_change(scores[m], scores[hi])
        kept = "narrow" if narrow > wide else "wide"
        lo, hi = (lo, m) if kept == "narrow" else (m, hi)
        probes.append(Probe(cap=m, score=scores[m], role="midpoint", lo=lo, hi=hi, narrow_change=narrow, wide_change=wide, kept=kept))
    return Bisection(probes=probes, min_cap=min_cap, max_cap=max_cap, max_iterations=max_iterations, safety_offset=safety_offset)


def first_divergence(bisection: Bisection, scores: Mapping[int, float]) -> int | None:
    """The first midpoint (1-based) at which other ``scores`` of the same probes keep the other half.

    None means every step agrees, so a bisection on those scores probes the same caps and
    reaches the same answer. Used to compare the raw-only and the augmented-only scores of an
    augmented derivation without scoring anything again.
    """
    lo, hi = bisection.min_cap, bisection.max_cap
    for step, probe in enumerate((p for p in bisection.probes if p.role == "midpoint"), start=1):
        kept = "narrow" if keeps_narrow(scores[lo], scores[probe.cap], scores[hi]) else "wide"
        if kept != probe.kept:
            return step
        lo, hi = probe.lo, probe.hi
    return None


def report(bisection: Bisection, params: Mapping[int, int], name: Callable[[int], str]) -> str:
    """The probes in the order they were scored, the bracket after each, and the answer."""
    lines = [f"{'#':>2} {'candidate':<32} {'params':>12} {'S':>12} {'role':<8} {'|dlnS| narrow/wide':>18}  {'kept':<6} bracket after"]
    for i, probe in enumerate(bisection.probes, start=1):
        changes = f"{probe.narrow_change:8.3f}/{probe.wide_change:<8.3f}" if probe.narrow_change is not None else ""
        lines.append(
            f"{i:>2} {name(probe.cap):<32} {params[probe.cap]:>12,} {probe.score:12.5g} {probe.role:<8} {changes:>18}  "
            f"{probe.kept or '':<6} ({probe.lo}, {probe.hi}]"
        )
    state = "converged" if bisection.converged else f"budget of {bisection.max_iterations} midpoints used up"
    lines.append(
        f"boundary: cap {bisection.boundary} ({state}); chosen: cap {bisection.chosen}, "
        f"{bisection.safety_offset} rung(s) above, {name(bisection.chosen)}"
    )
    return "\n".join(lines)
