"""The XTinyU-Net candidate family (Sec. 2.1, Eq. 1 of the paper), and its extension above the base.

A candidate is the base nnU-Net configuration with every stage capped at ``c`` channels,
``C_l(c) = min(C_l, c)``. The paper's caps start at the widest stage (nnU-Net's last) and halve
(integer division) down to 1: a 2D nnU-Net plan at 512 gives the paper's ten candidates, and
a 3D plan at 320 gives nine (320 ... 5, 2, 1). Depth, kernels, strides, blocks per stage,
patch and batch size stay those of the base, so the candidate at the widest stage's width is
the base network itself.

A cap above the widest stage ``W`` has nothing to cut, so the family is extended there the way
nnU-Net's planner widens a network: it doubles the features from stage to stage and stops at a
maximum, which is where ``W`` comes from. A stage the planner held at ``W`` gets back its
uncapped width, ``u_l = max(C_l, 2 u_{l-1})``, and every other stage keeps ``C_l``. A candidate
is then ``min(u_l, c)``, which is Eq. 1 for every ``c <= W``: a 3D plan
``[32, 64, 128, 256, 320, 320]`` at cap 640 gives ``[32, 64, 128, 256, 512, 640]``.

Candidates are written into the plans as ``<base>_xtiny<c>``, inheriting from the base and
overriding only ``architecture``, so nnU-Net trains and predicts them like any other
configuration.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Sequence

SUFFIX = "_xtiny"


def resolve(plans: dict, configuration: str) -> dict:
    """``configuration`` with its ``inherits_from`` chain applied, child keys over parent keys.

    nnU-Net merges a configuration with its parent by a shallow ``dict.update``, so a child
    that overrides only e.g. ``patch_size`` has no ``architecture`` of its own.
    """
    entry = plans["configurations"][configuration]
    parent = entry.get("inherits_from")
    merged = resolve(plans, parent) if parent is not None else {}
    merged.update({key: value for key, value in entry.items() if key != "inherits_from"})
    return copy.deepcopy(merged)


def base_widths(plans: dict, configuration: str) -> list[int]:
    """``features_per_stage`` of ``configuration`` as the plans resolve it."""
    return list(resolve(plans, configuration)["architecture"]["arch_kwargs"]["features_per_stage"])


def caps(widest: int) -> list[int]:
    """The paper's width caps, widest first: ``widest, widest // 2, ...`` down to 1."""
    out = []
    while widest >= 1:
        out.append(widest)
        widest //= 2
    return out


def ladder(widest: int, min_cap: int, max_cap: int) -> list[int]:
    """The caps a sweep scores, widest first: the paper's halving ladder, extended by doublings.

    ``widest * 2**j`` for ``j >= 1`` as long as it stays within ``max_cap``, then `caps`, all
    cut to ``[min_cap, max_cap]``. With ``min_cap = 1`` and ``max_cap = widest`` it is `caps`.
    """
    above = []
    cap = 2 * widest
    while cap <= max_cap:
        above.append(cap)
        cap *= 2
    return [cap for cap in [*reversed(above), *caps(widest)] if min_cap <= cap <= max_cap]


def uncapped_widths(widths: Sequence[int]) -> list[int]:
    """The widths the stages held at the widest width would have without that maximum."""
    widest = max(widths)
    out: list[int] = []
    for width in widths:
        out.append(max(width, 2 * out[-1]) if out and width == widest else width)
    return out


def capped_widths(widths: Sequence[int], cap: int) -> list[int]:
    """Every stage of ``widths`` capped at ``cap`` channels; above the widest stage, see the module docstring."""
    return [min(width, cap) for width in uncapped_widths(widths)]


def candidate_name(configuration: str, cap: int) -> str:
    return f"{configuration}{SUFFIX}{cap}"


def cap_of(name: str, configuration: str) -> int | None:
    """The cap of candidate ``name`` of base ``configuration``, or None if it is not one."""
    match = re.fullmatch(rf"{re.escape(configuration)}{SUFFIX}(\d+)", name)
    return int(match.group(1)) if match else None


def capped_architecture(plans: dict, configuration: str, cap: int) -> dict:
    """The architecture of ``configuration`` with every stage capped at ``cap`` channels."""
    architecture = resolve(plans, configuration)["architecture"]
    widths = architecture["arch_kwargs"]["features_per_stage"]
    architecture["arch_kwargs"]["features_per_stage"] = capped_widths(widths, cap)
    return architecture


def add_candidates(plans: dict, configuration: str, cap_list: Iterable[int] | None = None) -> list[str]:
    """Write candidates of ``configuration`` into ``plans``; return their names in the order given.

    ``cap_list`` defaults to the paper's halving ladder. An existing entry of the same name is
    replaced. Entries with other caps, such as leftovers of a different search, are left alone.
    """
    if cap_list is None:
        cap_list = caps(max(base_widths(plans, configuration)))
    names = []
    for cap in cap_list:
        name = candidate_name(configuration, cap)
        plans["configurations"][name] = {"inherits_from": configuration, "architecture": capped_architecture(plans, configuration, cap)}
        names.append(name)
    return names


def narrowed(plans: dict, configuration: str, cap: int) -> dict:
    """A copy of ``plans`` in which ``configuration`` itself is capped at ``cap``.

    Training it keeps the configuration's name, and so its output folder. nnU-Net copies these
    plans into the run folder, which is how inference rebuilds the network.
    """
    out = copy.deepcopy(plans)
    out["configurations"][configuration]["architecture"] = capped_architecture(plans, configuration, cap)
    return out
