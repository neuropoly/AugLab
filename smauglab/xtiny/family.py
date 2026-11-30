"""The XTinyU-Net candidate family (Sec. 2.1, Eq. 1 of the paper).

A candidate is the base nnU-Net configuration with every stage capped at ``c`` channels,
``C_l(c) = min(C_l, c)``. The caps start at the width of the last stage and halve (integer
division) down to 1: a 2D nnU-Net plan, whose last stage has 512 channels, gives the
paper's ten candidates, and a 3D plan at 320 gives nine (320 ... 5, 2, 1). Depth, kernels,
strides, blocks per stage, patch and batch size stay those of the base, so the widest
candidate is the base network itself.

Candidates are written into the plans as ``<base>_xtiny<c>``, inheriting from the base and
overriding only ``architecture``, so nnU-Net trains and predicts them like any other
configuration.
"""

from __future__ import annotations

import copy
import re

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


def caps(widest: int) -> list[int]:
    """The width caps, widest first: ``widest, widest // 2, ...`` down to 1."""
    out = []
    while widest >= 1:
        out.append(widest)
        widest //= 2
    return out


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
    architecture["arch_kwargs"]["features_per_stage"] = [min(width, cap) for width in widths]
    return architecture


def add_candidates(plans: dict, configuration: str) -> list[str]:
    """Write every candidate of ``configuration`` into ``plans``; return their names, widest first.

    An existing entry of the same name is replaced. Entries with other caps, such as
    leftovers of a different search, are left alone and are not candidates of this one.
    """
    widest = resolve(plans, configuration)["architecture"]["arch_kwargs"]["features_per_stage"][-1]
    names = []
    for cap in caps(widest):
        name = candidate_name(configuration, cap)
        plans["configurations"][name] = {"inherits_from": configuration, "architecture": capped_architecture(plans, configuration, cap)}
        names.append(name)
    return names


def narrowed(plans: dict, configuration: str, cap: int) -> dict:
    """A copy of ``plans`` in which ``configuration`` itself is narrowed to cap ``cap``.

    Training it keeps the configuration's name, and so its output folder. nnU-Net copies these
    plans into the run folder, which is how inference rebuilds the narrowed network.
    """
    out = copy.deepcopy(plans)
    out["configurations"][configuration]["architecture"] = capped_architecture(plans, configuration, cap)
    return out
