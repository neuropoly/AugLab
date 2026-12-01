"""The XTinyU-Net config: the settings a derivation depends on, in one file.

    {
      "_comment": "...",                    // any key starting with '_' is ignored
      "XTINY": {
        "trainer": "nnUNetTrainer",          // trainer class that builds the candidates
        "num_samples": "all",                // training cases scored per candidate, or "all"
        "seed": 369,                         // seeds weight init, the case sample and the augmented draws
        "caps": {"min": 1, "max_factor": 1}, // caps searched: min .. floor(max_factor * widest stage)
        "search": {"kind": "sweep", "split_window": 2},   // or {"kind": "bisect", "max_iterations": 5}
        "safety_offset": 1,                  // rungs (octaves of cap) above the detected boundary
        "augmented_draws": 0                 // augmented copies scored next to each raw case
      }
    }

Every key is required, so a config states its whole setup and nothing comes from a default
that may change. What the keys do:

* ``caps``: the range of channel caps searched. ``max_factor`` is relative to the widest
  stage of the base configuration, so one config fits a 2D plan at 512 and a 3D plan at 320.
  Above 1 the candidates are wider than the base (see `smauglab.xtiny.family`).
* ``search``: ``sweep`` scores the halving ladder and applies the paper's collapse split, whose
  windows hold at least ``split_window`` steps each (2 as published). ``bisect`` locates the
  collapse with at most ``max_iterations`` midpoint probes after the two ends of the range
  (see `smauglab.xtiny.search`).
* ``safety_offset``: both searches find a boundary candidate, the narrowest one still on the
  stable side. The answer is that many halving rungs above it. The paper's rule returns its
  candidate ``k``, one rung above the boundary ``k + 1``, so the paper setting is 1.
* ``augmented_draws``: 0 scores the preprocessed cases only, as the paper does. N > 0 also
  scores N draws of the augmentation config's GPU pipeline per case, and the score is the
  mean over raw and augmented inputs together.

The shipped `configs/xtiny/xtiny_paper.json` is the setup of the paper, and
`configs/xtiny/xtiny_bisect.json` the bisection over caps up to twice the base width.

Set it for training with `SMAUGLAB_XTINY_JSON`, next to `SMAUGLAB_PARAMS_JSON` for the
augmentations. The config's identity is `smauglab.config.config_hash` of the whole file, as
for augmentation configs.
"""

from __future__ import annotations

import importlib.resources
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from smauglab.config import config_hash

#: Env var naming the XTinyU-Net config a training narrows its network with.
XTINY_ENV = "SMAUGLAB_XTINY_JSON"

SECTION = "XTINY"
KEYS = ("trainer", "num_samples", "seed", "caps", "search", "safety_offset", "augmented_draws")
CAPS_KEYS = ("min", "max_factor")
#: The keys each search kind takes besides ``kind``.
SEARCH_KEYS = {"sweep": ("split_window",), "bisect": ("max_iterations",)}


@dataclass(frozen=True)
class XTinyConfig:
    trainer: str
    #: None scores every training case.
    num_samples: int | None
    seed: int
    min_cap: int
    max_factor: float
    #: ``"sweep"`` or ``"bisect"``.
    search: str
    #: The sweep's minimum window, in steps; None for a bisection.
    split_window: int | None
    #: The bisection's budget of midpoint probes; None for a sweep.
    max_iterations: int | None
    safety_offset: int
    augmented_draws: int
    source: str = ""
    payload: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def hash(self) -> str:
        return config_hash(self.payload)

    def max_cap(self, widest: int) -> int:
        """The widest cap searched, for a base whose widest stage has ``widest`` channels."""
        return math.floor(self.max_factor * widest)


def paper_config_path() -> Path:
    """The shipped config reproducing the paper's setup."""
    from smauglab import configs

    return Path(str(importlib.resources.files(configs))) / "xtiny" / "xtiny_paper.json"


def _is_int(value: object, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def _is_positive_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _unknown(section: dict, allowed: tuple[str, ...], where: str) -> list[str]:
    return [f"unknown key {where}.{key}" for key in section if key not in allowed and not key.startswith("_")]


def _missing(section: dict, required: tuple[str, ...], where: str) -> list[str]:
    return [f"missing key {where}.{key}" for key in required if key not in section]


def _caps_problems(caps: object) -> list[str]:
    where = f"{SECTION}.caps"
    if not isinstance(caps, dict):
        return [f"{where} must be an object with keys {list(CAPS_KEYS)}, got {caps!r}"]
    problems = _unknown(caps, CAPS_KEYS, where) + _missing(caps, CAPS_KEYS, where)
    if "min" in caps and not _is_int(caps["min"], 1):
        problems.append(f"{where}.min must be a positive integer, got {caps['min']!r}")
    factor = caps.get("max_factor")
    if "max_factor" in caps and not _is_positive_number(factor):
        problems.append(f"{where}.max_factor must be a positive number, got {factor!r}")
    return problems


def _search_problems(search: object) -> list[str]:
    where = f"{SECTION}.search"
    kinds = list(SEARCH_KEYS)
    if not isinstance(search, dict):
        return [f"{where} must be an object with a 'kind' in {kinds}, got {search!r}"]
    kind = search.get("kind")
    if kind not in SEARCH_KEYS:
        return [f"{where}.kind must be one of {kinds}, got {kind!r}"]
    keys = SEARCH_KEYS[kind]
    problems = _unknown(search, ("kind", *keys), where) + _missing(search, keys, where)
    for key in keys:
        if key in search and not _is_int(search[key], 1):
            problems.append(f"{where}.{key} must be a positive integer, got {search[key]!r}")
    return problems


def _problems(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        return ["the top level must be a JSON object"]
    problems = [f"unknown top-level key {key!r}" for key in payload if key != SECTION and not key.startswith("_")]
    section = payload.get(SECTION)
    if not isinstance(section, dict):
        return [*problems, f"missing the {SECTION!r} section"]
    problems += _unknown(section, KEYS, SECTION) + _missing(section, KEYS, SECTION)
    trainer, num_samples, seed = (section.get(key) for key in KEYS[:3])
    if "trainer" in section and not (isinstance(trainer, str) and trainer):
        problems.append(f"{SECTION}.trainer must be a trainer class name, got {trainer!r}")
    if "num_samples" in section and num_samples != "all" and not _is_int(num_samples, 1):
        problems.append(f"{SECTION}.num_samples must be a positive integer or 'all', got {num_samples!r}")
    if "seed" in section and type(seed) is not int:
        problems.append(f"{SECTION}.seed must be an integer, got {seed!r}")
    if "caps" in section:
        problems += _caps_problems(section["caps"])
    if "search" in section:
        problems += _search_problems(section["search"])
    for key in ("safety_offset", "augmented_draws"):
        if key in section and not _is_int(section[key], 0):
            problems.append(f"{SECTION}.{key} must be a non-negative integer, got {section[key]!r}")
    return problems


def load_xtiny_config(path: str | Path) -> XTinyConfig:
    """Parse and validate a config, reporting every problem at once."""
    payload = json.loads(Path(path).read_text())
    problems = _problems(payload)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    section = payload[SECTION]
    search = section["search"]
    return XTinyConfig(
        trainer=section["trainer"],
        num_samples=None if section["num_samples"] == "all" else section["num_samples"],
        seed=section["seed"],
        min_cap=section["caps"]["min"],
        max_factor=float(section["caps"]["max_factor"]),
        search=search["kind"],
        split_window=search.get("split_window"),
        max_iterations=search.get("max_iterations"),
        safety_offset=section["safety_offset"],
        augmented_draws=section["augmented_draws"],
        source=str(path),
        payload=payload,
    )
