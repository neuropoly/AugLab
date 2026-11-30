"""The XTinyU-Net config: the settings a derivation depends on, in one file.

    {
      "_comment": "...",                    // any key starting with '_' is ignored
      "XTINY": {
        "trainer": "nnUNetTrainer",          // trainer class that builds the candidates
        "num_samples": "all",                // training cases scored per candidate, or "all"
        "seed": 369                          // seeds weight init and the case sample
      }
    }

Every key is required, so a config states its whole setup and nothing comes from a default
that may change. The method itself (candidate caps, proxy, selection rule) is fixed: see
`smauglab.xtiny`. The shipped `configs/xtiny/xtiny_paper.json` is the setup of the paper.

Set it for training with `SMAUGLAB_XTINY_JSON`, next to `SMAUGLAB_PARAMS_JSON` for the
augmentations. The config's identity is `smauglab.config.config_hash` of the whole file, as
for augmentation configs.
"""

from __future__ import annotations

import importlib.resources
import json
from dataclasses import dataclass, field
from pathlib import Path

from smauglab.config import config_hash

#: Env var naming the XTinyU-Net config a training narrows its network with.
XTINY_ENV = "SMAUGLAB_XTINY_JSON"

SECTION = "XTINY"
KEYS = ("trainer", "num_samples", "seed")


@dataclass(frozen=True)
class XTinyConfig:
    trainer: str
    #: None scores every training case.
    num_samples: int | None
    seed: int
    source: str = ""
    payload: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def hash(self) -> str:
        return config_hash(self.payload)


def paper_config_path() -> Path:
    """The shipped config reproducing the paper's setup."""
    from smauglab import configs

    return Path(str(importlib.resources.files(configs))) / "xtiny" / "xtiny_paper.json"


def _problems(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        return ["the top level must be a JSON object"]
    problems = [f"unknown top-level key {key!r}" for key in payload if key != SECTION and not key.startswith("_")]
    section = payload.get(SECTION)
    if not isinstance(section, dict):
        return [*problems, f"missing the {SECTION!r} section"]
    problems += [f"unknown key {SECTION}.{key}" for key in section if key not in KEYS and not key.startswith("_")]
    problems += [f"missing key {SECTION}.{key}" for key in KEYS if key not in section]
    trainer, num_samples, seed = (section.get(key) for key in KEYS)
    if "trainer" in section and not (isinstance(trainer, str) and trainer):
        problems.append(f"{SECTION}.trainer must be a trainer class name, got {trainer!r}")
    if "num_samples" in section and num_samples != "all" and not (type(num_samples) is int and num_samples >= 1):
        problems.append(f"{SECTION}.num_samples must be a positive integer or 'all', got {num_samples!r}")
    if "seed" in section and type(seed) is not int:
        problems.append(f"{SECTION}.seed must be an integer, got {seed!r}")
    return problems


def load_xtiny_config(path: str | Path) -> XTinyConfig:
    """Parse and validate a config, reporting every problem at once."""
    payload = json.loads(Path(path).read_text())
    problems = _problems(payload)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    section = payload[SECTION]
    return XTinyConfig(
        trainer=section["trainer"],
        num_samples=None if section["num_samples"] == "all" else section["num_samples"],
        seed=section["seed"],
        source=str(path),
        payload=payload,
    )
