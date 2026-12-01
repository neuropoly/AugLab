"""Where a derivation is kept, so every training of a setup narrows to the same network.

A derivation depends on the XTinyU-Net config, on the base configuration as the plans
resolve it (architecture, patch, spacing, normalization, ...), on the dataset's training
cases and, when it scores augmented inputs, on the augmentation config. Its record is kept
beside the plans:

    $nnUNet_preprocessed/<dataset>/xtiny/<plans>__<configuration>__<key>.json

with ``key`` the first 8 hex digits of ``config_hash({"xtiny": <config file>, "base": <resolved
base configuration>})``, plus ``"augmentation": <augmentation config>`` when the config sets
``augmented_draws``. A derivation on raw inputs alone is thus shared by every augmentation
config. The first record written there is final. A run that finds it
reads it instead of scoring, and runs that start together and all score (DDP ranks, folds
launched at once) all train with the one written first. Without that, two runs that scored
separately could narrow to different caps where GPU float noise moves a close split.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import uuid
from pathlib import Path

import numpy as np
import torch

from smauglab.config import config_hash
from smauglab.xtiny.config import XTinyConfig
from smauglab.xtiny.family import resolve


def record_key(config: XTinyConfig, plans: dict, configuration: str, augmentation: dict | None = None) -> str:
    """``augmentation`` is the augmentation config's payload; it counts only when the config scores augmented inputs."""
    identity = {"xtiny": config.payload, "base": resolve(plans, configuration)}
    if config.augmented_draws:
        if augmentation is None:
            raise ValueError("an XTinyU-Net config with augmented_draws needs the augmentation config it draws from")
        identity["augmentation"] = augmentation
    return config_hash(identity)[:8]


def record_path(
    preprocessed_root: str | Path, plans: dict, configuration: str, config: XTinyConfig, augmentation: dict | None = None
) -> Path:
    key = record_key(config, plans, configuration, augmentation)
    return Path(preprocessed_root) / plans["dataset_name"] / "xtiny" / f"{plans['plans_name']}__{configuration}__{key}.json"


def read_record(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def write_once(path: str | Path, record: dict) -> dict:
    """Write ``record`` to ``path`` unless a record is already there; return the one on disk.

    The file appears whole or not at all (written aside, then hard-linked into place), so a
    concurrent reader never sees half a record, and of two concurrent writers the first wins.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A plain open, not tempfile, so the record gets the umask's permissions rather than 0600.
    scratch = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    scratch.write_text(json.dumps(record, indent=4) + "\n")
    try:
        os.link(scratch, path)
    except FileExistsError:
        pass
    finally:
        scratch.unlink()
    return read_record(path)


@contextlib.contextmanager
def preserved_rng():
    """Restore the ``random``, ``numpy`` and ``torch`` generators on exit.

    Scoring reseeds all three. Inside a trainer that would hand every training the same
    initial weights and augmentation draws on the run that scores, and not on the runs that
    read the record, so the derivation must leave the generators as it found them.
    """
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
