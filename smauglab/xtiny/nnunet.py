"""Scoring XTinyU-Net candidates on an nnU-Net dataset.

Per candidate, in the order the authors' release does it, so the same seed gives the same
weights and the same cases:

1. seed ``random``, ``numpy`` and ``torch``;
2. build the candidate the way training would, through the trainer: construct it as
   ``get_trainer_from_args`` does, from the plans in memory, then ``initialize()``, with deep
   supervision off. Weight initialization, and ``torch.compile`` unless ``nnUNet_compile``
   says otherwise, are the trainer's own;
3. shuffle the ``imagesTr`` cases with ``random`` and keep the first K;
4. score each kept case with `sensitivity.input_sensitivity`, in the network's default
   train mode, and average the finite scores.

Step 4 averages the per-case norms, as the release does. The arXiv text (v2) writes the
score as their root mean square, ``sqrt(mean ||G_k||^2)``. A case whose score is not
finite is left out of the mean.

Every candidate inherits all preprocessing from the base configuration, so each case is
preprocessed once and its network input is reused by the other candidates. That keeps
K inputs in memory; with ``num_samples=None`` (every case) on a large 3D dataset, that can
be several GB.

`derive_or_read` is the one entry point, for `smauglab_xtiny derive` and for the trainer
alike: it returns the record of this setup if one exists (see `record`) and otherwise
derives and writes it.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.metadata
import inspect
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import nnunetv2
import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as trainer_module  # noqa: N813 -- the module, not the class it is named after
import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, load_json
from nnunetv2.paths import nnUNet_preprocessed, nnUNet_raw
from nnunetv2.run.run_training import get_trainer_from_args
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
from nnunetv2.utilities.utils import create_lists_from_splitted_dataset_folder

import smauglab
from smauglab.xtiny.config import XTINY_ENV, XTinyConfig, load_xtiny_config
from smauglab.xtiny.family import add_candidates, cap_of, narrowed
from smauglab.xtiny.record import preserved_rng, read_record, record_path, write_once
from smauglab.xtiny.selection import report, select
from smauglab.xtiny.sensitivity import input_sensitivity, proxy_input

#: nnU-Net 2.7 hands the trainer a ``continue_training`` flag inside the plans dict
#: (``get_trainer_from_args`` sets it, ``nnUNetTrainer.__init__`` pops it); 2.6 has no such key.
PLANS_CARRY_CONTINUE_TRAINING = "continue_training" in inspect.signature(get_trainer_from_args).parameters


@dataclass(frozen=True)
class CandidateScore:
    config: str
    params: int
    #: Mean of the finite per-case scores; NaN if none was finite.
    jacobian: float
    cases: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextlib.contextmanager
def _scratch_results_folder():
    """Point the trainer's output folder (and log file) at a temporary directory.

    ``nnUNetTrainer.__init__`` derives its output folder from the module-level
    ``nnUNet_results`` it imported, so that is the name to rebind.
    """
    saved = trainer_module.nnUNet_results
    with tempfile.TemporaryDirectory(prefix="smauglab_xtiny_") as scratch:
        trainer_module.nnUNet_results = scratch
        try:
            yield
        finally:
            trainer_module.nnUNet_results = saved


class CandidateScorer:
    """Scores candidates of one base configuration on one dataset.

    ``plans`` must hold the candidates (`family.add_candidates`); ``dataset_json`` is the
    one nnU-Net hands its trainers, from ``$nnUNet_preprocessed``.
    """

    def __init__(self, plans: dict, dataset_json: dict, config: XTinyConfig, device: torch.device):
        if nnUNet_raw is None:
            raise RuntimeError("nnUNet_raw is not set; the scored cases are read from its imagesTr")
        self.plans = plans
        self.trainer_dataset_json = dataset_json
        self.dataset_name = plans["dataset_name"]
        self.trainer_class = recursive_find_python_class(
            join(nnunetv2.__path__[0], "training", "nnUNetTrainer"), config.trainer, "nnunetv2.training.nnUNetTrainer"
        )
        if self.trainer_class is None:
            raise RuntimeError(f"trainer {config.trainer!r} not found in nnunetv2.training.nnUNetTrainer")
        self.num_samples = config.num_samples
        self.seed = config.seed
        self.device = device
        self.dataset_json = load_json(join(nnUNet_raw, self.dataset_name, "dataset.json"))
        self.cases = create_lists_from_splitted_dataset_folder(
            join(nnUNet_raw, self.dataset_name, "imagesTr"),
            self.dataset_json["file_ending"],
        )
        self._inputs: dict[tuple[str, ...], torch.Tensor] = {}

    def _trainer(self, config: str):
        # A copy per trainer: on 2.7 the trainer pops a key from the dict it is given.
        plans = dict(self.plans, continue_training=False) if PLANS_CARRY_CONTINUE_TRAINING else dict(self.plans)
        with _scratch_results_folder():
            trainer = self.trainer_class(
                plans=plans, configuration=config, fold=0, dataset_json=self.trainer_dataset_json, device=self.device
            )
            trainer.enable_deep_supervision = False
            trainer.initialize()
        return trainer

    def _input(self, files: list[str], trainer) -> torch.Tensor:
        key = tuple(files)
        if key not in self._inputs:
            preprocessor = trainer.configuration_manager.preprocessor_class(verbose=False)
            data, _, _ = preprocessor.run_case(files, None, trainer.plans_manager, trainer.configuration_manager, self.dataset_json)
            case = torch.from_numpy(data).to(dtype=torch.float32)
            self._inputs[key] = proxy_input(case, trainer.configuration_manager.patch_size).contiguous()
        return self._inputs[key]

    def score(self, config: str) -> CandidateScore:
        seed_everything(self.seed)
        trainer = self._trainer(config)
        network = trainer.network
        cases = list(self.cases)
        random.shuffle(cases)
        if self.num_samples is not None:
            cases = cases[: self.num_samples]

        per_case = [input_sensitivity(network, self._input(files, trainer).to(self.device)) for files in cases]
        finite = [value for value in per_case if math.isfinite(value)]
        jacobian = float(np.mean(np.asarray(finite, dtype=np.float64))) if finite else math.nan
        params = sum(parameter.numel() for parameter in network.parameters())

        del trainer, network
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return CandidateScore(config=config, params=params, jacobian=jacobian, cases=len(per_case))


@contextlib.contextmanager
def _unset_env(name: str):
    """Hide ``name`` from the environment, so a scoring trainer cannot start a derivation of its own."""
    saved = os.environ.pop(name, None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ[name] = saved


def derive(config: XTinyConfig, plans: dict, configuration: str, dataset_json: dict, device: torch.device) -> dict:
    """Score every candidate of ``configuration`` and choose one; return the record."""
    plans = copy.deepcopy(plans)
    candidates = add_candidates(plans, configuration)
    scorer = CandidateScorer(plans, dataset_json, config, device)
    scores = []
    for name in candidates:
        score = scorer.score(name)
        scores.append(score)
        print(f"{score.config}: {score.params:,} parameters, S = {score.jacobian:.6g} over {score.cases} cases")
    selection = select([s.config for s in scores], [s.params for s in scores], [s.jacobian for s in scores])
    print(report(selection))
    return {
        "xtiny_config": config.payload,
        "xtiny_config_hash": config.hash,
        "dataset": plans["dataset_name"],
        "plans": plans["plans_name"],
        "configuration": configuration,
        "candidates": [asdict(score) for score in scores],
        "objective": {selection.configs[k]: value for k, value in selection.objective.items()},
        "chosen": selection.chosen,
        "chosen_cap": cap_of(selection.chosen, configuration),
        "features_per_stage": plans["configurations"][selection.chosen]["architecture"]["arch_kwargs"]["features_per_stage"],
        "provenance": {
            "smauglab": smauglab.__version__,
            "nnunetv2": importlib.metadata.version("nnunetv2"),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "nnUNet_compile": os.environ.get("nnUNet_compile"),  # noqa: SIM112 -- nnU-Net's own variable name
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }


def derive_or_read(
    config: XTinyConfig, plans: dict, configuration: str, dataset_json: dict, device: torch.device
) -> tuple[dict, Path, bool]:
    """The record of this setup, derived first if there is none; also its path, and whether it was derived now.

    Deriving leaves the ``random``, ``numpy`` and ``torch`` generators as it found them.
    """
    if nnUNet_preprocessed is None:
        raise RuntimeError("nnUNet_preprocessed is not set; XTinyU-Net records are kept there")
    path = record_path(nnUNet_preprocessed, plans, configuration, config)
    if path.is_file():
        return read_record(path), path, False
    with preserved_rng(), _unset_env(XTINY_ENV):
        record = derive(config, plans, configuration, dataset_json, device)
    return write_once(path, record), path, True


def plans_for_training(config_path: str, plans: dict, configuration: str, dataset_json: dict, device: torch.device) -> tuple[dict, Path]:
    """``plans`` with ``configuration`` narrowed as the XTinyU-Net config at ``config_path`` chooses; also the record's path."""
    config = load_xtiny_config(config_path)
    record, path, derived = derive_or_read(config, plans, configuration, dataset_json, device)
    print(
        f"XTinyU-Net ({config_path}): {configuration} narrowed to at most {record['chosen_cap']} channels per stage, "
        f"{record['features_per_stage']}; {'derived and written to' if derived else 'read from'} {path}"
    )
    return narrowed(plans, configuration, record["chosen_cap"]), path
