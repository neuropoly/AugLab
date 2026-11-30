"""Scoring XTinyU-Net candidates on an nnU-Net dataset.

Per candidate, in the order the authors' release does it, so the same seed gives the same
weights and the same cases:

1. seed ``random``, ``numpy`` and ``torch``;
2. build the candidate the way training would, through the trainer: ``get_trainer_from_args``
   then ``initialize()``, with deep supervision off. Weight initialization, and
   ``torch.compile`` unless ``nnUNet_compile`` says otherwise, are the trainer's own;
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
"""

from __future__ import annotations

import contextlib
import math
import random
import tempfile
from dataclasses import dataclass

import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as trainer_module  # noqa: N813 -- the module, not the class it is named after
import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, load_json
from nnunetv2.paths import nnUNet_raw
from nnunetv2.run.run_training import get_trainer_from_args
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
from nnunetv2.utilities.utils import create_lists_from_splitted_dataset_folder

from smauglab.xtiny.sensitivity import input_sensitivity, proxy_input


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
    """Scores candidates of one base configuration on one dataset."""

    def __init__(
        self,
        dataset: str,
        plans_identifier: str = "nnUNetPlans",
        trainer_name: str = "nnUNetTrainer",
        num_samples: int | None = None,
        seed: int = 369,
        device: torch.device | None = None,
    ):
        if nnUNet_raw is None:
            raise RuntimeError("nnUNet_raw is not set; the scored cases are read from its imagesTr")
        self.dataset_name = maybe_convert_to_dataset_name(dataset)
        self.plans_identifier = plans_identifier
        self.trainer_name = trainer_name
        self.num_samples = num_samples
        self.seed = seed
        self.device = device if device is not None else torch.device("cuda")
        self.dataset_json = load_json(join(nnUNet_raw, self.dataset_name, "dataset.json"))
        self.cases = create_lists_from_splitted_dataset_folder(
            join(nnUNet_raw, self.dataset_name, "imagesTr"),
            self.dataset_json["file_ending"],
        )
        self._inputs: dict[tuple[str, ...], torch.Tensor] = {}

    def _trainer(self, config: str):
        with _scratch_results_folder():
            trainer = get_trainer_from_args(self.dataset_name, config, 0, self.trainer_name, self.plans_identifier, device=self.device)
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
