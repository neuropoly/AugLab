"""Scoring XTinyU-Net candidates on an nnU-Net dataset, and running the search the config names.

Per candidate, in the order the authors' release does it, so the same seed gives the same
weights and the same cases:

1. seed ``random``, ``numpy`` and ``torch``;
2. build the candidate the way training would, through the trainer: construct it as
   ``get_trainer_from_args`` does, from the plans in memory, then ``initialize()``, with deep
   supervision off. Weight initialization is the trainer's own;
3. shuffle the training case identifiers with ``random`` and keep the first K;
4. score each kept case with `sensitivity.input_sensitivity`, in the network's default
   train mode, and average the finite scores.

Step 4 averages the per-case norms, as the release does. The arXiv text (v2) writes the
score as their root mean square, ``sqrt(mean ||G_k||^2)``. A case whose score is not
finite is left out of the mean.

With ``augmented_draws = N`` each kept case also contributes N augmented copies of its
input, drawn from the GPU pipeline of the training's augmentation config (built as
`nnUNetTrainerDAExtGPU` builds it, applied as its ``train_step`` applies it), with the
case's label map. Each draw has its own seed, derived from the config's seed, the case and
the draw, so every candidate sees the same copies. The score is then the mean over raw and
augmented inputs together; the means over the raw and over the augmented inputs alone are
kept next to it. The GPU pipeline is 3D only.

What makes it fast, without changing what is computed:

* **Inputs.** Every candidate inherits all preprocessing from the base configuration, so a
  case's input is the same for all of them and is loaded once. The release preprocesses
  each case again from ``$nnUNet_raw/<dataset>/imagesTr``; here it is read from the
  preprocessed dataset nnU-Net trains from (``$nnUNet_preprocessed/<dataset>/<data
  identifier>``, which ``initialize()`` needs anyway), only the part the input is cut from,
  in a thread pool. Those arrays are what ``run_case`` returns for the raw files. The one
  exception is a plan that normalizes with ``use_mask_for_norm`` and has a label outside the
  nonzero region: preprocessing with labels counts that label inside the mask. The inputs
  stay in memory: with ``num_samples="all"`` on a large 3D dataset, and more so with
  augmented draws, that can be several GB.
* **No torch.compile.** Each network scores K inputs once, so compiling it costs far more
  than it saves. On Dataset804 (3D, K=20, A40) the paper's nine candidates score in 26 s,
  against 121 s compiled and preprocessed from ``imagesTr`` as the release does. Eager and
  compiled scores agree within 5e-4 relative there, inside the 1.4e-3 by which two compiled
  runs on the GPU differ.
* **No cuDNN autotuning.** Every candidate is a network of new shapes, which autotuning
  would tune again for K inputs: on the same data the five candidates of a bisection score
  in 10 s with it off, 22 s with it on (as ``nnUNetv2_train`` sets it). It is off while
  deriving and restored after.
* **Bisection.** ``search.kind = "bisect"`` scores at most ``2 + max_iterations``
  candidates (`smauglab.xtiny.search`), against 9 or 10 for the paper's ladder.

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
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nnunetv2
import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as trainer_module  # noqa: N813 -- the module, not the class it is named after
import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join
from nnunetv2.paths import nnUNet_preprocessed
from nnunetv2.run.run_training import get_trainer_from_args
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from torch import autocast

import smauglab
from smauglab.config import config_hash, load_config
from smauglab.xtiny.config import XTINY_ENV, XTinyConfig, load_xtiny_config
from smauglab.xtiny.family import add_candidates, base_widths, candidate_name, cap_of, capped_widths, ladder, narrowed
from smauglab.xtiny.record import preserved_rng, read_record, record_path, write_once
from smauglab.xtiny.search import bisect, first_divergence
from smauglab.xtiny.search import report as bisection_report
from smauglab.xtiny.selection import report as selection_report
from smauglab.xtiny.selection import select
from smauglab.xtiny.sensitivity import fit_window, input_sensitivity, proxy_window

#: nnU-Net 2.7 hands the trainer a ``continue_training`` flag inside the plans dict
#: (``get_trainer_from_args`` sets it, ``nnUNetTrainer.__init__`` pops it); 2.6 has no such key.
PLANS_CARRY_CONTINUE_TRAINING = "continue_training" in inspect.signature(get_trainer_from_args).parameters

#: Threads that read cases.
LOADER_THREADS = 8


@dataclass(frozen=True)
class CandidateScore:
    config: str
    cap: int
    params: int
    #: Mean of the finite per-input scores, raw and augmented together; NaN if none was finite.
    jacobian: float
    cases: int
    #: Mean over the raw inputs alone; equal to ``jacobian`` without augmented draws.
    jacobian_raw: float
    #: Mean over the augmented inputs alone; None without augmented draws.
    jacobian_augmented: float | None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def finite_mean(values: list[float]) -> float:
    """Mean of the finite values, in float64; NaN if there are none."""
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(np.asarray(finite, dtype=np.float64))) if finite else math.nan


@contextlib.contextmanager
def _environ(**changes: str | None) -> Iterator[None]:
    """Set (or, for None, hide) environment variables, and restore them on exit."""
    saved = {name: os.environ.get(name) for name in changes}
    for name, value in changes.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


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


@contextlib.contextmanager
def _no_cudnn_autotuning() -> Iterator[None]:
    """Turn cuDNN autotuning off, and restore the caller's setting on exit (see the module docstring)."""
    saved = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark = saved


def _open_preprocessed(folder: str) -> tuple[list[str], Callable[[str], tuple]]:
    """The sorted case identifiers of a preprocessed folder, and a loader of ``(data, seg)`` by identifier.

    The arrays are memory-mapped or chunked where the format allows, so slicing reads only that part.
    """
    try:
        from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
    except ImportError:  # nnunetv2 < 2.6: one class, whose load_case returns (data, seg, properties)
        from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset

        legacy = nnUNetDataset(folder)
        return sorted(legacy.keys()), lambda identifier: legacy.load_case(identifier)[:2]
    dataset = infer_dataset_class(folder)(folder)
    return list(dataset.identifiers), lambda identifier: dataset.load_case(identifier)[:2]


def augmented_copies(
    pipeline: Callable, x: torch.Tensor, y: torch.Tensor, draws: int, key: tuple[int, ...], device: torch.device
) -> list[torch.Tensor]:
    """``draws`` augmented copies of input ``x`` (label map ``y``), as `train_step` applies ``pipeline``.

    Draw ``j`` is seeded from ``(*key, j)``, so a case gets the same copies whenever it is
    loaded. The global generators are left as they were, and ``x`` and ``y`` untouched (the
    transforms write through their input, so they get clones). Under CUDA the pipeline runs
    in autocast, as in training, and the copies come back as float32 on the CPU.
    """
    cuda = device.type == "cuda"
    copies = []
    with torch.random.fork_rng(devices=[device.index if device.index is not None else torch.cuda.current_device()] if cuda else []):
        for draw in range(draws):
            torch.manual_seed(int(np.random.SeedSequence([*key, draw]).generate_state(1)[0]))
            data, target = x.clone().to(device), y.clone().to(device)
            with autocast(device.type, enabled=True) if cuda else contextlib.nullcontext():
                data, _ = pipeline(data, target)
            copies.append(data.detach().float().cpu().contiguous())
    return copies


class CaseSource:
    """The training cases of a dataset, as the network inputs (and label maps) the scorer needs.

    They are read from the preprocessed folder of the base configuration, the one its
    trainers train from. ``identifiers`` are sorted, as nnU-Net lists them in ``imagesTr`` and
    in that folder alike, so a seeded shuffle picks the same cases the release picks.
    """

    def __init__(self, plans: dict, configuration: str, with_labels: bool):
        if nnUNet_preprocessed is None:
            raise RuntimeError("nnUNet_preprocessed is not set; the scored cases are read from it")
        configuration_manager = PlansManager(plans).get_configuration(configuration)
        self.folder = join(nnUNet_preprocessed, plans["dataset_name"], configuration_manager.data_identifier)
        if not os.path.isdir(self.folder):
            raise RuntimeError(f"{self.folder} does not exist: preprocess the dataset for {configuration} first")
        self.patch_size = list(configuration_manager.patch_size)
        self.with_labels = with_labels
        self.identifiers, self._load_case = _open_preprocessed(self.folder)

    def load(self, identifier: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``(1, C, *patch)`` float32 input, and with labels its ``(1, 1, *patch)`` int16 label map.

        Only the window the input is cut from is read. nnU-Net marks background outside the
        nonzero region with -1; it is background here.
        """
        data, seg = self._load_case(identifier)
        window = proxy_window(data.shape, self.patch_size)
        # np.array copies, so the window is read here, in the loader thread, and not later through the map.
        x = fit_window(torch.from_numpy(np.array(data[window], dtype=np.float32)), self.patch_size).contiguous()
        if not self.with_labels:
            return x, None
        y = fit_window(torch.from_numpy(np.array(seg[window], dtype=np.int16)), self.patch_size).clamp_min(0).contiguous()
        return x, y


class CandidateScorer:
    """Scores candidates of one base configuration on one dataset.

    ``dataset_json`` is the one nnU-Net hands its trainers, from ``$nnUNet_preprocessed``.
    ``augmentation`` is the augmentation config's path, needed when the config scores
    augmented inputs.
    """

    def __init__(
        self,
        plans: dict,
        configuration: str,
        dataset_json: dict,
        config: XTinyConfig,
        device: torch.device,
        augmentation: str | None = None,
    ):
        self.plans = copy.deepcopy(plans)
        self.configuration = configuration
        self.trainer_dataset_json = dataset_json
        self.trainer_class = recursive_find_python_class(
            join(nnunetv2.__path__[0], "training", "nnUNetTrainer"), config.trainer, "nnunetv2.training.nnUNetTrainer"
        )
        if self.trainer_class is None:
            raise RuntimeError(f"trainer {config.trainer!r} not found in nnunetv2.training.nnUNetTrainer")
        self.num_samples = config.num_samples
        self.seed = config.seed
        self.draws = config.augmented_draws
        self.device = device
        self.source = CaseSource(self.plans, configuration, with_labels=self.draws > 0)
        self.pipeline = self._pipeline(augmentation) if self.draws else None
        self._position = {identifier: i for i, identifier in enumerate(self.source.identifiers)}
        #: identifier -> its raw input, then its augmented copies, all on the CPU.
        self._inputs: dict[str, list[torch.Tensor]] = {}
        self._channels: tuple[int, int] | None = None

    def _pipeline(self, augmentation: str | None):
        from smauglab.trainers.nnUNetTrainerDAExt import gpu_augmentation

        if len(self.source.patch_size) != 3:
            raise ValueError("augmented inputs need a 3D configuration: the GPU augmentation pipeline is 3D only")
        if augmentation is None:
            raise ValueError("augmented_draws > 0 needs the augmentation config to draw from")
        pipeline = gpu_augmentation(load_config(augmentation))
        if pipeline is None:
            raise ValueError(f"{augmentation} has no GPU section to draw augmented inputs from")
        return pipeline.to(self.device)

    def _trainer(self, config: str):
        # A copy per trainer: on 2.7 the trainer pops a key from the dict it is given.
        plans = dict(self.plans, continue_training=False) if PLANS_CARRY_CONTINUE_TRAINING else dict(self.plans)
        # nnUNet_compile=f: see the module docstring.
        with _scratch_results_folder(), _environ(nnUNet_compile="f"):
            trainer = self.trainer_class(
                plans=plans, configuration=config, fold=0, dataset_json=self.trainer_dataset_json, device=self.device
            )
            trainer.enable_deep_supervision = False
            trainer.initialize()
        if self._channels is None:
            self._channels = (trainer.num_input_channels, trainer.label_manager.num_segmentation_heads)
        return trainer

    def _ensure_loaded(self, identifiers: list[str]) -> None:
        missing = [identifier for identifier in identifiers if identifier not in self._inputs]
        if not missing:
            return
        with ThreadPoolExecutor(max_workers=min(LOADER_THREADS, len(missing))) as pool:
            loaded = list(pool.map(self.source.load, missing))
        for identifier, (x, y) in zip(missing, loaded):
            copies = (
                augmented_copies(self.pipeline, x, y, self.draws, (self.seed, self._position[identifier]), self.device)
                if self.pipeline is not None and y is not None
                else []
            )
            self._inputs[identifier] = [x, *copies]

    def score(self, cap: int) -> CandidateScore:
        config = add_candidates(self.plans, self.configuration, [cap])[0]
        seed_everything(self.seed)
        trainer = self._trainer(config)
        network = trainer.network
        identifiers = list(self.source.identifiers)
        random.shuffle(identifiers)
        if self.num_samples is not None:
            identifiers = identifiers[: self.num_samples]
        self._ensure_loaded(identifiers)

        raw: list[float] = []
        augmented: list[float] = []
        pooled: list[float] = []
        for identifier in identifiers:
            for i, x in enumerate(self._inputs[identifier]):
                value = input_sensitivity(network, x.to(self.device))
                pooled.append(value)
                (augmented if i else raw).append(value)
        params = sum(parameter.numel() for parameter in network.parameters())

        del trainer, network
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return CandidateScore(
            config=config,
            cap=cap,
            params=params,
            jacobian=finite_mean(pooled),
            cases=len(identifiers),
            jacobian_raw=finite_mean(raw),
            jacobian_augmented=finite_mean(augmented) if self.draws else None,
        )

    def count_params(self, cap: int) -> int:
        """Parameters of the candidate at ``cap``, built on the meta device: no memory, no initialization cost."""
        assert self._channels is not None, "score a candidate first"
        name = add_candidates(self.plans, self.configuration, [cap])[0]
        manager = PlansManager(self.plans).get_configuration(name)
        with torch.device("meta"):
            network = self.trainer_class.build_network_architecture(
                manager.network_arch_class_name,
                manager.network_arch_init_kwargs,
                manager.network_arch_init_kwargs_req_import,
                *self._channels,
                False,
            )
        return sum(parameter.numel() for parameter in network.parameters())


def _search(config: XTinyConfig, scorer: CandidateScorer, widths: list[int]) -> tuple[dict, dict[int, CandidateScore]]:
    """Run the config's search; return the search's part of the record, and every candidate scored, by cap."""
    widest = max(widths)
    max_cap = config.max_cap(widest)
    if not 1 <= config.min_cap < max_cap:
        raise ValueError(f"caps {config.min_cap} .. {max_cap} (max_factor {config.max_factor} x {widest}) leave nothing to search")
    scored: dict[int, CandidateScore] = {}

    def score(cap: int) -> CandidateScore:
        result = scorer.score(cap)
        scored[cap] = result
        extra = (
            f" (raw {result.jacobian_raw:.6g}, augmented {result.jacobian_augmented:.6g})" if result.jacobian_augmented is not None else ""
        )
        print(f"{result.config}: {result.params:,} parameters, S = {result.jacobian:.6g} over {result.cases} cases{extra}", flush=True)
        return result

    settings: dict[str, Any] = {"min_cap": config.min_cap, "max_cap": max_cap, "safety_offset": config.safety_offset}
    if config.search == "sweep":
        assert config.split_window is not None
        window = config.split_window
        results = [score(cap) for cap in ladder(widest, config.min_cap, max_cap)]

        def choose(values: list[float]):
            return select([r.config for r in results], [r.params for r in results], values, window, config.safety_offset)

        selection = choose([r.jacobian for r in results])
        print(selection_report(selection))
        part = {
            "kind": "sweep",
            **settings,
            "split_window": window,
            "ladder": [r.cap for r in results],
            "objective": {selection.configs[k]: value for k, value in selection.objective.items()},
            "boundary_cap": cap_of(selection.configs[selection.boundary], scorer.configuration),
            "chosen_cap": cap_of(selection.chosen, scorer.configuration),
        }
        if config.augmented_draws:
            # The caps the raw-only and the augmented-only scores choose from the same ladder.
            part["comparison"] = {
                key: cap_of(choose([getattr(r, f"jacobian_{key}") for r in results]).chosen, scorer.configuration)
                for key in ("raw", "augmented")
            }
            print(f"chosen cap from raw-only / augmented-only scores: {part['comparison']}")
        return part, scored

    assert config.max_iterations is not None
    bisection = bisect(lambda cap: score(cap).jacobian, config.min_cap, max_cap, config.max_iterations, config.safety_offset)
    params = {cap: result.params for cap, result in scored.items()}
    if bisection.chosen not in params:
        params[bisection.chosen] = scorer.count_params(bisection.chosen)
    print(bisection_report(bisection, params, lambda cap: candidate_name(scorer.configuration, cap)))
    part = {
        "kind": "bisect",
        **settings,
        "max_iterations": config.max_iterations,
        "probes": [asdict(probe) for probe in bisection.probes],
        "converged": bisection.converged,
        "boundary_cap": bisection.boundary,
        "chosen_cap": bisection.chosen,
        "chosen_params": params[bisection.chosen],
    }
    if config.augmented_draws:
        # The first bisection step at which the raw-only or the augmented-only scores would keep the
        # other half; None: that search would have probed the same caps and chosen the same answer.
        part["comparison"] = {
            key: first_divergence(bisection, {cap: getattr(r, f"jacobian_{key}") for cap, r in scored.items()})
            for key in ("raw", "augmented")
        }
        print(f"first step where raw-only / augmented-only scores keep the other half (None: never): {part['comparison']}")
    return part, scored


def derive(
    config: XTinyConfig, plans: dict, configuration: str, dataset_json: dict, device: torch.device, augmentation: str | None = None
) -> dict:
    """Run the search the config names on ``configuration``; return the record."""
    widths = base_widths(plans, configuration)
    scorer = CandidateScorer(plans, configuration, dataset_json, config, device, augmentation)
    part, scored = _search(config, scorer, widths)
    chosen_cap = part["chosen_cap"]
    record = {
        "xtiny_config": config.payload,
        "xtiny_config_hash": config.hash,
        "dataset": plans["dataset_name"],
        "plans": plans["plans_name"],
        "configuration": configuration,
        "candidates": [asdict(scored[cap]) for cap in sorted(scored, reverse=True)],
        "search": part,
        "chosen": candidate_name(configuration, chosen_cap),
        "chosen_cap": chosen_cap,
        "boundary_cap": part["boundary_cap"],
        "features_per_stage": capped_widths(widths, chosen_cap),
        "provenance": {
            "smauglab": smauglab.__version__,
            "nnunetv2": importlib.metadata.version("nnunetv2"),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "inputs_from": scorer.source.folder,
            "compiled": False,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }
    if part["kind"] == "sweep":
        # Where #155 kept it, for readers of sweep records.
        record["objective"] = part["objective"]
    if config.augmented_draws:
        assert augmentation is not None
        record["augmentation_config"] = str(augmentation)
        record["augmentation_config_hash"] = config_hash(load_config(augmentation).payload)
    return record


def derive_or_read(
    config: XTinyConfig,
    plans: dict,
    configuration: str,
    dataset_json: dict,
    device: torch.device,
    augmentation: str | None = None,
) -> tuple[dict, Path, bool]:
    """The record of this setup, derived first if there is none; also its path, and whether it was derived now.

    ``augmentation`` (the augmentation config's path) is used only when the config scores
    augmented inputs. Deriving leaves the ``random``, ``numpy`` and ``torch`` generators as it
    found them.
    """
    if nnUNet_preprocessed is None:
        raise RuntimeError("nnUNet_preprocessed is not set; XTinyU-Net records are kept there")
    payload = load_config(augmentation).payload if config.augmented_draws and augmentation is not None else None
    path = record_path(nnUNet_preprocessed, plans, configuration, config, payload)
    if path.is_file():
        return read_record(path), path, False
    # XTINY_ENV hidden, so a scoring trainer cannot start a derivation of its own.
    with preserved_rng(), _environ(**{XTINY_ENV: None}), _no_cudnn_autotuning():
        record = derive(config, plans, configuration, dataset_json, device, augmentation)
    return write_once(path, record), path, True


def plans_for_training(
    config_path: str, plans: dict, configuration: str, dataset_json: dict, device: torch.device, augmentation: str | None = None
) -> tuple[dict, Path]:
    """``plans`` with ``configuration`` narrowed as the XTinyU-Net config at ``config_path`` chooses; also the record's path.

    ``augmentation`` is the training's augmentation config, which augmented inputs are drawn from.
    """
    config = load_xtiny_config(config_path)
    record, path, derived = derive_or_read(config, plans, configuration, dataset_json, device, augmentation)
    print(
        f"XTinyU-Net ({config_path}): {configuration} narrowed to at most {record['chosen_cap']} channels per stage, "
        f"{record['features_per_stage']}; {'derived and written to' if derived else 'read from'} {path}"
    )
    return narrowed(plans, configuration, record["chosen_cap"]), path
