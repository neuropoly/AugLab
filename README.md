[![paper](https://img.shields.io/badge/Paper-miccai2026-orange)](https://papers.miccai.org/miccai-2026/paper/1360_paper.pdf)
[![PyPI](https://img.shields.io/pypi/v/smauglab)](https://pypi.org/project/smauglab/)
[![Python Versions](https://img.shields.io/pypi/pyversions/smauglab)](https://pypi.org/project/smauglab/)
[![tests](https://github.com/neuropoly/SmaugLab/actions/workflows/tests.yml/badge.svg)](https://github.com/neuropoly/SmaugLab/actions/workflows/tests.yml)
[![lint](https://github.com/neuropoly/SmaugLab/actions/workflows/lint.yml/badge.svg)](https://github.com/neuropoly/SmaugLab/actions/workflows/lint.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

<h1 align="center">
<img src="smauglab_logo.png" width="500">
</h1>

This repository investigates the influence of different data augmentation strategies on MRI training performance.

## Citation

If you use SmaugLab, please make sure to cite the following paper:

```
@InProceedings{moliniermoller_MICCAI2026_SmaugLab,
        author = { Molinier, Nathan AND Möller, Hendrik AND Dagonneau, Thomas AND Curto-Vilalta, Anna AND Graf, Robert AND Atad, Matan AND Rueckert, Daniel AND Kirschke, Jan S. AND Cohen-Adad, Julien},
        title = { { One Sequence to Segment Them All: Efficient Data Augmentation for CT and MRI Cross-Domain 3D Spine Segmentation } },
        booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
        year = {2026},
        publisher = {Springer Nature Switzerland},
        volume = {LNCS 16881},
        month = {September},
        page = {pending}
}
```

## What is available ?

This repository contains:
- A nnUNet [trainer](https://github.com/neuropoly/SmaugLab/blob/bed6c1b5cf8ec3dbe6165daca507bf431cad65e5/smauglab/trainers/nnUNetTrainerDAExt.py) with extensive data augmentations
- A basic Monai segmentation [script](https://github.com/neuropoly/SmaugLab/blob/bed6c1b5cf8ec3dbe6165daca507bf431cad65e5/scripts/train_monai.py) incorporating data augmentations
- A [script](https://github.com/neuropoly/SmaugLab/blob/bed6c1b5cf8ec3dbe6165daca507bf431cad65e5/scripts/generate_augmentations.py) generating augmentations from input images and segmentations
- `smauglab_xtiny`, which derives a narrower nnU-Net configuration for a dataset with XTinyU-Net (see [below](#narrow-the-network-first-xtinyu-net))

## How to install ?

1. Open a `bash` terminal in the directory where you want to work.

2. Create and activate a virtual environment using python >=3.10 (highly recommended):
   - venv
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
   - conda env
   ```
   conda create -n myenv python=3.10
   conda activate myenv
   ```

3. Clone this repository:
   - Git clone
   ```bash
   git clone git@github.com:neuropoly/SmaugLab.git
   cd SmaugLab
   ```

4. Install SmaugLab using one of the following commands:
   > **Note:** If you pull a new version from GitHub, make sure to rerun this command with the flag `--upgrade`
   - nnunetv2 only usage (tested with nnunetv2==2.6.2)
   ```bash
   python3 -m pip install -e . nnunetv2==2.6.2
   ```
   - full usage (with Monai and other dependencies)
   ```bash
   python3 -m pip install -e .[all]
   ```

5. Install PyTorch following the instructions on their [website](https://pytorch.org/). Be sure to add the `--upgrade` flag to your installation command to replace any existing PyTorch installation.
   Example:
```bash
python3 -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118 --upgrade
```

## Run nnunet training with SmaugLab trainer

To use the SmaugLab trainer with nnUNet, first add the trainer to your nnUNet installation by running:
```bash
smauglab_add_nnunettrainer --trainer nnUNetTrainerDAExt
```

Then, when you run nnUNet training as usual, specifying the SmaugLab trainer, for example:
```bash
nnUNetv2_train 100 3d_fullres 0 -tr nnUNetTrainerDAExtGPU -p nnUNetPlans
```

You can also specify your data augmentation parameters by providing a JSON file using the environment variable `SMAUGLAB_PARAMS_GPU_JSON`:
> **Note:** By default [smauglab/configs/transform_params_gpu.json](https://github.com/neuropoly/SmaugLab/blob/main/smauglab/configs/transform_params_gpu.json) is used if no file is specified.
```bash
SMAUGLAB_PARAMS_GPU_JSON=/path/to/your/params.json nnUNetv2_train 100 3d_fullres 0 -tr nnUNetTrainerDAExtGPU -p nnUNetPlans
```

> ⚠️ **Warning** : To avoid any paths issues, please specify an absolute path to your JSON file.

### Mixed-precision gradient scale

The trainer floors the AMP gradient scale at `1.0`. `torch`'s `GradScaler` halves the scale on every
step with a non-finite gradient and only doubles it back after 2000 *consecutive* clean steps, with no
floor underneath, so a bad-batch rate above 1-in-2000 drives it to exactly `0.0` -- at which point every
gradient becomes `NaN`, clean batches included, and the run cannot recover while still logging epochs.
Below `1.0` the scaler can only shrink gradients, so the floor costs nothing.

`SMAUGLAB_MIN_GRAD_SCALE` overrides it, for the one case the default forecloses: gradients that genuinely
overflow fp16 at scale 1, where halving is the correct response.

```bash
SMAUGLAB_MIN_GRAD_SCALE=0.25 nnUNetv2_train 100 3d_fullres 0 -tr nnUNetTrainerDAExtGPU -p nnUNetPlans
```

A value at or below zero is rejected, since that is the collapse the floor exists to prevent, and a value
below `1.0` warns: a floor deep in the denormals trains on all-zero gradients without ever reporting a
non-finite step. Resets are written to the training log and counted in the epoch summary either way.

### Narrow the network first: XTinyU-Net

`smauglab_xtiny` implements XTinyU-Net ([Kimbowa et al., MICCAI 2026](https://arxiv.org/abs/2605.09639)). It
narrows an nnU-Net configuration as far as the dataset allows, and it decides this at initialization without
training a single candidate. It needs a dataset preprocessed for the base configuration.

Its settings live in an XTinyU-Net config, which you pass to the trainer next to the augmentation config.
[smauglab/configs/xtiny/xtiny_paper.json](smauglab/configs/xtiny/xtiny_paper.json) is the paper's setup:

```json
{
  "XTINY": {
    "trainer": "nnUNetTrainer", "num_samples": "all", "seed": 369,
    "caps": {"min": 1, "max_factor": 1},
    "search": {"kind": "sweep", "split_window": 2},
    "safety_offset": 1,
    "augmented_draws": 0
  }
}
```

```bash
SMAUGLAB_XTINY_JSON=/abs/path/xtiny_paper.json SMAUGLAB_PARAMS_JSON=/abs/path/params.json \
    nnUNetv2_train 804 3d_fullres 0 -p nnUNetPlans -tr nnUNetTrainerDAExtGPU
```

The trainer narrows `3d_fullres` before nnU-Net builds anything, so the run keeps the configuration's name.
The plans nnU-Net saves into the run folder carry the narrowed widths, so `nnUNetv2_predict` needs no extra
setting. The first training of a setup derives the narrowing, which takes under a minute for K=20 in 3D, and
writes a record to `$nnUNet_preprocessed/<dataset>/xtiny/<plans>__<configuration>__<key>.json`. Here `key`
hashes the XTinyU-Net config together with the base configuration as the plans resolve it, and the
augmentation config when augmented inputs are scored. Every later fold, resume and validation reads that record instead of scoring
again, so all of them train the same network. Each run folder gets a copy as `xtiny_used_for_training.json`,
next to `transform_params_used_for_training.json`. Keep `SMAUGLAB_XTINY_JSON` set when you continue a training
or run `--val`. Without it, the trainer builds the full network and the checkpoint will not load.

To derive ahead of training, and to see the scores:

```bash
smauglab_xtiny derive -d 804 -c 3d_fullres -p nnUNetPlans --config /abs/path/xtiny_paper.json
```

This writes the same record, or reports the existing one. It also writes the scored candidates into the plans
file as `<configuration>_xtiny<c>`, so you can also train the chosen one by name:
`nnUNetv2_train 804 3d_fullres_xtiny10 0 ...`.

The paper's derivation runs three steps:

1. **Candidates.** Every stage is capped at `c` channels, with `c` running from the width of the widest
   stage, halved, down to 1. A 2D plan at 512 gives the paper's 10 candidates, and a 3D plan at 320 gives 9.
   Nothing else changes.
2. **Sensitivity.** It builds each candidate through the config's `trainer`, always from the config's `seed`.
   It then takes `||grad_x sum M(x)||_2` on each of the K training cases (`num_samples`, or every case for
   `"all"`) and averages it over the cases. A 2D configuration sees the middle slice of each case, and a 3D
   one sees the centre patch.
3. **Collapse split.** It min-max normalizes the scores. With the candidates ordered widest first, it picks
   the split `k` that maximizes the mean absolute step after it minus the mean absolute step up to it. The
   answer is candidate `k`, one rung above the boundary candidate `k + 1` that closes the stable side.

Where the arXiv text (v2) and the authors' code disagree, this follows the code, since the code produced the
published numbers. The score is the mean of the per-case norms, not their RMS. The split windows are means
over `k = 1 .. N-4`, not sums over `k = 2 .. N-1`. The paper and its code are 2D only, so the centre patch for
3D configurations is the one extension. The paper itself derived and trained 2D configurations with nnU-Net's
default trainer and augmentation.

The other keys of the config change the search:

| key | paper | what it does |
| --- | --- | --- |
| `caps.min`, `caps.max_factor` | `1`, `1` | the caps searched, from `min` to `max_factor` times the widest stage. Above 1, the stages nnU-Net held at its maximum width keep doubling up to the cap: a 3D plan `[32, 64, 128, 256, 320, 320]` at cap 640 becomes `[32, 64, 128, 256, 512, 640]`. The sweep's ladder then starts at the largest doubling of the base width that fits. |
| `search` | `{"kind": "sweep", "split_window": 2}` | the sweep scores the whole ladder. `split_window` is the fewest steps on each side of the split: 2 as published, which can never return the base network or the three narrowest candidates; 1 reaches `k = 0 .. N-3`. `{"kind": "bisect", "max_iterations": 5}` instead finds the collapse by bisection, below. |
| `safety_offset` | `1` | the answer is this many halving rungs (doublings of the cap) above the boundary. 0 returns the boundary itself. |
| `augmented_draws` | `0` | N > 0 scores N augmented copies of every case next to the raw one, drawn from the training's augmentation config (`SMAUGLAB_PARAMS_JSON`, or `--params` for `derive`) as `train_step` applies it, and averages over raw and augmented inputs together. 3D configurations only. The record also keeps the raw-only and augmented-only scores, and says where they alone would have decided differently. |

**Bisection.** [smauglab/configs/xtiny/xtiny_bisect.json](smauglab/configs/xtiny/xtiny_bisect.json) searches
every integer cap from 1 to twice the base width instead of the halving ladder. It scores both ends, then
probes the geometric midpoint of the bracket at most `max_iterations` times, keeping the half whose ends differ
more in log score. A score that is not finite or not positive counts as collapsed. The boundary is the
narrowest probe on the stable side, and the answer is `safety_offset` rungs above it. With 5 iterations it
scores at most 7 candidates and pins the boundary to about a third of an octave over caps 1 to 640, where the
3D ladder scores 9 and resolves one octave.

Worth knowing before you use it:

- Scoring is fast. The inputs are read from the preprocessed dataset, only the patch each needs, instead of
  preprocessing every case again. The candidates are neither compiled nor cuDNN-autotuned, since each network
  sees only K inputs. On Dataset804 (3D, K=20, one A40), the paper's 9 candidates score in 26 s against 121 s
  before, and a 5-iteration bisection in 15 s, or 35 s with 2 augmented draws per case. Eager scores match
  compiled ones within 5e-4 relative, less than two compiled runs differ from each other (1.4e-3).
- On the 3D datasets we measured, the score stays within about 4x from cap 320 down to cap 2-4 and collapses
  only at cap 1. Any rule that follows the collapse then lands far narrower than the trained accuracy would
  suggest, and the paper's own split lands at `xtiny10` only because its window cannot go further.

## Run Monai training with SmaugLab augmentations

> To use SmaugLab augmentations in a MONAI training pipeline, refer to the example [training script](https://github.com/neuropoly/SmaugLab/blob/main/scripts/train_monai.py). Key implementation lines required for proper integration are marked with a 🐞 emoji in the comments.

SmaugLab's augmentations reach a MONAI pipeline *as* the GPU pipeline: MONAI loads the data and does the
deterministic preprocessing, then `AugTransformsGPU(...).to(device)` augments each collated batch on device
inside the training loop. Every augmentation in the GPU column of [Available augmentations](#available-augmentations)
is therefore available here. There is no MONAI-native backend, and none is planned: the CPU column is
batchgeneratorsv2 transforms for the nnU-Net dataloader, not MONAI `MapTransform`s.

To run the Monai training script directly, you need to provide a config JSON (`config.json`) file with paths to the images and labels (ground truth) for TRAINING, VALIDATION and TESTING sets like this:
```json
{
   "TYPE": "LABEL",
   "TRAINING": [
      {
         "IMAGE": "/path/to/image1.nii.gz",
         "LABEL": "/path/to/label1.nii.gz"
      },
      {
         "IMAGE": "/path/to/image2.nii.gz",
         "LABEL": "/path/to/label2.nii.gz"
      }
   ],
   "VALIDATION": [
      {
         "IMAGE": "/path/to/image3.nii.gz",
         "LABEL": "/path/to/label3.nii.gz"
      },
      {
         "IMAGE": "/path/to/image4.nii.gz",
         "LABEL": "/path/to/label4.nii.gz"
      }
   ],
   "TESTING": [
      {
         "IMAGE": "/path/to/image5.nii.gz",
         "LABEL": "/path/to/label5.nii.gz"
      },
   ]
}
```

Then run the training script with the following command, specifying the path to your config JSON file and the path to your data augmentation parameters JSON file (if you want to use custom parameters, otherwise the default [transform_params_gpu.json](https://github.com/neuropoly/SmaugLab/blob/main/smauglab/configs/transform_params_gpu.json) is used):
```bash
python scripts/train_monai.py --config <your_path>/config.json --transforms <your_path>/transform_params_gpu.json
```

Additional parameters can be specified—see `python scripts/train_monai.py -h` for details. If anything is unclear, feel free to open an issue.

## Contributing

Development setup, the test suite, and the release process are documented in
[CONTRIBUTING.md](CONTRIBUTING.md). The short version:

```bash
pip install -e ".[dev]"
pre-commit install
pytest
```

Pull requests are gated on Ruff (lint + format) and the test suite across
Python 3.10–3.12.

## How to use my data ?

Scripts developped in this repository use JSON files to specify image and segmentation paths: see this [example](https://github.com/neuropoly/SmaugLab/blob/16653a84e031c40e25a72e946c2724494606b21c/smauglab/configs/data/data.json).

## How do I specify my parameters ?

To track parameters used during data augmentation, JSON files are also used: see this [example](https://github.com/neuropoly/SmaugLab/blob/16653a84e031c40e25a72e946c2724494606b21c/smauglab/configs/transform_params.json)

### Paper configs

Two shipped configs are the setups behind the paper's tables. `smauglab hash <config>`
prints the identity below, which is how a run folder named `...-c-<config_hash>` is
traced back to the file that produced it.

| shipped config | config hash | paper setup |
| --- | --- | --- |
| `smauglab/configs/transform_params_one-sequence-to-segment-them-all.json` | `c69b9872` | Ours |
| `smauglab/configs/transform_params_paper-synthseg.json` | `580beb13` | SynthSeg |

The SynthSeg config hashed to `0d5d802f` until `em_merge_prob: 0.0` was added to it;
the two files generate identically, so a run folder named `...-c-0d5d802f` is the same
setup. It does not set `RandomSynthSegGPU.zscore_output`, whose default became `true`
after the paper, so on current code it z-scores the synthesis and the paper did not.

Despite the name, "SynthSeg" is not "Ours plus SynthSeg": it is Ours with all six
transfer augmentations (`RandomScharrGPU`, `RandomUnsharpMaskGPU`, `RandomRandConvGPU`,
`RandomRedistributeSegGPU`, `RandomInverseGPU`, `RandomHistogramEqualizationGPU`) at
`p=0` and `RandomSynthSegGPU` at `p=1.0` in their place. The general-enhancement half is
identical between the two.

## Available augmentations

Which augmentations exist, and which of the two backends implements each one. An empty
cell means no implementation on that backend yet. MONAI training draws from the GPU
column -- see "Run Monai training with SmaugLab augmentations" above. Regenerate with
`smauglab matrix --write`.

<!-- BEGIN AUG MATRIX (generated by `smauglab matrix --write`; do not edit) -->
| Augmentation | Group | GPU | CPU |
| --- | --- | --- | --- |
| flip | GEO | `RandomFlipTransformGPU` | — |
| affine | GEO | `RandomAffineGPU` | — |
| crop | GEO | `RandomCropTransformGPU` | — |
| spatial | GEO | — | `SpatialTransform` |
| gaussian_noise | GE | `RandomGaussianNoiseGPU` | `GaussianNoiseTransform` |
| gaussian_blur | GE | `RandomGaussianBlurGPU` | `GaussianBlurTransform` |
| brightness | GE | `RandomBrightnessGPU` | `MultiplicativeBrightnessTransform` |
| contrast | GE | `RandomContrastGPU` | `ContrastTransform` |
| gamma | GE | `RandomGammaGPU` | `GammaTransform` |
| inv_gamma | GE | `RandomInvGammaGPU` | `InvertedGammaTransform` |
| clamp | GE | `RandomClampGPU` | — |
| low_res | GE | `RandomLowResTransformGPU` | `SimulateLowResolutionTransform` |
| acq | GE | `RandomAcqTransformGPU` | — |
| zscore | GE | `ZscoreNormalizationGPU` | `ZscoreNormalization` |
| mirror | GEO | — | `MirrorTransform` |
| scharr | TA | `RandomScharrGPU` | `ScharrConvTransform` |
| laplace | TA | `RandomLaplaceGPU` | `LaplaceConvTransform` |
| unsharp_mask | TA | `RandomUnsharpMaskGPU` | — |
| rand_conv | TA | `RandomRandConvGPU` | — |
| bias_field | TA | `RandomBiasFieldGPU` | — |
| inverse | TA | `RandomInverseGPU` | — |
| histogram_equal | TA | `RandomHistogramEqualizationGPU` | `HistogramEqualTransform` |
| redistribute_seg | TA | `RandomRedistributeSegGPU` | `RedistributeTransform` |
| palette | TA | `RandomPaletteGPU` | — |
| palette_composed | TA | `PaletteSynthesisGPU` | — |
| domain_transfer | TA | `RandomDomainTransferGPU` | — |
| synthseg | TA | `RandomSynthSegGPU` | — |
| artifact | TA | — | `ArtifactTransform` |
| spatial_custom | GEO | — | `SpatialCustomTransform` |
| shape | GE | — | `ShapeTransform` |
| func_log1p | TA | `RandomLog1pGPU` | `Log1pTransform` |
| func_sqrt | TA | `RandomSqrtGPU` | `SqrtTransform` |
| func_sin | TA | `RandomSinGPU` | `SinTransform` |
| func_exp | TA | `RandomExpGPU` | `ExpTransform` |
| func_sigmoid | TA | `RandomSigmoidGPU` | `SigmoidTransform` |
<!-- END AUG MATRIX -->
