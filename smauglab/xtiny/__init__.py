"""XTinyU-Net: pick how narrow an nnU-Net can be for a dataset, before training it.

Kimbowa, Heidari, Liu, Hacihaliloglu, "XTinyU-Net: Training-Free U-Net Scaling via
Initialization-Time Sensitivity", MICCAI 2026, arXiv:2605.09639.

The method, as the paper states it and as the authors' release
(github.com/alvinkimbowa/xtinyunet, 983cae9) computes it:

1. **Candidates** (`family`). Cap the width of every stage of the base nnU-Net
   configuration at ``c``, for ``c`` = the widest stage, halved down to 1. Nothing
   else changes.
2. **Sensitivity** (`sensitivity`, `nnunet`). For each candidate, freshly initialized
   with the same seed, take the L2 norm of the gradient of the summed network output
   with respect to the input, ``||grad_x sum_u M(x)_u||_2``, on each of K training
   cases, and average over the cases.
3. **Collapse boundary** (`selection`). Min-max normalize the scores across the
   candidates, take the absolute steps between neighbours (widest first), and pick
   the split that maximizes the mean step after it minus the mean step up to it.
   The answer is the candidate one rung above the split's boundary.

The shipped ``configs/xtiny/xtiny_paper.json`` reproduces exactly that. An XTinyU-Net config
(`config`) can also:

* search caps above the base width (`family`), and in a range of its choosing;
* loosen the split's windows, which as published never return the base network or the
  three narrowest candidates;
* locate the collapse by bisection over every integer cap instead of the halving ladder,
  in at most a given number of probes (`search`);
* set the safety offset, the number of rungs between the boundary and the answer;
* score augmented copies of every case, drawn from the training's augmentation config,
  next to the raw ones.

This package is an independent implementation, not a copy of the release. Where the
arXiv text (v2) and the release disagree, it follows the release, which is what
produced the published numbers; `selection` and `nnunet` say where.
"""
