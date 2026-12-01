"""The initialization-time sensitivity of one network to one input (Sec. 2.2).

``G(x) = grad_x sum_u M(x)_u``, the gradient of the network output summed over every
class channel and voxel, and the score of that input is ``||G(x)||_2``.

The input is one training case, preprocessed by nnU-Net for the base configuration, cut
to the network's patch size around its centre:

* a 2D configuration sees the middle slice along the first spatial axis, the axis
  nnU-Net's 2D configurations slice along, as in the authors' release;
* a 3D configuration sees the centre of the whole volume. The paper and the release
  are 2D only, so this is the one place the package extends them: the same centred
  crop or pad, with a depth axis.

Axes shorter than the patch are zero-padded, any odd remainder on the far side.

`proxy_window` names the part of a case the input is cut from, so a caller can read only that
part of a memory-mapped or chunked array; `proxy_input` is `fit_window` of that part.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def input_sensitivity(network: torch.nn.Module, x: torch.Tensor) -> float:
    """``||grad_x sum(network(x))||_2`` for a single input ``x`` of shape (1, C, *spatial).

    A deep-supervision network returns one output per resolution; the first, full
    resolution one is used. The gradient is taken in float32, without autocast.
    """
    x = x.detach().clone().requires_grad_(True)
    output = network(x)
    if isinstance(output, (list, tuple)):
        output = output[0]
    (gradient,) = torch.autograd.grad(output.float().sum(), x)
    return float(gradient.norm())


def center_fit(x: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Zero-pad, then crop, the trailing ``len(size)`` axes of ``x`` to ``size``, centred."""
    spatial = x.shape[-len(size) :]
    padding = []
    for have, want in zip(reversed(spatial), reversed(size)):  # F.pad lists the last axis first
        missing = max(want - have, 0)
        padding += [missing // 2, missing - missing // 2]
    if any(padding):
        x = F.pad(x, padding)
    first = x.ndim - len(size)
    for axis, want in enumerate(size, start=first):
        x = x.narrow(axis, (x.shape[axis] - want) // 2, want)
    return x


def proxy_window(shape: Sequence[int], patch_size: Sequence[int]) -> tuple[slice | int, ...]:
    """The index of everything `proxy_input` keeps of a case of shape (C, X, Y, Z).

    The middle slice along X for a 2D patch, and on every spatial axis longer than the patch
    the centred stretch `center_fit` would crop to.
    """
    spatial = list(shape[1:])
    index: list[slice | int] = [slice(None)]
    if len(patch_size) == 2:
        index.append(spatial.pop(0) // 2)
    for have, want in zip(spatial, patch_size):
        start = (have - want) // 2
        index.append(slice(start, start + want) if have > want else slice(None))
    return tuple(index)


def fit_window(window: torch.Tensor, patch_size: Sequence[int]) -> torch.Tensor:
    """The network input, (1, C, *patch_size), from a case already cut with `proxy_window`."""
    return center_fit(window.unsqueeze(0), patch_size)


def proxy_input(case: torch.Tensor, patch_size: Sequence[int]) -> torch.Tensor:
    """The network input scored for one preprocessed case of shape (C, X, Y, Z): (1, C, *patch_size)."""
    return fit_window(case[proxy_window(case.shape, patch_size)], patch_size)
