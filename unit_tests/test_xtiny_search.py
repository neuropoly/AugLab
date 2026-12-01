"""XTinyU-Net: the bisection over caps, and the scorer's inputs (raw windows and augmented copies)."""

from __future__ import annotations

import importlib.util
import math
import unittest

import numpy as np
import torch

from smauglab.xtiny.search import answer, bisect, first_divergence, log_change, midpoint
from smauglab.xtiny.sensitivity import proxy_input


def _plateau(cap: int) -> float:
    """A noisy plateau, within 1.5x, like the recorded 3D curves between cap 4 and 320."""
    return 3e4 * (1.25 + 0.25 * math.sin(cap))


def _collapse_below(boundary: int, collapsed: float):
    """Plateau down to ``boundary``, ``collapsed`` below it; records every call."""
    calls: list[int] = []

    def score(cap: int) -> float:
        calls.append(cap)
        return _plateau(cap) if cap >= boundary else collapsed

    return score, calls


class TestBisection(unittest.TestCase):
    def test_log_change(self):
        self.assertAlmostEqual(log_change(1e4, 1e6), math.log(100))
        self.assertAlmostEqual(log_change(1e6, 1e4), math.log(100))
        for degenerate in (math.nan, math.inf, 0.0, -1.0):
            self.assertEqual(log_change(degenerate, 1.0), math.inf)
            self.assertEqual(log_change(1.0, degenerate), math.inf)
            self.assertEqual(log_change(degenerate, math.nan), 0.0)

    def test_midpoint_is_geometric_and_strictly_inside(self):
        self.assertEqual(midpoint(1, 640), 25)
        self.assertEqual(midpoint(1, 3), 2)
        self.assertEqual(midpoint(3, 5), 4)
        for lo in range(1, 40):
            for hi in range(lo + 2, 80):
                self.assertTrue(lo < midpoint(lo, hi) < hi)

    def test_finds_a_collapse_upward_downward_and_non_finite(self):
        for collapsed in (1.5e6, 7.5, math.nan, math.inf, 0.0):
            with self.subTest(collapsed=collapsed):
                score, calls = _collapse_below(4, collapsed)
                result = bisect(score, 1, 640, 5, 1)
                self.assertEqual(calls, [640, 1, 25, 5, 2, 3, 4])
                self.assertEqual((result.lo, result.boundary, result.chosen), (3, 4, 8))
                self.assertTrue(result.converged)

    def test_every_boundary_in_reach_is_found(self):
        """With enough iterations the bracket closes on any planted boundary, above the base too."""
        for boundary in range(2, 640):
            score, calls = _collapse_below(boundary, 1e6)
            result = bisect(score, 1, 640, 20, 0)
            self.assertEqual(result.boundary, boundary)
            self.assertEqual(len(calls), len(set(calls)))
            # Geometric halving down to small brackets, then about arithmetic halving of what is left.
            self.assertLessEqual(len(calls), 2 + 2 * math.ceil(math.log2(640)))

    def test_the_budget_stops_it_unconverged(self):
        score, calls = _collapse_below(4, 1e6)
        result = bisect(score, 1, 640, 2, 1)
        self.assertEqual(calls, [640, 1, 25, 5])
        self.assertEqual((result.boundary, result.chosen, result.converged), (5, 10, False))

    def test_adjacent_caps_stop_it_early(self):
        score, calls = _collapse_below(2, 1e6)
        result = bisect(score, 1, 3, 5, 0)
        self.assertEqual(calls, [3, 1, 2])
        self.assertEqual((result.boundary, result.converged), (2, True))

    def test_a_tie_keeps_the_wide_half(self):
        result = bisect(lambda _: 1.0, 1, 640, 5, 1)
        self.assertEqual([p.kept for p in result.probes if p.role == "midpoint"], ["wide"] * 5)
        self.assertEqual(result.chosen, 640)

    def test_the_offset_stays_inside_the_range(self):
        self.assertEqual(answer(4, 1, 640), 8)
        self.assertEqual(answer(4, 0, 640), 4)
        self.assertEqual(answer(400, 1, 640), 640)
        self.assertEqual(answer(5, 3, 640), 40)

    def test_an_empty_range_is_refused(self):
        for lo, hi in ((5, 5), (6, 5), (0, 5)):
            with self.assertRaises(ValueError):
                bisect(lambda _: 1.0, lo, hi, 5, 1)

    def test_the_probes_record_the_path(self):
        score, _ = _collapse_below(4, 1e6)
        result = bisect(score, 1, 640, 5, 1)
        self.assertEqual([p.role for p in result.probes], ["upper", "lower", *["midpoint"] * 5])
        self.assertEqual([(p.lo, p.hi) for p in result.probes], [(1, 640), (1, 640), (1, 25), (1, 5), (2, 5), (3, 5), (3, 4)])
        self.assertEqual([p.kept for p in result.probes[2:]], ["narrow", "narrow", "wide", "wide", "narrow"])
        self.assertEqual(result.scores[640], _plateau(640))


class TestDivergence(unittest.TestCase):
    def test_the_same_scores_never_diverge(self):
        score, _ = _collapse_below(4, 1e6)
        result = bisect(score, 1, 640, 5, 1)
        self.assertIsNone(first_divergence(result, result.scores))

    def test_the_first_step_that_keeps_the_other_half(self):
        score, _ = _collapse_below(4, 1e6)
        result = bisect(score, 1, 640, 5, 1)
        # Cap 2 (the third midpoint) on the plateau: that step keeps the narrow half instead.
        other = {**result.scores, 2: _plateau(2)}
        self.assertEqual(first_divergence(result, other), 3)
        # A plateau value that moves but stays on the plateau changes nothing.
        self.assertIsNone(first_divergence(result, {**result.scores, 25: 2 * result.scores[25]}))


@unittest.skipIf(importlib.util.find_spec("nnunetv2") is None, "needs the nnunetv2 extra")
class TestScorerInputs(unittest.TestCase):
    def test_augmented_copies_are_seeded_and_leave_everything_alone(self):
        from smauglab.xtiny.nnunet import augmented_copies

        def pipeline(data, target):
            data.add_(torch.rand_like(data))  # writes through its input, as some transforms do
            return data, target

        x, y = torch.zeros(1, 1, 4, 4, 4), torch.ones(1, 1, 4, 4, 4, dtype=torch.int16)
        torch.manual_seed(1)
        expected = torch.rand(1).item()
        torch.manual_seed(1)
        copies = augmented_copies(pipeline, x, y, 3, (369, 7), torch.device("cpu"))
        self.assertEqual(torch.rand(1).item(), expected)
        self.assertTrue(torch.equal(x, torch.zeros_like(x)))
        self.assertEqual(len(copies), 3)
        self.assertFalse(torch.equal(copies[0], copies[1]))
        again = augmented_copies(pipeline, x, y, 3, (369, 7), torch.device("cpu"))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(copies, again)))
        other_case = augmented_copies(pipeline, x, y, 1, (369, 8), torch.device("cpu"))
        self.assertFalse(torch.equal(copies[0], other_case[0]))

    def test_cudnn_autotuning_is_off_inside_and_restored_after(self):
        from smauglab.xtiny.nnunet import _no_cudnn_autotuning

        saved = torch.backends.cudnn.benchmark
        try:
            torch.backends.cudnn.benchmark = True
            with _no_cudnn_autotuning():
                self.assertFalse(torch.backends.cudnn.benchmark)
            self.assertTrue(torch.backends.cudnn.benchmark)
        finally:
            torch.backends.cudnn.benchmark = saved

    def test_a_case_is_cut_to_its_input_and_its_labels_cleaned(self):
        from smauglab.xtiny.nnunet import CaseSource

        data = np.random.default_rng(0).standard_normal((1, 9, 5, 7)).astype(np.float32)
        seg = np.full((1, 9, 5, 7), -1, dtype=np.int8)
        seg[:, 2:7, 1:4, 2:5] = 2
        source = object.__new__(CaseSource)
        source.patch_size, source.with_labels = [4, 6, 6], True
        source._load_case = lambda _: (data, seg)
        x, y = source.load("case")
        self.assertTrue(torch.equal(x, proxy_input(torch.from_numpy(data), (4, 6, 6))))
        self.assertEqual((x.dtype, y.dtype, tuple(y.shape)), (torch.float32, torch.int16, (1, 1, 4, 6, 6)))
        self.assertTrue(torch.equal(y, proxy_input(torch.from_numpy(seg.astype(np.int16)), (4, 6, 6)).clamp_min(0)))
        self.assertEqual(set(y.unique().tolist()), {0, 2})


if __name__ == "__main__":
    unittest.main()
