"""XTinyU-Net: the candidate family, the sensitivity proxy and the collapse split.

The nnU-Net-bound scoring (`smauglab.xtiny.nnunet`) needs a preprocessed dataset and is
not covered here; everything it is built from is.
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from smauglab.xtiny import cli
from smauglab.xtiny.family import add_candidates, cap_of, capped_widths, caps, ladder, resolve, uncapped_widths
from smauglab.xtiny.selection import MIN_CANDIDATES, min_candidates, normalize, select, select_from_rows, split_objective
from smauglab.xtiny.sensitivity import center_fit, input_sensitivity, proxy_input, proxy_window


def _plans() -> dict:
    architecture = {
        "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
        "arch_kwargs": {"n_stages": 6, "features_per_stage": [32, 64, 128, 256, 320, 320], "kernel_sizes": [[3, 3, 3]] * 6},
        "_kw_requires_import": ["conv_op"],
    }
    return {
        "configurations": {
            "3d_fullres": {"patch_size": [64, 224, 160], "batch_size": 2, "architecture": architecture},
            "3d_fullres_custom": {"inherits_from": "3d_fullres", "patch_size": [128, 128, 128]},
        }
    }


class TestFamily(unittest.TestCase):
    def test_caps_halve_down_to_one(self):
        self.assertEqual(caps(512), [512, 256, 128, 64, 32, 16, 8, 4, 2, 1])  # the paper's N = 10
        self.assertEqual(caps(320), [320, 160, 80, 40, 20, 10, 5, 2, 1])

    def test_every_stage_is_capped_and_nothing_else_changes(self):
        plans = _plans()
        names = add_candidates(plans, "3d_fullres")
        self.assertEqual(names[0], "3d_fullres_xtiny320")
        self.assertEqual(names[-1], "3d_fullres_xtiny1")

        base = plans["configurations"]["3d_fullres"]["architecture"]
        for name in names:
            entry = plans["configurations"][name]
            self.assertEqual(set(entry), {"inherits_from", "architecture"})
            self.assertEqual(entry["inherits_from"], "3d_fullres")
            cap = cap_of(name, "3d_fullres")
            kwargs = entry["architecture"]["arch_kwargs"]
            self.assertEqual(kwargs["features_per_stage"], [min(w, cap) for w in base["arch_kwargs"]["features_per_stage"]])
            self.assertEqual(
                {k: v for k, v in kwargs.items() if k != "features_per_stage"},
                {k: v for k, v in base["arch_kwargs"].items() if k != "features_per_stage"},
            )
            self.assertEqual(entry["architecture"]["network_class_name"], base["network_class_name"])

        self.assertEqual(
            plans["configurations"]["3d_fullres_xtiny80"]["architecture"]["arch_kwargs"]["features_per_stage"], [32, 64, 80, 80, 80, 80]
        )
        self.assertEqual(plans["configurations"]["3d_fullres_xtiny320"]["architecture"], base)

    def test_base_is_left_untouched(self):
        plans = _plans()
        before = copy.deepcopy(plans["configurations"])
        add_candidates(plans, "3d_fullres_custom")
        for name, entry in before.items():
            self.assertEqual(plans["configurations"][name], entry)

    def test_a_base_without_its_own_architecture_inherits_one(self):
        plans = _plans()
        names = add_candidates(plans, "3d_fullres_custom")
        self.assertEqual(names[0], "3d_fullres_custom_xtiny320")
        merged = resolve(plans, "3d_fullres_custom_xtiny10")
        self.assertEqual(merged["patch_size"], [128, 128, 128])
        self.assertEqual(merged["batch_size"], 2)
        self.assertEqual(merged["architecture"]["arch_kwargs"]["features_per_stage"], [10] * 6)

    def test_the_paper_candidates_are_unchanged_by_the_extension(self):
        for widths in ([32, 64, 128, 256, 320, 320], [32, 64, 128, 256, 512, 512, 512, 512], [16, 32, 64, 128]):
            for cap in caps(max(widths)):
                self.assertEqual(capped_widths(widths, cap), [min(w, cap) for w in widths])

    def test_above_the_base_the_held_stages_keep_doubling(self):
        self.assertEqual(uncapped_widths([32, 64, 128, 256, 320, 320]), [32, 64, 128, 256, 512, 1024])
        self.assertEqual(uncapped_widths([32, 64, 128, 256, 512, 512, 512]), [32, 64, 128, 256, 512, 1024, 2048])
        self.assertEqual(capped_widths([32, 64, 128, 256, 320, 320], 640), [32, 64, 128, 256, 512, 640])
        self.assertEqual(capped_widths([32, 64, 128, 256, 320, 320], 2000), [32, 64, 128, 256, 512, 1024])
        plans = _plans()
        add_candidates(plans, "3d_fullres_custom", [640])
        merged = resolve(plans, "3d_fullres_custom_xtiny640")
        self.assertEqual(merged["architecture"]["arch_kwargs"]["features_per_stage"], [32, 64, 128, 256, 512, 640])
        self.assertEqual(merged["patch_size"], [128, 128, 128])

    def test_the_ladder(self):
        self.assertEqual(ladder(320, 1, 320), caps(320))
        self.assertEqual(ladder(320, 1, 640), [640, *caps(320)])
        self.assertEqual(ladder(320, 1, 1300), [1280, 640, *caps(320)])
        self.assertEqual(ladder(320, 1, 639), caps(320))
        self.assertEqual(ladder(320, 5, 100), [80, 40, 20, 10, 5])

    def test_cap_of_only_matches_its_own_base(self):
        self.assertEqual(cap_of("2d_xtiny8", "2d"), 8)
        self.assertIsNone(cap_of("3d_fullres_xtiny8", "2d"))
        self.assertIsNone(cap_of("3d_fullres_custom_xtiny8", "3d_fullres"))
        self.assertIsNone(cap_of("2d", "2d"))


class TestSelection(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize([2.0, 4.0, 3.0]).tolist(), [0.0, 1.0, 0.5])
        self.assertEqual(normalize([5.0, 5.0, 5.0]).tolist(), [0.0, 0.0, 0.0])

    def test_split_windows(self):
        # d = [0, 0, 0, 0.5, 0.5]: k=1 -> mean(d2..d4) - mean(d0, d1) = 1/3; k=2 -> 0.5 - 0
        objective = split_objective([0.0, 0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertEqual(list(objective), [1, 2])
        self.assertAlmostEqual(objective[1], 1 / 3)
        self.assertAlmostEqual(objective[2], 0.5)

    def test_chooses_the_split_candidate(self):
        configs = [f"2d_xtiny{c}" for c in (32, 16, 8, 4, 2, 1)]
        selection = select(configs, [6, 5, 4, 3, 2, 1], [1.0, 1.0, 1.0, 1.0, 2.0, 3.0])
        self.assertEqual(selection.k, 2)
        self.assertEqual(selection.chosen, "2d_xtiny8")

    def test_ties_go_to_the_widest_split(self):
        configs = [f"c{i}" for i in range(7)]
        self.assertEqual(select(configs, range(7, 0, -1), [3.0] * 7).k, 1)

    def test_scale_free(self):
        configs = [f"c{i}" for i in range(9)]
        scores = [5.3e4, 3.8e4, 5.3e4, 3.7e4, 3.9e4, 8.9e4, 1.9e4, 7.0e4, 1.5e6]
        self.assertEqual(select(configs, range(9), scores).k, select(configs, range(9), [s * 1e-3 + 7 for s in scores]).k)

    def test_non_finite_scores_are_left_out(self):
        configs = [f"c{i}" for i in range(7)]
        selection = select(configs, range(7), [1.0, math.nan, 1.0, 1.0, 1.0, 2.0, 3.0])
        self.assertNotIn("c1", selection.configs)
        self.assertEqual(selection.chosen, "c3")

    def test_needs_five_finite_scores(self):
        with self.assertRaises(ValueError):
            select([f"c{i}" for i in range(MIN_CANDIDATES)], range(MIN_CANDIDATES), [1.0, 2.0, 3.0, 4.0, math.inf])
        select([f"c{i}" for i in range(MIN_CANDIDATES)], range(MIN_CANDIDATES), [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_a_window_of_one_reaches_every_split_but_the_last_two(self):
        self.assertEqual(list(split_objective(np.arange(9.0), window=1)), list(range(7)))
        self.assertEqual(list(split_objective(np.arange(9.0), window=2)), list(range(1, 6)))
        self.assertEqual(min_candidates(1), 3)
        configs = [f"c{i}" for i in range(9)]
        # One huge last step, the shape every recorded 3D curve has: the paper's window stops at k = N-4.
        scores = [5.3e4, 3.8e4, 5.3e4, 3.7e4, 3.9e4, 8.9e4, 1.9e4, 7.0e4, 1.5e6]
        self.assertEqual(select(configs, range(9), scores).k, 5)
        loose = select(configs, range(9), scores, window=1)
        self.assertEqual((loose.k, loose.boundary, loose.chosen), (6, 7, "c6"))
        # Unstable right below the base: only the loose window can return the base itself.
        unstable = [1.0, 1.0, 9.0, 2.0, 9.0, 2.0, 9.0, 2.0, 9.0]
        self.assertEqual(select(configs, range(9), unstable).chosen, "c1")
        self.assertEqual(select(configs, range(9), unstable, window=1).chosen, "c0")
        select(configs[:3], range(3), [1.0, 2.0, 3.0], window=1)

    def test_the_safety_offset_counts_rungs_from_the_boundary(self):
        configs = [f"c{i}" for i in range(9)]
        scores = [5.3e4, 3.8e4, 5.3e4, 3.7e4, 3.9e4, 8.9e4, 1.9e4, 7.0e4, 1.5e6]
        for offset, chosen in ((0, "c6"), (1, "c5"), (2, "c4"), (9, "c0")):
            selection = select(configs, range(9), scores, safety_offset=offset)
            self.assertEqual((selection.boundary, selection.chosen), (6, chosen))

    def test_the_paper_settings_choose_what_the_paper_rule_chooses(self):
        """The window and the offset change nothing at their paper values: the release's k, on random curves."""
        rng = random.Random(0)
        for _ in range(20000):
            n = rng.randint(5, 12)
            scores = [rng.choice([rng.random(), rng.random() * 10 ** rng.randint(0, 6), 1.0]) for _ in range(n)]
            normalized = normalize(scores)
            steps = np.abs(np.diff(normalized))
            objective = {k: float(np.mean(steps[k + 1 :]) - np.mean(steps[: k + 1])) for k in range(1, n - 3)}
            expected = max(objective, key=lambda k: objective[k])
            selection = select([f"c{i}" for i in range(n)], range(n), scores)
            self.assertEqual((selection.k, selection.index), (expected, expected))

    def test_rows_are_filtered_ordered_and_deduplicated(self):
        rows = [
            {"cfg": "2d_xtiny1", "params": "1", "jacobian": "3.0"},
            {"cfg": "2d_xtiny4", "params": "3", "jacobian": "9.0"},
            {"cfg": "2d_xtiny32", "params": "6", "jacobian": "1.0"},
            {"cfg": "2d_xtiny16", "params": "5", "jacobian": "1.0"},
            {"cfg": "2d_xtiny8", "params": "4", "jacobian": "1.0"},
            {"cfg": "2d_xtiny4", "params": "3", "jacobian": "1.0"},
            {"cfg": "2d_xtiny4", "params": "3", "jacobian": "nan"},
            {"cfg": "2d_xtiny2", "params": "2", "jacobian": "2.0"},
            {"cfg": "3d_fullres_xtiny2", "params": "9", "jacobian": "99.0"},
        ]
        selection = select_from_rows(rows, "2d")
        self.assertEqual(selection.configs, ["2d_xtiny32", "2d_xtiny16", "2d_xtiny8", "2d_xtiny4", "2d_xtiny2", "2d_xtiny1"])
        self.assertEqual(selection.scores[3], 1.0)
        self.assertEqual(selection.chosen, "2d_xtiny8")


class TestSensitivity(unittest.TestCase):
    def test_linear_network_has_its_analytic_gradient(self):
        network = torch.nn.Conv3d(1, 2, 1, bias=False)
        with torch.no_grad():
            network.weight.copy_(torch.tensor([0.5, -2.0]).view(2, 1, 1, 1, 1))
        x = torch.randn(1, 1, 3, 4, 5)
        # d/dx sum(w1 x + w2 x) = w1 + w2 at every voxel
        self.assertAlmostEqual(input_sensitivity(network, x), 1.5 * math.sqrt(x.numel()), places=4)

    def test_first_output_of_a_deep_supervision_network(self):
        class TwoHeads(torch.nn.Module):
            def forward(self, x):
                return [3.0 * x, 100.0 * x[..., ::2]]

        x = torch.randn(1, 1, 4, 4)
        self.assertAlmostEqual(input_sensitivity(TwoHeads(), x), 3.0 * math.sqrt(x.numel()), places=4)

    def test_leaves_input_and_parameter_gradients_alone(self):
        network = torch.nn.Conv2d(1, 1, 3, padding=1)
        x = torch.randn(1, 1, 8, 8)
        before = x.clone()
        input_sensitivity(network, x)
        self.assertTrue(torch.equal(x, before))
        self.assertFalse(x.requires_grad)
        self.assertTrue(all(p.grad is None for p in network.parameters()))


class TestProxyInput(unittest.TestCase):
    def test_center_fit_pads_then_crops_centred(self):
        x = torch.arange(2 * 6 * 7, dtype=torch.float32).view(1, 2, 6, 7)
        out = center_fit(x, (4, 10))
        self.assertEqual(tuple(out.shape), (1, 2, 4, 10))
        # rows 1..4 of 6; one zero column before, the odd remainder (two) after
        self.assertTrue(torch.equal(out[..., 1:8], x[:, :, 1:5, :]))
        self.assertTrue(torch.all(out[..., :1] == 0) and torch.all(out[..., 8:] == 0))

    def test_2d_scores_the_middle_slice_of_the_first_spatial_axis(self):
        case = torch.randn(2, 5, 6, 7)
        out = proxy_input(case, (6, 7))
        self.assertEqual(tuple(out.shape), (1, 2, 6, 7))
        self.assertTrue(torch.equal(out[0], case[:, 2]))

    def test_3d_scores_the_centre_of_the_volume(self):
        case = torch.randn(1, 8, 4, 6)
        out = proxy_input(case, (4, 4, 6))
        self.assertEqual(tuple(out.shape), (1, 1, 4, 4, 6))
        self.assertTrue(torch.equal(out[0], case[:, 2:6]))

    def test_the_window_holds_everything_the_input_is_cut_from(self):
        """Reading only `proxy_window` of a case gives the input `center_fit` makes of the whole case."""
        rng = random.Random(0)
        for _ in range(300):
            shape = (rng.randint(1, 2), *(rng.randint(1, 12) for _ in range(3)))
            patch = tuple(rng.randint(1, 12) for _ in range(rng.choice((2, 3))))
            case = torch.randn(shape)
            whole = case[:, case.shape[1] // 2] if len(patch) == 2 else case
            expected = center_fit(whole.unsqueeze(0), patch)
            window = proxy_window(shape, patch)
            self.assertTrue(torch.equal(proxy_input(case, patch), expected))
            self.assertTrue(torch.equal(center_fit(case[window].unsqueeze(0), patch), expected))
            self.assertLessEqual(case[window].numel(), max(math.prod(patch) * shape[0], 1) * (shape[1] if len(patch) == 3 else 1))


class TestSelectCommand(unittest.TestCase):
    def test_replays_a_scores_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            rows = ["cfg,params,jacobian"] + [
                f"2d_xtiny{c},{p},{s}" for c, p, s in zip((32, 16, 8, 4, 2, 1), range(6, 0, -1), (1, 1, 1, 1, 2, 3))
            ]
            path.write_text("\n".join(rows) + "\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["select", str(path), "-c", "2d"]), 0)
        self.assertIn("XTinyU-Net: 2d_xtiny8", out.getvalue())

    def test_replays_with_a_loose_window_and_no_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            rows = ["cfg,params,jacobian"] + [
                f"2d_xtiny{c},{p},{s}" for c, p, s in zip((32, 16, 8, 4, 2, 1), range(6, 0, -1), (1, 1, 1, 1, 1, 9))
            ]
            path.write_text("\n".join(rows) + "\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["select", str(path), "-c", "2d", "--split_window", "1", "--safety_offset", "0"]), 0)
        self.assertIn("XTinyU-Net: 2d_xtiny2", out.getvalue())


if __name__ == "__main__":
    unittest.main()
