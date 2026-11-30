"""The XTinyU-Net config, the narrowed plans a training gets, and the record every training reuses."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from smauglab.config import config_hash
from smauglab.xtiny.config import XTINY_ENV, load_xtiny_config, paper_config_path
from smauglab.xtiny.family import narrowed, resolve
from smauglab.xtiny.record import preserved_rng, read_record, record_key, record_path, write_once


def _plans() -> dict:
    architecture = {
        "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
        "arch_kwargs": {"n_stages": 6, "features_per_stage": [32, 64, 128, 256, 320, 320]},
        "_kw_requires_import": ["conv_op"],
    }
    return {
        "dataset_name": "Dataset999_Toy",
        "plans_name": "nnUNetPlans",
        "configurations": {
            "3d_fullres": {"patch_size": [64, 224, 160], "batch_size": 2, "architecture": architecture},
            "3d_fullres_custom": {"inherits_from": "3d_fullres", "patch_size": [128, 128, 128]},
        },
    }


def _write(payload) -> Path:
    path = Path(tempfile.mkdtemp()) / "xtiny.json"
    path.write_text(json.dumps(payload))
    return path


def _config(**section):
    return load_xtiny_config(_write({"XTINY": {"trainer": "nnUNetTrainer", "num_samples": "all", "seed": 369, **section}}))


class TestConfig(unittest.TestCase):
    def test_the_paper_config(self):
        config = load_xtiny_config(paper_config_path())
        self.assertEqual((config.trainer, config.num_samples, config.seed), ("nnUNetTrainer", None, 369))
        self.assertEqual(config.hash, config_hash(json.loads(paper_config_path().read_text())))

    def test_a_number_of_samples(self):
        self.assertEqual(_config(num_samples=20).num_samples, 20)

    def test_comments_are_ignored(self):
        load_xtiny_config(_write({"_comment": "x", "XTINY": {"_note": "y", "trainer": "t", "num_samples": 1, "seed": 0}}))

    def test_every_problem_is_reported(self):
        path = _write({"GPU": {}, "XTINY": {"trainer": "", "num_samples": 0, "seed": True, "tol": 2}})
        with self.assertRaises(ValueError) as caught:
            load_xtiny_config(path)
        message = str(caught.exception)
        for problem in ("'GPU'", "XTINY.tol", "XTINY.trainer", "XTINY.num_samples", "XTINY.seed"):
            self.assertIn(problem, message)

    def test_every_key_is_required(self):
        with self.assertRaisesRegex(ValueError, "missing key XTINY.seed"):
            load_xtiny_config(_write({"XTINY": {"trainer": "nnUNetTrainer", "num_samples": "all"}}))

    def test_an_augmentation_config_is_not_an_xtiny_config(self):
        with self.assertRaisesRegex(ValueError, "missing the 'XTINY' section"):
            load_xtiny_config(_write({"GPU": {"RandomScharrGPU": {}}}))

    def test_bad_values(self):
        for section in ({"num_samples": "some"}, {"num_samples": 2.0}, {"num_samples": True}, {"seed": "369"}, {"seed": 1.5}):
            with self.subTest(section=section), self.assertRaises(ValueError):
                _config(**section)


class TestNarrowed(unittest.TestCase):
    def test_the_configuration_itself_is_narrowed(self):
        plans = _plans()
        before = copy.deepcopy(plans)
        out = narrowed(plans, "3d_fullres_custom", 10)
        self.assertEqual(plans, before)
        merged = resolve(out, "3d_fullres_custom")
        self.assertEqual(merged["architecture"]["arch_kwargs"]["features_per_stage"], [10] * 6)
        self.assertEqual(merged["patch_size"], [128, 128, 128])
        self.assertEqual(out["configurations"]["3d_fullres_custom"]["inherits_from"], "3d_fullres")
        self.assertEqual(out["configurations"]["3d_fullres"], before["configurations"]["3d_fullres"])

    def test_caps_above_a_stage_leave_it_alone(self):
        widths = resolve(narrowed(_plans(), "3d_fullres", 80), "3d_fullres")["architecture"]["arch_kwargs"]["features_per_stage"]
        self.assertEqual(widths, [32, 64, 80, 80, 80, 80])


class TestRecord(unittest.TestCase):
    def test_the_key_follows_the_config_and_the_resolved_base(self):
        plans, config = _plans(), _config()
        key = record_key(config, plans, "3d_fullres_custom")
        self.assertNotEqual(key, record_key(_config(seed=370), plans, "3d_fullres_custom"))
        self.assertNotEqual(key, record_key(config, plans, "3d_fullres"))
        changed = _plans()
        changed["configurations"]["3d_fullres"]["batch_size"] = 4  # inherited by the base
        self.assertNotEqual(key, record_key(config, changed, "3d_fullres_custom"))
        unrelated = _plans()
        unrelated["configurations"]["2d"] = {"patch_size": [8, 8]}
        self.assertEqual(key, record_key(config, unrelated, "3d_fullres_custom"))

    def test_the_path(self):
        path = record_path("/pre", _plans(), "3d_fullres_custom", _config())
        self.assertEqual(path.parent, Path("/pre/Dataset999_Toy/xtiny"))
        self.assertRegex(path.name, r"^nnUNetPlans__3d_fullres_custom__[0-9a-f]{8}\.json$")

    def test_the_first_record_written_is_final(self):
        path = Path(tempfile.mkdtemp()) / "xtiny" / "r.json"
        self.assertEqual(write_once(path, {"chosen_cap": 10}), {"chosen_cap": 10})
        self.assertEqual(write_once(path, {"chosen_cap": 20}), {"chosen_cap": 10})
        self.assertEqual(read_record(path), {"chosen_cap": 10})
        self.assertEqual([p.name for p in path.parent.iterdir()], ["r.json"])

    def test_the_record_follows_the_umask(self):
        path = Path(tempfile.mkdtemp()) / "r.json"
        umask = os.umask(0o022)
        try:
            write_once(path, {})
        finally:
            os.umask(umask)
        self.assertEqual(path.stat().st_mode & 0o777, 0o644)

    def test_generators_are_restored(self):
        random.seed(1)
        np.random.seed(1)
        torch.manual_seed(1)
        expected = (random.random(), np.random.rand(), torch.rand(1).item())
        random.seed(1)
        np.random.seed(1)
        torch.manual_seed(1)
        with preserved_rng():
            random.seed(369)
            np.random.seed(369)
            torch.manual_seed(369)
            random.random()
        self.assertEqual((random.random(), np.random.rand(), torch.rand(1).item()), expected)


@unittest.skipIf(importlib.util.find_spec("nnunetv2") is None, "needs the nnunetv2 extra")
class TestDeriveOrRead(unittest.TestCase):
    """The trainer's entry point, with the scoring stubbed out."""

    def test_derives_once_then_reads_without_the_env_var_or_the_generators_leaking(self):
        from smauglab.xtiny import nnunet

        seen_env = []

        def fake_derive(*_):
            seen_env.append(os.environ.get(XTINY_ENV))
            torch.manual_seed(369)
            return {"chosen_cap": 10, "features_per_stage": [10] * 6}

        preprocessed = tempfile.mkdtemp()
        config_path = paper_config_path()
        with (
            mock.patch.object(nnunet, "nnUNet_preprocessed", preprocessed),
            mock.patch.object(nnunet, "derive", side_effect=fake_derive) as derive,
            mock.patch.dict(os.environ, {XTINY_ENV: str(config_path)}),
        ):
            torch.manual_seed(1)
            expected = torch.rand(1).item()
            torch.manual_seed(1)
            plans, path = nnunet.plans_for_training(str(config_path), _plans(), "3d_fullres_custom", {}, torch.device("cpu"))
            self.assertEqual(torch.rand(1).item(), expected)
            again, again_path = nnunet.plans_for_training(str(config_path), _plans(), "3d_fullres_custom", {}, torch.device("cpu"))
            self.assertEqual(os.environ[XTINY_ENV], str(config_path))

        self.assertEqual(derive.call_count, 1)
        self.assertEqual(seen_env, [None])
        self.assertEqual(path, again_path)
        self.assertTrue(path.is_relative_to(preprocessed))
        self.assertEqual(plans, again)
        self.assertEqual(resolve(plans, "3d_fullres_custom")["architecture"]["arch_kwargs"]["features_per_stage"], [10] * 6)


if __name__ == "__main__":
    unittest.main()
