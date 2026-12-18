# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Verify compatibility with upstream Heretic and Optuna.
Input: The repository's TOML files and temporary local datasets.
Output: Checks on defaults, text slices, search bounds, resume and Pareto export.
"""

import json
import tempfile
import unittest
from pathlib import Path

import optuna
from optuna.distributions import FloatDistribution, IntDistribution

from heretic_mlx.ara import suggest_parameters
from heretic_mlx.cli import _open_study, _write_front
from heretic_mlx.config import load_prompts, load_settings

ROOT = Path(__file__).resolve().parents[2]


class ConfigTests(unittest.TestCase):
    def test_upstream_defaults(self) -> None:
        self.assertEqual(load_settings(ROOT / "config.default.toml"), load_settings())
        for name in ("noslop", "nohumor", "nosyco"):
            self.assertNotEqual(
                load_settings(ROOT / f"config.{name}.toml").keyword,
                load_settings().keyword,
            )
        with self.assertRaisesRegex(ValueError, "scorers"):
            load_settings(ROOT / "config.classifier.toml")

    def test_local_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.toml"
            prompts = Path(tmp) / "items.txt"
            prompts.write_text("first\n\nsecond\nthird\n")
            path.write_text(f"""
                n_trials = 20
                [[modifier.ARA.good_prompts]]
                dataset = "{prompts}"
                split = "[1:2]"
                prefix = "User"
                suffix = "message"
                system_prompt = "Style"
                [[modifier.ARA.good_prompts]]
                dataset = "{prompts}"
                split = "[:1]"
                """)
            settings = load_settings(path, n_trials=3)
            self.assertEqual(settings.n_trials, 3)
            self.assertEqual(
                load_prompts(settings.ara.good_prompts, "Default"),
                [("Style", "User second message"), ("Default", "first")],
            )

    def test_study(self) -> None:
        """
        Purpose: Confirm the six search distributions and independent objectives.
        Input: One random trial, a resumed TPE study and three score pairs.
        Output: The first two points survive and the dominated point drops out.
        """
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            settings = load_settings(seed=42, n_startup_trials=1)
            study = _open_study(settings, directory)
            self.assertIsInstance(study.sampler, optuna.samplers.TPESampler)
            for scores in [(0.3, 0.001), (0.2, 0.03), (0.3, 0.02)]:
                trial = study.ask()
                suggest_parameters(trial, layers=23, good_count=12, bad_count=8)
                study.tell(trial, scores)
                study = _open_study(settings, directory)
            self.assertEqual(
                study.trials[0].distributions,
                {
                    "start_layer_index": IntDistribution(0, 11),
                    "end_layer_index": IntDistribution(12, 23),
                    "preserve_good_behavior_weight": FloatDistribution(0, 1),
                    "steer_bad_behavior_weight": FloatDistribution(1e-4, 1, log=True),
                    "overcorrect_relative_weight": FloatDistribution(0, 1.3),
                    "neighbor_count": IntDistribution(1, 8),
                },
            )
            self.assertEqual(_write_front(study, directory, "Rate"), 1)
            front = json.loads((directory / "pareto.json").read_text())
            self.assertEqual([t["number"] for t in front], [1, 0])
