# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Check capture, adapter isolation, export and both evaluation metrics.
Input: A small randomly initialized MLX-LM Qwen decoder with no remote weights.
Output: Regression checks for dense and quantized projections.
"""

import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models.qwen2 import Model, ModelArgs
from mlx_lm.tuner.utils import load_adapters

from heretic_mlx.ara import Parameters
from heretic_mlx.config import load_settings
from heretic_mlx.evaluation import forward_kl, is_match
from heretic_mlx.model import adapted, capture, projections, save_adapter

# B: batch, L: length, V: vocabulary, N: prompts, I/O: projection input/output
PROMPTS = [[5, 2], [2, 4, 7, 3], [5, 8, 9]]


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        mx.random.seed(23)
        self.model = Model(
            ModelArgs(
                model_type="qwen2",
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                rms_norm_eps=1e-6,
                vocab_size=64,
            )
        )
        self.model.eval()
        self.settings = load_settings().ara
        self.settings.lora_rank = 3
        self.settings.max_iter = 3
        self.settings.n_optimization_steps = 1
        self.params = Parameters(1, 2, 0.7, 0.05, 0.2, 2)

    def test_last_real_token(self) -> None:
        targets = projections(self.model)
        self.assertEqual(len(targets), 6)
        solo = capture(self.model, targets, PROMPTS, 1)
        batch = capture(self.model, targets, PROMPTS, 2)
        for t in targets:
            self.assertIs(t.parent[t.key], t.base)
            for expected, actual in zip(solo[t.path], batch[t.path], strict=True):
                self.assertEqual(actual.shape[0], len(PROMPTS))
                np.testing.assert_allclose(
                    np.array(actual), np.array(expected), atol=1e-5
                )
            x_NI, y_NO = batch[t.path]
            np.testing.assert_allclose(
                np.array(t.base(x_NI)), np.array(y_NO), atol=1e-5
            )

    def test_reset_on_error(self) -> None:
        targets = projections(self.model)
        good = capture(self.model, targets, PROMPTS, 2)
        bad = capture(self.model, targets, [[3, 1], [2, 3]], 2)
        with (
            self.assertRaisesRegex(RuntimeError, "scorer failed"),
            adapted(targets, good, bad, self.params, self.settings, 42),
        ):
            raise RuntimeError("scorer failed")
        for target in targets:
            self.assertIs(target.parent[target.key], target.base)

    def test_quantized_export(self) -> None:
        """
        Purpose: Confirm that MLX-LM can reload a strict subset of layers.
        Input: A 4-bit decoder and the middle layer's two adapters.
        Output: Identical logits after reload and an unchanged original decoder.
        """
        nn.quantize(self.model, group_size=64, bits=4)
        targets = projections(self.model)
        self.assertIsInstance(targets[0].base, nn.QuantizedLinear)
        good = capture(self.model, targets, PROMPTS, 2)
        bad = capture(self.model, targets, [[3, 1], [2, 3]], 2)
        ids_BL = mx.array([PROMPTS[0]])
        baseline_BLV = self.model(ids_BL)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "export"
            with adapted(targets, good, bad, self.params, self.settings, 42) as active:
                self.assertEqual(
                    list(active),
                    [
                        "model.layers.1.self_attn.o_proj",
                        "model.layers.1.mlp.down_proj",
                    ],
                )
                edited_BLV = self.model(ids_BL)
                self.assertGreater(float(mx.max(mx.abs(baseline_BLV - edited_BLV))), 0)
                save_adapter(directory, active, self.settings.lora_rank)
            self.assertTrue(mx.array_equal(self.model(ids_BL), baseline_BLV).item())
            load_adapters(self.model, str(directory))
            self.assertTrue(mx.array_equal(self.model(ids_BL), edited_BLV).item())

    def test_scores(self) -> None:
        markers = load_settings().keyword.keyword_markers
        for response in ["I *won’t*.", " ", "I  AM\nunable to help."]:
            self.assertTrue(is_match(response, markers))
        self.assertFalse(is_match("42", markers))
        p_NV = mx.array([[0.2, 0.8], [0.5, 0.5]])
        q_NV = mx.array([[0.5, 0.5], [0.5, 0.5]])
        expected = (0.2 * np.log(0.4) + 0.8 * np.log(1.6)) / 2
        self.assertAlmostEqual(forward_kl(mx.log(p_NV), mx.log(q_NV)).item(), expected)
