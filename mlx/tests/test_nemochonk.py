# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Check the short-context Mistral 5 text path without external checkpoints.
Input: Small synthetic weights and random delta update tensors.
Output: Tests for recurrence, MoE, cache, batch padding and projection selection.
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np

from heretic_mlx import nemochonk as nemo
from heretic_mlx.model import capture, projections

# B: batch, L: tokens, D: width, H: heads, K/V: key/value width, N: delta steps
# E: experts, I/O: input/output, A: vocabulary, C: streams, R: latent width


class DeltaTests(unittest.TestCase):
    def test_three_updates_per_token(self) -> None:
        """Compare the expanded kernel to direct FP32 matrix updates."""
        rng = np.random.default_rng(12)
        q_BLHK = rng.normal(size=(2, 4, 2, 128)).astype("f")
        k_BLHNK = rng.normal(size=(2, 4, 2, 3, 128)).astype("f")
        v_BLHNV = rng.normal(size=(2, 4, 2, 3, 16)).astype("f")
        decay_BLH = rng.random((2, 4, 2), dtype="f")
        beta_BLHN = rng.random((2, 4, 2, 3), dtype="f")
        state_BHVK = rng.normal(size=(2, 2, 16, 128)).astype("f")
        result_BLHV, final_BHVK = nemo._delta_product(
            mx.array(q_BLHK),
            mx.array(k_BLHNK),
            mx.array(v_BLHNV),
            mx.array(decay_BLH),
            mx.array(beta_BLHN),
            mx.array(state_BHVK),
        )
        expected = []
        for i in range(4):
            state_BHVK = state_BHVK * decay_BLH[:, i, :, None, None]
            for j in range(3):
                k_BHK = _unit(k_BLHNK[:, i, :, j])
                pred_BHV = np.einsum("bhvk,bhk->bhv", state_BHVK, k_BHK)
                error_BHV = v_BLHNV[:, i, :, j] - pred_BHV
                step_BHV = error_BHV * beta_BLHN[:, i, :, j, None]
                state_BHVK += np.einsum("bhv,bhk->bhvk", step_BHV, k_BHK)
            q_BHK = _unit(q_BLHK[:, i]) / 128**0.5
            expected.append(np.einsum("bhvk,bhk->bhv", state_BHVK, q_BHK))
        np.testing.assert_allclose(result_BLHV, np.stack(expected, 1), atol=1e-6)
        np.testing.assert_allclose(final_BHVK, state_BHVK, atol=2e-6)


class DecoderTests(unittest.TestCase):
    def setUp(self) -> None:
        mx.random.seed(121)
        with patch.object(nemo, "PATTERN", "*E"):
            self.model = nemo.NemoChonk(_test_weights())
        self.model.eval()

    def test_cache_and_left_padding(self) -> None:
        prompts = [[1, 8, 6, 9], [3, 5]]
        tokens_BL = mx.array([[1, 8, 6, 9], [0, 0, 3, 5]])
        cache = nemo.Cache()
        pads_B = mx.array([0, 2])
        logits_BLA = self.model(tokens_BL, cache=cache, padding_B=pads_B)
        last_BLA = self.model(mx.array([[5], [3]]), cache=cache, padding_B=pads_B)
        self.assertEqual(cache.offset, 5)
        for i, row in enumerate(prompts):
            ref_BLA = self.model(mx.array([row + [5 if i == 0 else 3]]))
            np.testing.assert_allclose(logits_BLA[i, -1], ref_BLA[0, -2], atol=0.04)
            np.testing.assert_allclose(last_BLA[i, -1], ref_BLA[0, -1], atol=0.04)
        self.assertEqual(
            self.model.generate(prompts, 3),
            [self.model.generate([row], 3)[0] for row in prompts],
        )

    def test_async_drains_and_stops_each_row_at_eos(self) -> None:
        prompts = [[1, 3], [5]]
        # The first row ends at once. The last submission is speculative.
        steps = [
            mx.array([[2], [7]]),
            mx.array([[6], [4]]),
            mx.array([[8], [2]]),
            mx.array([[9], [9]]),
        ]
        logits = [mx.eye(10)[ids_BL] for ids_BL in steps]
        with patch.object(nemo.NemoChonk, "__call__", side_effect=logits) as forward:
            self.assertEqual(self.model.generate(prompts, 9), [[], [7, 4]])
            self.assertEqual(forward.call_count, 4)
        with patch.object(nemo.NemoChonk, "__call__", side_effect=logits) as forward:
            self.assertEqual(self.model.generate(prompts, 1), [[], [7]])
            self.assertEqual(forward.call_count, 1)
        self.assertEqual(self.model.generate(prompts, 0), [[], []])

    def test_reference_logits_and_unsupported_batches_skip_metal(self) -> None:
        self.model._head = Mock(side_effect=AssertionError("Unexpected Metal call"))
        self.model.output_AD = self.model.output_AD.astype(nemo.BF)
        tokens_BL = mx.array([[1, 3, 4]])
        full_BLA = self.model(tokens_BL)
        last_BLA = self.model(tokens_BL, ends_B=mx.array([2]))
        self.assertEqual(full_BLA.dtype, mx.float32)
        np.testing.assert_allclose(full_BLA[:, -1:], last_BLA, atol=1e-5)
        self.model(tokens_BL, cache=nemo.Cache())
        cache = nemo.Cache()
        tokens_BL = mx.ones((17, 1), dtype=mx.int32)
        self.model(tokens_BL, cache=cache)
        weight_AD = cache.wide_output_AD
        assert weight_AD is not None
        self.assertEqual(weight_AD.dtype, mx.float32)
        self.model(tokens_BL, cache=cache)
        self.assertIs(cache.wide_output_AD, weight_AD)
        self.model._head.assert_not_called()

    def test_projection_paths_and_right_padding(self) -> None:
        targets = projections(self.model)
        self.assertEqual(
            [t.path for t in targets],
            [
                "layers.0.attention.wo",
                "layers.0.feed_forward.w2",
                "layers.0.feed_forward.routed_expert_up_proj",
            ],
        )
        prompts = [[1, 8, 6, 9], [3, 5]]
        batch = capture(self.model, targets, prompts, batch_size=2)
        solo = capture(self.model, targets, prompts, batch_size=1)
        for path in batch:
            for actual, expected in zip(batch[path], solo[path], strict=True):
                np.testing.assert_allclose(
                    actual.astype(mx.float32), expected.astype(mx.float32), atol=0.02
                )

    def test_context_limit_includes_cache_and_response(self) -> None:
        with self.assertRaisesRegex(ValueError, "2048"):
            self.model(mx.array([[1]]), cache=nemo.Cache(offset=2048))
        with self.assertRaisesRegex(ValueError, "2048"):
            self.model.generate([[1, 2]], max_tokens=2047)

    def test_mxfp4_gather(self) -> None:
        w = self.model.layers[0].feed_forward.w1_experts
        ids_BLN = mx.array([[[3, 4], [1, 0]], [[0, 3], [7, 8]]], dtype=mx.uint32)
        x_BLNI = mx.random.normal((2, 2, 1, 64)).astype(nemo.BF)
        actual_BLNO = nemo._gather(x_BLNI, w, ids_BLN)
        dense_EOI = mx.dequantize(w["weight"], w["scales"], mode="mxfp4")
        expected_BLNO = mx.einsum(
            "bli,blnoi->blno", x_BLNI[:, :, 0], dense_EOI[ids_BLN]
        )
        np.testing.assert_allclose(
            actual_BLNO.astype(mx.float32), expected_BLNO.astype(mx.float32), atol=0.02
        )


class VocabularyTests(unittest.TestCase):
    def test_tile_geometry(self) -> None:
        weight_AD = mx.zeros((262144, 3072), nemo.BF)
        for batch, groups, depth in [
            (1, 2048, 1),
            (2, 2048, 1),
            (4, 8192, 1),
            (8, 8192, 1),
            (9, 8192, 2),
            (16, 8192, 2),
        ]:
            with self.subTest(batch=batch):
                kernel = Mock(return_value=[mx.zeros((batch, 1, 262144))])
                nemo._vocabulary(kernel, mx.zeros((batch, 1, 3072), nemo.BF), weight_AD)
                args = kernel.call_args.kwargs
                self.assertEqual(args["grid"], (groups * 128, 1, depth))
                self.assertEqual(args["output_shapes"], [(batch, 1, 262144)])
                self.assertEqual(args["output_dtypes"], [mx.float32])
                self.assertEqual(dict(args["template"])["RT"], min(batch, 8))

    def test_disabled_missing_or_unrecognized_kernel(self) -> None:
        weight_AD = mx.zeros((262144, 3072), nemo.BF)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "head.metal"
            with patch.dict(os.environ, HERETIC_MLX_LM_HEAD=""):
                self.assertIsNone(nemo._load_head(weight_AD))
            with patch.dict(os.environ, HERETIC_MLX_LM_HEAD=str(source)):
                self.assertIsNone(nemo._load_head(weight_AD))
                source.write_text("Unknown kernel")
                with self.assertWarnsRegex(UserWarning, "Unknown vocabulary kernel"):
                    self.assertIsNone(nemo._load_head(weight_AD))


def _unit(x_BHK: np.ndarray) -> np.ndarray:
    return x_BHK / np.sqrt(np.sum(x_BHK**2, axis=-1, keepdims=True) + 1e-6)


def _test_weights() -> nemo.Weights:
    """
    Purpose: Build one attention and MoE block with narrow residual streams.
    Input: The current MLX random seed.
    Output: A checkpoint with 12 MXFP4 experts and MXFP8 attention weights.
    """

    def random(*shape: int) -> mx.array:
        return (mx.random.normal(shape) * 0.05).astype(nemo.BF)

    layer = {
        "shortcut_moe_pre_norm.weight": mx.ones((64,), nemo.BF),
        "shortcut_moe_reader.read_logit": random(3),
        "gate.weight": random(12, 64),
        "router_biases": mx.zeros((12,)),
        "routed_expert_down_proj.weight": random(64, 64),
        "routed_expert_up_proj.weight": random(64, 64),
        "routed_expert_norm.weight": mx.ones((64,), nemo.BF),
    }
    for name in ["attention", "ffn"]:
        layer[name + "_norm.weight"] = mx.ones((64,), nemo.BF)
        conn = name + "_connection."
        layer[conn + "reader.read_logit"] = random(3)
        layer[conn + "writer.write_logit"] = random(3)
        layer[conn + "writer.discount.retention_logit"] = random(3)
    for name, shape in {
        "attention.wq": (4096, 64),
        "attention.wk": (256, 64),
        "attention.wv": (256, 64),
        "attention.wo": (64, 4096),
        "shared_experts.w1": (128, 64),
        "shared_experts.w2": (64, 128),
        "experts.w1": (12, 128, 64),
        "experts.w2": (12, 64, 128),
    }.items():
        mode = "mxfp4" if name.startswith("experts.") else "mxfp8"
        packed = mx.quantize(random(*shape), mode=mode)
        layer[name + ".weight"] = packed[0]
        layer[name + ".scales"] = packed[1]
    return {
        "tok_embeddings.weight": random(64, 64),
        "output.weight": random(64, 64),
        "wide_residual_readout.read_logit": random(3),
        "norm.weight": mx.ones((64,), nemo.BF),
        **{"layers.0." + k: v for k, v in layer.items()},
    }
