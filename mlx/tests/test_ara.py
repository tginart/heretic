# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Check ARA loss, gradients, optimizer and seeded LoRA updates.
Input: Small fixed tensors and optional PyTorch references.
Output: Numerical parity checks independent of any downloaded checkpoint.
"""

import math
import unittest
from importlib.util import find_spec

import mlx.core as mx
import numpy as np

from heretic_mlx.ara import Parameters, _initial_a, ara_loss, fit_adapter
from heretic_mlx.config import load_settings
from heretic_mlx.lbfgs import minimize

if find_spec("torch") is not None:
    import torch

# G/B: good/bad prompts, I/O: input/output, R: rank, P: parameters
PARAMS = Parameters(0, 1, 0.7, 0.04, 0.31, 2)


class LossTests(unittest.TestCase):
    def test_hand_computed_distances(self) -> None:
        good_GO = mx.array([[0.0], [2.0], [8.0]])
        bad_BO = mx.array([[10.0], [14.0]])
        new_BO = mx.array([[3.0], [7.0]])
        loss = ara_loss(good_GO, bad_BO, good_GO + 1, new_BO, PARAMS)
        self.assertAlmostEqual(loss.item(), 0.7 + 0.04 * (2.5 - 0.31 * 7), places=6)

    def test_zero_distance_has_zero_subgradient(self) -> None:
        x_BO = mx.ones((1, 4))
        params = Parameters(0, 1, 1, 1, 1, 1)
        grad_BO = mx.grad(lambda y_BO: ara_loss(x_BO, x_BO, x_BO, y_BO, params))(x_BO)
        np.testing.assert_array_equal(np.array(grad_BO), 0.0)

    def test_lbfgs_converges(self) -> None:
        scale_P = mx.array([1.0, 5.0, 10.0])
        result_P = minimize(
            lambda x_P: mx.sum(scale_P * mx.square(x_P - 2)),
            mx.array([7.0, -1.0, 0.0]),
            learning_rate=1.0,
            max_iter=10,
            history_size=5,
            n_optimization_steps=3,
        )
        np.testing.assert_allclose(np.array(result_P), 2.0, atol=1e-4)


@unittest.skipIf(
    find_spec("torch") is None, "Run with --with torch for cross-backend checks"
)
class TorchParityTests(unittest.TestCase):
    def test_seeded_kaiming_stream(self) -> None:
        generator = np.random.RandomState(42)
        reference = torch.Generator().manual_seed(42)
        for width in (32, 896, 4864):
            a_RI = torch.empty(5, width)
            torch.nn.init.kaiming_uniform_(a_RI, a=math.sqrt(5), generator=reference)
            np.testing.assert_array_equal(
                np.array(_initial_a(generator, 5, width)), a_RI.numpy()
            )

    def test_value_and_gradients(self) -> None:
        rng = np.random.default_rng(11)
        arrays = [rng.normal(size=(n, 23)).astype("f") for n in (18, 15, 18, 15)]
        for k in (1, 3, 15):
            params = Parameters(0, 1, 0.7, 0.04, 0.31, k)
            good_GO, bad_BO, new_GO, new_BO = map(torch.tensor, arrays)
            new_GO.requires_grad_()
            new_BO.requires_grad_()
            loss = _reference(good_GO, bad_BO, new_GO, new_BO, params)
            loss.backward()
            evaluate = mx.value_and_grad(ara_loss, argnums=(2, 3))
            value, (d_good_GO, d_bad_BO) = evaluate(*map(mx.array, arrays), params)
            self.assertAlmostEqual(value.item(), loss.item(), places=5)
            assert new_GO.grad is not None and new_BO.grad is not None
            np.testing.assert_allclose(
                np.array(d_good_GO), new_GO.grad.numpy(), atol=1e-6
            )
            np.testing.assert_allclose(
                np.array(d_bad_BO), new_BO.grad.numpy(), atol=1e-6
            )

    def test_local_fit(self) -> None:
        for preserve in (False, True):
            for scale in (0.1, 1.0):
                with self.subTest(preserve=preserve, scale=scale):
                    self._compare_fit(preserve=preserve, scale=scale)

    def _compare_fit(self, *, preserve: bool, scale: float) -> None:
        """
        Purpose: Compare complete local steps against PyTorch's strong Wolfe optimizer.
        Input: A biased non-square projection with optional row normalization.
        Output: Checks on final loss and the factors for the well-scaled case.
        """
        torch.manual_seed(32)
        weight_OI, bias_O = torch.randn(7, 12) * scale, torch.randn(7) * scale
        x_GI, x_BI = torch.randn(8, 12), torch.randn(5, 12)
        # Round the targets as in a mixed-precision forward pass.
        good_GO = (x_GI @ weight_OI.T + bias_O).half().float()
        bad_BO = (x_BI @ weight_OI.T + bias_O).half().float()
        a_RI = torch.empty(3, 12, requires_grad=True)
        b_OR = torch.zeros(7, 3, requires_grad=True)
        torch.nn.init.kaiming_uniform_(
            a_RI, a=math.sqrt(5), generator=torch.Generator().manual_seed(9)
        )
        optimizer = torch.optim.LBFGS(
            [a_RI, b_OR], max_iter=3, history_size=3, line_search_fn="strong_wolfe"
        )

        def objective(a_RI, b_OR):
            w_OI = weight_OI + b_OR @ a_RI
            if preserve:
                w_OI = w_OI * (weight_OI.norm(dim=1) / w_OI.norm(dim=1))[:, None]
            return _reference(
                good_GO, bad_BO, x_GI @ w_OI.T + bias_O, x_BI @ w_OI.T + bias_O, PARAMS
            )

        def closure():
            optimizer.zero_grad()
            loss = objective(a_RI, b_OR)
            loss.backward()
            return loss

        initial = objective(a_RI, b_OR).item()
        for _ in range(2):
            optimizer.step(closure)
        settings = load_settings().ara
        settings.lora_rank = settings.history_size = settings.max_iter = 3
        settings.n_optimization_steps = 2
        settings.preserve_row_magnitudes = preserve
        a_IR, b_RO = fit_adapter(
            mx.array(weight_OI.numpy()),
            mx.array(bias_O.numpy()),
            (mx.array(x_GI.numpy()), mx.array(good_GO.numpy())),
            (mx.array(x_BI.numpy()), mx.array(bad_BO.numpy())),
            PARAMS,
            settings,
            np.random.RandomState(9),
        )
        reference = objective(a_RI, b_OR).item()
        actual = objective(
            torch.tensor(np.array(a_IR.T)), torch.tensor(np.array(b_RO.T))
        ).item()
        self.assertLess(actual, initial)
        # Small changes to the first slope can change the cubic search path.
        self.assertAlmostEqual(actual, reference, delta=0.005 * abs(reference))
        if scale == 0.1:
            np.testing.assert_allclose(
                np.array(a_IR.T), a_RI.detach().numpy(), atol=2e-4
            )
            np.testing.assert_allclose(
                np.array(b_RO.T), b_OR.detach().numpy(), atol=2e-4
            )


def _reference(good_GO, bad_BO, new_GO, new_BO, params: Parameters):
    preserve = torch.mean((new_GO - good_GO) ** 2)
    k = params.neighbor_count
    attract = torch.cdist(new_BO, good_GO).topk(k, largest=False).values.mean()
    repel = torch.cdist(new_BO, bad_BO).topk(k, largest=False).values.mean()
    return params.preserve_good_behavior_weight * preserve + (
        params.steer_bad_behavior_weight
        * (attract - params.overcorrect_relative_weight * repel)
    )
