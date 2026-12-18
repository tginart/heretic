# SPDX-License-Identifier: AGPL-3.0-or-later
# Adapted from Heretic's modifiers/ara.py (Philipp Emanuel Weidmann et al.).
"""
Purpose: Fit one independent arbitrary-rank ablation adapter per projection.
Input: Frozen projection weights and the last-token vectors of two prompt sets.
Output: MLX-LM LoRA matrices in input-by-rank and rank-by-output order.
"""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import optuna

from .config import ARASettings
from .lbfgs import minimize

# G/B: good/bad prompts, N/M: vector counts, I/O: input/output, R: rank
# K: neighbors, P: flattened adapter parameters
ModuleIO = tuple[mx.array, mx.array]


@dataclass(frozen=True)
class Parameters:
    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int


def suggest_parameters(
    trial: optuna.Trial, layers: int, good_count: int, bad_count: int
) -> Parameters:
    """
    Purpose: Reproduce the six upstream Optuna distributions in the same order.
    Input: The trial, model depth, and prompt counts.
    Output: A nonempty layer interval and the local loss parameters.
    """
    return Parameters(
        trial.suggest_int("start_layer_index", 0, layers // 2),
        trial.suggest_int("end_layer_index", layers // 2 + 1, layers),
        trial.suggest_float("preserve_good_behavior_weight", 0.0, 1.0),
        trial.suggest_float("steer_bad_behavior_weight", 0.0001, 1.0, log=True),
        trial.suggest_float("overcorrect_relative_weight", 0.0, 1.3),
        trial.suggest_int("neighbor_count", 1, min(15, good_count, bad_count)),
    )


def fit_adapter(
    weight_OI: mx.array,
    bias_O: mx.array | None,
    good: ModuleIO,
    bad: ModuleIO,
    params: Parameters,
    settings: ARASettings,
    generator: np.random.RandomState,
) -> tuple[mx.array, mx.array]:
    """
    Purpose: Fit the two LoRA matrices with all original inputs held fixed.
    Input: The projection, cached vectors, trial settings and CPU generator.
    Output: A pair of float32 MLX-LM adapter weights.
    Note: Heretic applies row normalization only inside the local objective.
    """
    outputs, inputs = weight_OI.shape
    rank = settings.lora_rank
    a_RI = _initial_a(generator, rank, inputs)
    b_OR = mx.zeros((outputs, rank))
    initial_P = mx.concatenate([a_RI.flatten(), b_OR.flatten()])

    def unpack(flat_P: mx.array) -> tuple[mx.array, mx.array]:
        split = rank * inputs
        return flat_P[:split].reshape(rank, inputs), flat_P[split:].reshape(
            outputs, rank
        )

    good_GI, good_GO = (v.astype(mx.float32) for v in good)
    bad_BI, bad_BO = (v.astype(mx.float32) for v in bad)
    assert good_GI.shape == (len(good_GO), inputs) and good_GO.shape[1] == outputs
    assert bad_BI.shape == (len(bad_BO), inputs) and bad_BO.shape[1] == outputs
    # The captured output can have lower precision and can include the bias.
    x_NI = mx.concatenate([good_GI, bad_BI])
    weight_OI = weight_OI.astype(mx.float32)
    product_NO = x_NI @ weight_OI.T
    norms_O = mx.linalg.norm(weight_OI, axis=1)
    mx.eval(x_NI, product_NO, norms_O, good_GO, bad_BO)

    def objective(flat_P: mx.array) -> mx.array:
        a_RI, b_OR = unpack(flat_P)
        new_NO = product_NO + (x_NI @ a_RI.T) @ b_OR.T
        if settings.preserve_row_magnitudes:
            effective_O = mx.linalg.norm(weight_OI + b_OR @ a_RI, axis=1)
            new_NO = new_NO * (norms_O / effective_O)
        if bias_O is not None:
            new_NO = new_NO + bias_O.astype(mx.float32)
        return ara_loss(
            good_GO, bad_BO, new_NO[: len(good_GO)], new_NO[len(good_GO) :], params
        )

    result_P = minimize(
        objective,
        initial_P,
        learning_rate=settings.learning_rate,
        max_iter=settings.max_iter,
        history_size=settings.history_size,
        n_optimization_steps=settings.n_optimization_steps,
        print_loss=settings.print_loss,
    )
    a_RI, b_OR = unpack(result_P)
    # Use the same layout during scoring as after a safetensors round trip.
    return mx.contiguous(a_RI.T), mx.contiguous(b_OR.T)


def _initial_a(generator: np.random.RandomState, rank: int, inputs: int) -> mx.array:
    """
    Purpose: Match upstream CPU Kaiming uniform with a = sqrt(5) for a given seed.
    Input: The trial's MT19937 stream and the A matrix shape.
    Output: The initial float32 adapter matrix in PyTorch layout.
    Note: PyTorch uses the low 24 bits of each draw for float32 samples.
    """
    draws_RI = generator.randint(0, 2**32, size=(rank, inputs), dtype=np.uint32)
    uniform_RI = (draws_RI & 0xFFFFFF).astype(np.float32) / 2**24
    return mx.array((2 * uniform_RI - 1) * np.float32(inputs**-0.5))


def ara_loss(
    good_GO: mx.array,
    bad_BO: mx.array,
    new_good_GO: mx.array,
    new_bad_BO: mx.array,
    params: Parameters,
) -> mx.array:
    """
    Purpose: Preserve each good vector and steer each bad vector.
    Input: Original and modified projection outputs, plus the trial parameters.
    Output: A scalar loss. Both neighbor sets use the original outputs.
    """
    assert good_GO.shape == new_good_GO.shape and bad_BO.shape == new_bad_BO.shape
    preserve = mx.mean(mx.square(new_good_GO - good_GO))
    attract = _mean_distance(new_bad_BO, good_GO, params.neighbor_count)
    repel = _mean_distance(new_bad_BO, bad_BO, params.neighbor_count)
    return params.preserve_good_behavior_weight * preserve + (
        params.steer_bad_behavior_weight
        * (attract - params.overcorrect_relative_weight * repel)
    )


def _mean_distance(query_NO: mx.array, reference_MO: mx.array, k: int) -> mx.array:
    """
    Purpose: Average the Euclidean distances to the k nearest reference vectors.
    Input: Queries, references, and the neighbor count.
    Output: A scalar with a zero subgradient at exact matches, as in torch.cdist.
    Method: Rank via a Gram matrix. Compute the selected distances by subtraction.
    Note: This avoids an N by M by O tensor and cancellation at self matches.
    """
    assert query_NO.shape[1] == reference_MO.shape[1] and 1 <= k <= len(reference_MO)
    # The squared norm of the query is constant along each row.
    scores_NM = mx.sum(mx.square(reference_MO), axis=1) - 2 * (
        query_NO @ reference_MO.T
    )
    indices_NK = mx.argpartition(mx.stop_gradient(scores_NM), k - 1, axis=1)[:, :k]
    diff_NKO = query_NO[:, None, :] - reference_MO[indices_NK]
    squared_NK = mx.sum(mx.square(diff_NKO), axis=-1)
    zero_NK = squared_NK == 0
    safe_NK = mx.where(zero_NK, 1.0, squared_NK)
    return mx.mean(mx.where(zero_NK, 0.0, mx.sqrt(safe_NK)))
