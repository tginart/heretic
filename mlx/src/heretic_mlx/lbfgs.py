# SPDX-License-Identifier: AGPL-3.0-or-later
# Adapted from torch.optim.lbfgs. See PYTORCH_LICENSE.txt.
"""
Purpose: Minimize a local ARA objective with L-BFGS and a strong Wolfe line search.
Input: An MLX scalar function and its initial parameter vector.
Output: The final parameter vector. Only line search scalars leave the device.
"""

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import mlx.core as mx

# P: flat parameters of one adapter
Objective = Callable[[mx.array], mx.array]
Evaluation = Callable[[mx.array], tuple[mx.array, mx.array]]
Pair = tuple[mx.array, mx.array, mx.array]
GRAD_TOL = 1e-7
CHANGE_TOL = 1e-9


@dataclass(frozen=True)
class _Point:
    step: float
    loss: float
    slope: float
    grad_P: mx.array


def minimize(
    objective: Objective,
    x_P: mx.array,
    *,
    learning_rate: float,
    max_iter: int,
    history_size: int,
    n_optimization_steps: int,
    print_loss: bool = False,
) -> mx.array:
    """
    Purpose: Match the outer steps and inner iteration limits of torch.optim.LBFGS.
    Input: The loss, initial parameters, and optimizer settings for one module.
    Output: The updated parameters.
    Note: Each outer step resets the evaluation budget but retains curvature data.
    """
    evaluate = mx.value_and_grad(objective)
    history: deque[Pair] = deque(maxlen=history_size)
    first = True
    for step in range(n_optimization_steps):
        value, grad_P = evaluate(x_P)
        mx.eval(value, grad_P)
        loss = float(value)
        if print_loss:
            print(f"  Step {step + 1}: {loss:.6g}")
        budget = max_iter * 5 // 4 - 1
        for _ in range(max_iter):
            norm = float(mx.max(mx.abs(grad_P)))
            if not math.isfinite(norm) or not math.isfinite(loss):
                raise FloatingPointError("Non-finite ARA loss or gradient")
            if norm <= GRAD_TOL:
                return x_P
            direction_P = _direction(grad_P, history)
            slope = float(grad_P @ direction_P)
            if slope > -CHANGE_TOL:
                return x_P
            initial = learning_rate
            if first:
                initial /= max(1.0, float(mx.sum(mx.abs(grad_P))))
                first = False
            origin = _Point(0.0, loss, slope, grad_P)
            point, used = _search(evaluate, x_P, direction_P, origin, initial, budget)
            budget -= used
            delta_P = point.step * direction_P
            x_P = x_P + delta_P
            diff_P = point.grad_P - grad_P
            curvature = diff_P @ delta_P
            max_change = mx.max(mx.abs(delta_P))
            mx.eval(x_P, diff_P, curvature, max_change)
            if float(curvature) > 1e-10:
                history.append((delta_P, diff_P, curvature))
            loss, grad_P = point.loss, point.grad_P
            if budget <= 0 or float(max_change) <= CHANGE_TOL:
                break
            if abs(loss - origin.loss) < CHANGE_TOL:
                break
    return x_P


def _direction(grad_P: mx.array, history: deque[Pair]) -> mx.array:
    """
    Purpose: Apply the inverse Hessian estimate with the L-BFGS two-loop recursion.
    Input: The gradient and recent pairs of parameter and gradient differences.
    Output: A descent direction.
    """
    q_P = -grad_P
    if not history:
        return q_P
    coefficients = []
    for delta_P, diff_P, curvature in reversed(history):
        alpha = (delta_P @ q_P) / curvature
        coefficients.append(alpha)
        q_P = q_P - alpha * diff_P
    _, last_P, curvature = history[-1]
    q_P = q_P * (curvature / (last_P @ last_P))
    for delta_P, diff_P, curvature in history:
        beta = (diff_P @ q_P) / curvature
        q_P = q_P + (coefficients.pop() - beta) * delta_P
    return q_P


def _search(
    evaluate: Evaluation,
    x_P: mx.array,
    direction_P: mx.array,
    origin: _Point,
    initial: float,
    budget: int,
) -> tuple[_Point, int]:
    """
    Purpose: Find a step that gives sufficient decrease and satisfies strong curvature.
    Input: A ray from the current point, the trial step, and the evaluation budget.
    Output: The accepted point and the number of calls to the objective.
    Method: Expand the interval, then refine its endpoints with cubic interpolation.
    """

    def probe(step: float) -> _Point:
        value, grad_P = evaluate(x_P + step * direction_P)
        slope = grad_P @ direction_P
        mx.eval(value, grad_P, slope)
        return _Point(step, float(value), float(slope), grad_P)

    def sufficient(point: _Point) -> bool:
        return point.loss <= origin.loss + 1e-4 * point.step * origin.slope

    limit = -0.9 * origin.slope
    left = origin
    right = probe(initial)
    used = 1
    while used <= budget:
        if not sufficient(right) or (used > 2 and right.loss >= left.loss):
            break
        if abs(right.slope) <= limit:
            return right, used
        if right.slope >= 0:
            break
        lower = right.step + 0.01 * (right.step - left.step)
        step = _interpolate(left, right, lower, 10 * right.step)
        left, right = right, probe(step)
        used += 1
    else:
        left = origin

    low, high = (left, right) if left.loss <= right.loss else (right, left)
    near_edge = False
    norm = float(mx.max(mx.abs(direction_P)))
    while used <= budget:
        a, b = sorted((low.step, high.step))
        if (b - a) * norm < CHANGE_TOL:
            break
        step = _interpolate(low, high, a, b)
        margin = 0.1 * (b - a)
        close = min(step - a, b - step) < margin
        if close and (near_edge or step <= a or step >= b):
            step = min(b - margin, max(a + margin, step))
            close = False
        near_edge = close
        point = probe(step)
        used += 1
        if not sufficient(point) or point.loss >= low.loss:
            high = point
            continue
        if abs(point.slope) <= limit:
            return point, used
        if point.slope * (high.step - low.step) >= 0:
            high = low
        low = point
    return low, used


def _interpolate(left: _Point, right: _Point, lower: float, upper: float) -> float:
    """
    Purpose: Estimate the minimum of the cubic through two values and two slopes.
    Input: Two line search points and the permitted interval.
    Output: The bounded step, or the interval midpoint for a degenerate cubic.
    """
    if left.step > right.step:
        left, right = right, left
    width = right.step - left.step
    if width:
        d = left.slope + right.slope - 3 * (right.loss - left.loss) / width
        discriminant = d * d - left.slope * right.slope
        if discriminant >= 0 and math.isfinite(discriminant):
            root = math.sqrt(discriminant)
            denominator = right.slope - left.slope + 2 * root
            if denominator:
                step = right.step - width * (right.slope + root - d) / denominator
                return min(upper, max(lower, step))
    return (lower + upper) / 2
