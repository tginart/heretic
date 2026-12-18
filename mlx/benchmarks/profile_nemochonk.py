# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Profile the Mistral 5 Nano router, expert projections and delta recurrence.
Input: A completed Heretic study with its checkpoint, adapter and prompt sources.
Output: Median wall time for each set of calls in a prefill and a decode step.
Note: The stages overlap. Do not add the times or treat them as GPU trace events.
"""

import argparse
import json
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx

from heretic_mlx import nemochonk as nemo
from heretic_mlx.config import Settings
from heretic_mlx.evaluation import Prompter
from heretic_mlx.model import load_model

# B: batch, L: tokens, A: vocabulary
Calls = list[Callable[[], object]]


def main() -> None:
    """
    Purpose: Replay the actual layer inputs for a single evaluation batch.
    Input: The saved study, optional batch size and measurement count.
    Output: Timings for the selected adapter. This program does not edit the study.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study", type=Path, help="Directory with run.json and pareto.json"
    )
    parser.add_argument(
        "--batch-size", type=int, help="Prompt count (default: saved batch size)"
    )
    parser.add_argument(
        "--repeats", type=int, default=9, help="Timed replays per stage"
    )
    args = parser.parse_args()
    saved = json.loads((args.study / "run.json").read_text())
    settings = Settings.model_validate(saved["settings"])
    batch = settings.batch_limit if args.batch_size is None else args.batch_size
    if batch < 1 or args.repeats < 1:
        parser.error("Batch size and repeats must be positive")
    best = json.loads((args.study / "pareto.json").read_text())[0]
    model, tokenizer = load_model(
        saved["model"], args.study / f"trial-{best['number']}"
    )
    if not isinstance(model, nemo.NemoChonk):
        parser.error("Expected a Mistral 5 Nano MLX study")
    prompter = Prompter(model, tokenizer, settings)
    prompts = prompter.tokens(settings.keyword.prompts)[:batch]
    width = max(map(len, prompts))
    padding_B = mx.array([width - len(row) for row in prompts])
    tokens_BL = mx.array([[0] * (width - len(row)) + row for row in prompts])
    cache = nemo.Cache()
    for phase in ("prefill", "decode"):
        print(f"{phase}  tokens {tokens_BL.shape}")
        tokens_BL = _profile(model, tokens_BL, padding_B, cache, args.repeats)


def _profile(
    model: nemo.NemoChonk,
    tokens_BL: mx.array,
    padding_B: mx.array,
    cache: nemo.Cache,
    repeats: int,
) -> mx.array:
    """
    Purpose: Record one forward pass, then replay each stage in isolation.
    Input: A padded batch and the cache for the next model call.
    Output: Greedy tokens for the next step. Print median times per stage.
    Method:
        1. Retain the arguments for every layer without a per-layer GPU barrier.
        2. Restore the original functions before the first replay.
        3. Force all the stage outputs with one GPU barrier per replay.
    """
    stages = {
        "expert router": (nemo._Experts, "_route"),
        "expert matrix products": (nemo, "_gather"),
        "full routed branch": (nemo._Experts, "routed"),
        "gated delta kernel": (nemo, "gated_delta_kernel"),
        "delta with preparation": (nemo, "_delta_product"),
        "full recurrent mixer": (nemo._Delta, "__call__"),
    }
    calls: dict[str, Calls] = {name: [] for name in stages}
    ends_B = mx.full((len(tokens_BL),), tokens_BL.shape[1] - 1, dtype=mx.int32)
    with ExitStack() as stack:
        for name, (owner, key) in stages.items():
            wrapped = _record(getattr(owner, key), calls[name])
            stack.enter_context(patch.object(owner, key, wrapped))
        logits_BLA = model(tokens_BL, padding_B=padding_B, ends_B=ends_B, cache=cache)
        next_BL = mx.argmax(logits_BLA, axis=-1)
        mx.eval(next_BL, cache.states)
    for name, group in calls.items():
        assert group, name
        mx.eval([call() for call in group])
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            mx.eval([call() for call in group])
            samples.append((perf_counter() - start) * 1000)
        print(f"{name:25} {len(group):2} calls  {median(samples):8.3f} ms")
    return next_BL


def _record(function: Callable, calls: Calls) -> Callable:
    def record(*args: object, **kwargs: object) -> object:
        calls.append(lambda: function(*args, **kwargs))
        return function(*args, **kwargs)

    return record


if __name__ == "__main__":
    main()
