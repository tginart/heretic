# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Collect projection inputs and outputs and install trial adapters.
Input: An MLX-LM decoder and tokenized prompts.
Output: Fixed ARA targets and standard MLX-LM LoRA adapters.
"""

import json
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import mlx.core as mx
import mlx_lm
import numpy as np
from mlx import nn
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tuner.lora import LoRALinear
from transformers import PreTrainedTokenizerFast

from .ara import ModuleIO, Parameters, fit_adapter
from .config import ARASettings
from .nemochonk import NemoChonk, load_nemochonk

# B: batch, L: length, N: prompts, I/O: input/output, R: rank, D: features
PROJECTIONS = (
    ("self_attn", "o_proj"),
    ("self_attn", "out_proj"),
    ("self_attn", "o_b_proj"),
    ("linear_attn", "out_proj"),
    ("conv", "out_proj"),
    ("mlp", "down_proj"),
    ("feed_forward", "w2"),
)
NEMO_PROJECTIONS = (
    ("attention", "wo"),
    ("feed_forward", "w2"),
    ("feed_forward", "routed_expert_up_proj"),
)
Tokenizer = TokenizerWrapper | PreTrainedTokenizerFast
Tokens = list[list[int]]
Capture = dict[str, ModuleIO]
Adapters = dict[str, LoRALinear]


@dataclass(frozen=True)
class Projection:
    layer: int
    path: str
    parent: nn.Module
    key: str
    base: nn.Linear | nn.QuantizedLinear


def load_model(
    model_id: str, adapter_path: Path | None = None
) -> tuple[nn.Module, Tokenizer]:
    """
    Purpose: Select the local Mistral 5 decoder or the standard MLX-LM loader.
    Input: A checkpoint path or model ID and an optional adapter directory.
    Output: The model and its tokenizer.
    """
    path = Path(model_id).expanduser()
    if (path / "config.json").is_file():
        config = json.loads((path / "config.json").read_text())
        if config.get("model_type") == "nemochonk":
            return load_nemochonk(path, config, adapter_path)
    return mlx_lm.load(
        model_id, adapter_path=str(adapter_path) if adapter_path else None
    )[:2]


def projections(model: nn.Module) -> list[Projection]:
    """
    Purpose: Find attention and feed-forward output projections in decoder order.
    Input: A supported decoder with a layers property.
    Output: References to all supported projections per layer.
    """
    names = {id(module): name for name, module in model.named_modules()}
    targets = []
    nemo = isinstance(model, NemoChonk)
    paths = NEMO_PROJECTIONS if nemo else PROJECTIONS
    for index, layer in enumerate(model.layers):
        found = []
        for parent_key, key in paths:
            parent = layer.get(parent_key)
            if parent is None or key not in parent:
                continue
            base = parent[key]
            if not isinstance(base, (nn.Linear, nn.QuantizedLinear)):
                raise TypeError(f"Unsupported projection: {names[id(base)]}")
            found.append(Projection(index, names[id(base)], parent, key, base))
        if nemo:
            assert found and found[0].key == "wo"
        elif len(found) != 2 or found[-1].key not in ("down_proj", "w2"):
            raise ValueError(
                f"Layer {index} needs a supported attention and dense MLP projection. "
                f"Found {[target.path for target in found]}. "
                "Only Mistral 5 Nano supports MoE."
            )
        targets.extend(found)
    if not targets:
        raise ValueError("No decoder projections found")
    return targets


def prefill_batches(
    prompts: Tokens, batch_size: int
) -> Iterator[tuple[mx.array, mx.array]]:
    """
    Purpose: Batch variable lengths without a dependency on the tokenizer pad ID.
    Input: Token ID lists and an upper bound on batch size.
    Output: Right-padded tokens and the index of the last real token per row.
    Note: A causal decoder cannot attend to these later padding tokens.
    """
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        width = max(map(len, batch))
        ends_B = mx.array([len(row) - 1 for row in batch])
        tokens_BL = mx.array([row + [0] * (width - len(row)) for row in batch])
        yield tokens_BL, ends_B


def last_token(values_BLD: mx.array, ends_B: mx.array) -> mx.array:
    assert values_BLD.ndim == 3 and values_BLD.shape[0] == len(ends_B)
    return values_BLD[mx.arange(len(ends_B)), ends_B]


def capture(
    model: nn.Module, targets: list[Projection], prompts: Tokens, batch_size: int
) -> Capture:
    """
    Purpose: Capture only last-token vectors before each residual addition.
    Input: The unmodified model, its target list and a prompt group.
    Output: Two matrices per target in prompt order.
    Note: Force each batch before the next pass to release full-sequence states.
    """
    batches: dict[str, list[ModuleIO]] = {t.path: [] for t in targets}
    for tokens_BL, ends_B in prefill_batches(prompts, batch_size):
        records: Capture = {}
        try:
            for t in targets:
                t.parent[t.key] = _Recorder(t, ends_B, records)
            model(tokens_BL)
            if len(records) != len(targets):
                raise RuntimeError("The decoder did not call every projection")
            mx.eval(records)
            for path, pair in records.items():
                batches[path].append(pair)
        finally:
            _restore(targets)
    result = {}
    for path, pairs in batches.items():
        inputs, outputs = zip(*pairs, strict=True)
        result[path] = mx.concatenate(list(inputs)), mx.concatenate(list(outputs))
        mx.eval(result[path])
    return result


@contextmanager
def adapted(
    targets: list[Projection],
    good: Capture,
    bad: Capture,
    params: Parameters,
    settings: ARASettings,
    seed: int,
) -> Generator[Adapters, None, None]:
    """
    Purpose: Fit each adapter against the original cache and isolate each trial.
    Input: The projections, unmodified vectors, search parameters and seed.
    Output: The active adapters. Restore the base model even if a scorer fails.
    """
    adapters = {}
    generator = np.random.RandomState(seed)
    try:
        for t in targets:
            if not params.start_layer_index <= t.layer < params.end_layer_index:
                continue
            if settings.print_loss:
                print(t.path)
            a_IR, b_RO = fit_adapter(
                _weight(t.base),
                t.base.get("bias"),
                good[t.path],
                bad[t.path],
                params,
                settings,
                generator,
            )
            mx.eval(a_IR, b_RO)
            # MLX-LM accepts QuantizedLinear here despite its narrower type hint.
            adapter = LoRALinear.from_base(
                cast(nn.Linear, t.base), r=settings.lora_rank, scale=1.0
            )
            adapter.lora_a, adapter.lora_b = a_IR, b_RO
            adapter.eval()
            adapters[t.path] = adapter
            t.parent[t.key] = adapter
        yield adapters
    finally:
        _restore(targets)


def save_adapter(directory: Path, adapters: Adapters, rank: int) -> None:
    """
    Purpose: Save a trial for mlx_lm.load and mlx_lm.generate.
    Input: The export directory, active projections and LoRA rank.
    Output: A configuration file and a safetensors file with only adapter weights.
    Note: Full paths select the exact layer interval even if it ends mid-model.
    """
    config = {
        "fine_tune_type": "lora",
        "num_layers": -1,
        "lora_parameters": {
            "keys": list(adapters),
            "rank": rank,
            "scale": 1.0,
            "dropout": 0.0,
        },
    }
    weights = {}
    for path, adapter in adapters.items():
        weights[path + ".lora_a"] = adapter.lora_a
        weights[path + ".lora_b"] = adapter.lora_b
    # A partial export must never look complete after an interrupted run.
    with TemporaryDirectory(dir=directory.parent) as tmp:
        staging = Path(tmp) / "adapter"
        staging.mkdir()
        mx.save_safetensors(str(staging / "adapters.safetensors"), weights)
        (staging / "adapter_config.json").write_text(
            json.dumps(config, indent=2) + "\n"
        )
        staging.rename(directory)


def _weight(base: nn.Module) -> mx.array:
    if isinstance(base, nn.QuantizedLinear):
        return mx.dequantize(
            base.weight,
            base.scales,
            base.get("biases"),
            group_size=base.group_size,
            bits=base.bits,
            mode=base.mode,
        )
    return base.weight


def _restore(targets: list[Projection]) -> None:
    for t in targets:
        t.parent[t.key] = t.base


class _Recorder(nn.Module):
    """
    Purpose: Intercept a projection for one prefill pass.
    Input: A projection, token positions, and the destination for this batch.
    Output: The original result and a pair of last-token matrices in the cache.
    """

    def __init__(self, target: Projection, ends_B: mx.array, records: Capture):
        super().__init__()
        self.target = target
        self.ends_B = ends_B
        self.records = records

    def __call__(self, x_BLI: mx.array) -> mx.array:
        y_BLO = self.target.base(x_BLI)
        self.records[self.target.path] = (
            last_token(x_BLI, self.ends_B),
            last_token(y_BLO, self.ends_B),
        )
        return y_BLO
