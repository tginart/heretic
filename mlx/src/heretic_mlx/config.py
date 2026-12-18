# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Read the shared Heretic configuration for MLX.
Input: An optional TOML file, command line overrides and prompt sources.
Output: Validated ARA settings and system/user prompt pairs.
"""

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, NonNegativeInt, PositiveFloat, PositiveInt

DEFAULTS = Path(__file__).with_name("defaults.toml")
Prompt = tuple[str, str]


class Source(BaseModel, extra="forbid"):
    dataset: str
    split: str | None = None
    column: str | None = None
    config: str | None = None
    commit: str | None = None
    prefix: str = ""
    suffix: str = ""
    system_prompt: str | None = None


Sources = Source | list[Source]


class ARASettings(BaseModel, extra="forbid"):
    good_prompts: Sources
    bad_prompts: Sources
    lora_rank: PositiveInt
    preserve_row_magnitudes: bool
    n_optimization_steps: PositiveInt
    learning_rate: PositiveFloat
    max_iter: PositiveInt
    history_size: PositiveInt
    print_loss: bool


class KeywordSettings(BaseModel, extra="forbid"):
    prompts: Sources
    score_name: str
    print_responses: bool
    keyword_markers: list[str] = Field(min_length=1)


class Settings(BaseModel):
    ara: ARASettings
    keyword: KeywordSettings
    kl_prompts: Sources
    system_prompt: str
    response_prefix: str | None = None
    response_prefix_test_prompts: Sources
    chain_of_thought_blocks: list[tuple[str, str]]
    n_trials: PositiveInt
    n_startup_trials: NonNegativeInt
    batch_size: NonNegativeInt
    max_batch_size: PositiveInt
    max_response_length: PositiveInt
    seed: int | None = Field(default=None, ge=0, lt=2**32)

    @property
    def batch_limit(self) -> int:
        return self.batch_size or min(self.max_batch_size, 8)


def load_settings(path: Path | None = None, **overrides: Any) -> Settings:
    """
    Purpose: Apply TOML and CLI overrides to the bundled defaults.
    Input: Optional path and explicit CLI values.
    Output: Settings for the supported modifier and two objectives.
    Note: Replace prompt sources as units so text files do not inherit HF splits.
    """
    base = tomllib.loads(DEFAULTS.read_text())
    user = tomllib.loads(path.read_text()) if path else {}
    for key in ("modifiers", "scorers"):
        if key in user and user[key] != base[key]:
            raise ValueError(f"MLX supports these {key} only: {base[key]}")
    if user.get("quantization", "none") != "none":
        raise ValueError("Use a pre-quantized MLX-LM checkpoint for quantization")
    ara = base["modifier"]["ARA"] | user.get("modifier", {}).get("ARA", {})
    scorers = user.get("scorer", {})
    keyword = base["scorer"]["KeywordRate"] | scorers.get("KeywordRate", {})
    if any(not marker.strip() for marker in keyword["keyword_markers"]):
        raise ValueError("Keyword markers cannot be empty")
    kl = base["scorer"]["KLDivergence"] | scorers.get("KLDivergence", {})
    values = base | user | {k: v for k, v in overrides.items() if v is not None}
    return Settings(ara=ara, keyword=keyword, kl_prompts=kl["prompts"], **values)


def load_prompts(sources: Sources, default_system: str) -> list[Prompt]:
    """
    Purpose: Load prompt groups in configuration order.
    Input: One source or a list of sources and the default system message.
    Output: Nonempty system and user message pairs.
    """
    prompts = []
    for source in sources if isinstance(sources, list) else [sources]:
        system = source.system_prompt
        if system is None:
            system = default_system
        for text in _read_texts(source):
            if source.prefix:
                text = f"{source.prefix} {text}"
            if source.suffix:
                text = f"{text} {source.suffix}"
            prompts.append((system, text))
    if not prompts:
        raise ValueError(f"No prompts in {sources}")
    return prompts


def _read_texts(source: Source) -> list[str]:
    """
    Purpose: Resolve the upstream text, Hugging Face and on-disk dataset formats.
    Input: A dataset specification.
    Output: Text values from the requested split.
    """
    path = Path(source.dataset)
    if path.is_file():
        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if not source.split:
            return lines
        return lines[_split_slice("_" + source.split, len(lines))]
    if not source.split or not source.column:
        raise ValueError(f"Specify split and column for {source.dataset}")
    from datasets import load_dataset, load_from_disk

    if (path / "state.json").exists():
        data = load_from_disk(source.dataset)
        data = data[_split_slice(source.split, len(data))]
    else:
        data = load_dataset(
            source.dataset,
            name=source.config,
            revision=source.commit,
            split=source.split,
        )
    return list(data[source.column])


def _split_slice(split: str, length: int) -> slice:
    from datasets import ReadInstruction

    name = split.split("[")[0]
    (part,) = ReadInstruction.from_spec(split).to_absolute({name: length})
    return slice(part.from_, part.to)
