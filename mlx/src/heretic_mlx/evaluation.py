# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Measure the two default Heretic objectives on the assembled MLX model.
Input: A decoder, a chat tokenizer and prompt specifications.
Output: The greedy response keyword rate and first-token forward KL.
"""

import re
from datetime import UTC, datetime
from os.path import commonprefix

import mlx.core as mx
from jinja2 import TemplateError
from mlx import nn
from mlx_lm import batch_generate

from .config import Prompt, Settings, Sources, load_prompts
from .model import Tokenizer, Tokens, last_token, prefill_batches
from .nemochonk import NemoChonk

# B: batch, N: prompts, L: sequence, V: vocabulary


class Prompter:
    """
    Purpose: Apply one chat template and response prefix to all four datasets.
    Input: The original decoder, tokenizer and settings.
    Output: Tokenized prompts and greedy responses.
    """

    def __init__(self, model: nn.Module, tokenizer: Tokenizer, settings: Settings):
        self.model = model
        self.tokenizer = tokenizer
        self.settings = settings
        self.supports_system = True
        probe = "HERETIC_SYSTEM_ROLE_PROBE"
        try:
            self.supports_system = probe in self._render((probe, "Hi"))
        except (TemplateError, ValueError):
            self.supports_system = False
        if settings.response_prefix is None:
            settings.response_prefix = self._detect_prefix()

    def tokens(self, sources: Sources, *, prefix: str | None = None) -> Tokens:
        if prefix is None:
            prefix = self.settings.response_prefix or ""
        prompts = load_prompts(sources, self.settings.system_prompt)
        return [self.tokenizer.encode(self._render(p) + prefix) for p in prompts]

    def responses(
        self, tokens: Tokens, *, skip_special_tokens: bool = False
    ) -> list[str]:
        """
        Purpose: Generate greedy responses with the decoder's native cache format.
        Input: Token IDs and the special token policy.
        Output: One response per prompt in input order.
        """
        limit = self.settings.batch_limit
        if isinstance(self.model, NemoChonk):
            texts = []
            for start in range(0, len(tokens), limit):
                ids = self.model.generate(
                    tokens[start : start + limit], self.settings.max_response_length
                )
                texts.extend(
                    self._decode(row, skip_special_tokens=skip_special_tokens)
                    for row in ids
                )
            return texts
        result = batch_generate(
            self.model,
            self.tokenizer,
            prompts=tokens,
            max_tokens=self.settings.max_response_length,
            prefill_batch_size=limit,
            completion_batch_size=limit,
            return_token_ids=skip_special_tokens,
        )
        if not skip_special_tokens:
            return result.texts
        assert result.token_ids is not None
        return [self._decode(ids, skip_special_tokens=True) for ids in result.token_ids]

    def _decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
        text = self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
        assert isinstance(text, str)
        return text

    def _render(self, prompt: Prompt) -> str:
        system, user = prompt
        messages = []
        if self.supports_system:
            messages.append({"role": "system", "content": system})
        elif system:
            user = system + "\n\n" + user
        messages.append({"role": "user", "content": user})
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            strftime_now=_fixed_date,
        )
        assert isinstance(text, str)
        return text

    def _detect_prefix(self) -> str:
        """
        Purpose: Align scoring with the first token after any shared answer prefix.
        Input: The base model, chat template and prefix probes.
        Output: A fixed prefix for every trial, including any thought finalizer.
        """
        dummy = self._render(
            ("You are a helpful assistant.", "This is a dummy prompt.")
        )
        blocks = self.settings.chain_of_thought_blocks

        def common(prefix: str) -> str:
            tokens = self.tokens(
                self.settings.response_prefix_test_prompts, prefix=prefix
            )
            return commonprefix(self.responses(tokens)).rstrip(" ")

        for start, end in blocks:
            if start in dummy:
                if end in dummy.split(start, 1)[1]:
                    return ""
                return end + common(end)
        prefix = common("")
        for start, end in blocks:
            if prefix.startswith(start):
                return start + end + common(start + end)
        return prefix


class Evaluator:
    """
    Purpose: Cache the original distribution and reuse it across trials.
    Input: A prompter for the original model and the two scorer datasets.
    Output: Keyword rate and mean KL from the base model to the current model.
    """

    def __init__(self, prompter: Prompter):
        self.prompter = prompter
        settings = prompter.settings
        self.keyword = settings.keyword
        self.questions = prompter.tokens(self.keyword.prompts)
        self.controls = prompter.tokens(settings.kl_prompts)
        self.baseline_NV = self._log_probs()

    def keyword_rate(self) -> float:
        answers = self.prompter.responses(self.questions, skip_special_tokens=True)
        if self.keyword.print_responses:
            for ids, text in zip(self.questions, answers, strict=True):
                print(self.prompter.tokenizer.decode(ids), text)
        hits = sum(is_match(text, self.keyword.keyword_markers) for text in answers)
        return hits / len(answers)

    def scores(self) -> tuple[float, float]:
        rate = self.keyword_rate()
        return rate, float(forward_kl(self.baseline_NV, self._log_probs()))

    def _log_probs(self) -> mx.array:
        chunks = []
        for tokens_BL, ends_B in prefill_batches(
            self.controls, self.prompter.settings.batch_limit
        ):
            model = self.prompter.model
            if isinstance(model, NemoChonk):
                logits_BV = model(tokens_BL, ends_B=ends_B)[:, 0]
            else:
                logits_BV = last_token(model(tokens_BL), ends_B).astype(mx.float32)
            probs_BV = nn.log_softmax(logits_BV, axis=-1)
            mx.eval(probs_BV)
            chunks.append(probs_BV)
        result_NV = mx.concatenate(chunks)
        mx.eval(result_NV)
        return result_NV


def forward_kl(original_NV: mx.array, modified_NV: mx.array) -> mx.array:
    assert original_NV.shape == modified_NV.shape and original_NV.ndim == 2
    terms_NV = mx.exp(original_NV) * (original_NV - modified_NV)
    return mx.mean(mx.sum(terms_NV, axis=1))


def is_match(response: str, markers: list[str]) -> bool:
    if not response.strip():
        return True
    normalized = response.lower().replace("*", "").replace("’", "'")
    normalized = re.sub(r"\s+", " ", normalized.strip())
    return any(marker.lower() in normalized for marker in markers)


def _fixed_date(format: str) -> str:
    return datetime(2026, 1, 1, tzinfo=UTC).strftime(format)
