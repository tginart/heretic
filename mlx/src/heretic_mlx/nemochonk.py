# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Run the Mistral 5 Nano lossless MLX text decoder on Apple Silicon.
Input: The local checkpoint with BF16, MXFP8 and MXFP4 tensors.
Output: Token logits, projection inputs and outputs, or greedy completions.
Note: All causal keys fit in the sparse attention budget at up to 2048 tokens.
"""

import hashlib
import json
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import mlx.core as mx
from mlx import nn
from mlx_lm.models.gated_delta import gated_delta_kernel
from transformers import PreTrainedTokenizerFast

# B: batch, L: tokens, T: delta steps, D: model width, C: streams, H: heads
# K/V: key/value width, A: vocabulary, F: conv channels, W: conv width
# E: experts, N: selected experts, I/O: input/output, R: latent width, J: FFN width
PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
LIMIT = 2048
EPS = 1e-5
BF = mx.bfloat16
HEAD_PATH = (
    "~/.local/state/mac-serve-mistral/src/src/plugins/nemochonk/kernels/"
    "lm_head_f32.metal"
)
HEAD_SHA256 = "0b87b375366a8a6e167fcef55c5636d046c70f804bde54b139b53ab4453118df"
HeadKernel = Callable[..., list[mx.array]]
CHAT = (
    "<s>{% for m in messages %}"
    "{% if m.role == 'system' %}[SYSTEM_PROMPT]{{m.content}}[/SYSTEM_PROMPT]"
    '{% elif m.role == "user" %}[MODEL_SETTINGS]{"reasoning_effort": "low"}'
    "[/MODEL_SETTINGS][INST]{{m.content}}[/INST]"
    "{% else %}{{raise_exception('Expected a single user turn')}}{% endif %}"
    "{% endfor %}"
)
Weights = dict[str, mx.array]
State = tuple[mx.array, mx.array]


@dataclass
class Cache:
    """
    Purpose: Keep the state for one batch of autoregressive requests.
    Input: Each block's state and the current sequence length.
    Output: State for the next token and an optional wide-batch FP32 weight.
    """

    offset: int = 0
    states: list[State] = field(default_factory=list)
    wide_output_AD: mx.array | None = None


class NemoChonk(nn.Module):
    """
    Purpose: Expose the 40 decoder blocks for ARA and the output head for scores.
    Input: Text tensors from the 95B checkpoint.
    Output: An MLX model with separate projections for shared and routed experts.
    """

    def __init__(self, weights: Weights):
        super().__init__()
        self.embedding_AD = weights["tok_embeddings.weight"]
        self.layers = []
        for index, kind in enumerate(PATTERN):
            if kind in "M*":
                self.layers.append(_Block(weights, index))
        self.read_C = _read_gate(weights["wide_residual_readout.read_logit"])
        self.norm_D = weights["norm.weight"]
        self.output_AD = weights["output.weight"]
        self._head = _load_head(self.output_AD)
        if self._head is None:
            self.output_AD = self.output_AD.astype(mx.float32)

    def __call__(
        self,
        tokens_BL: mx.array,
        *,
        cache: Cache | None = None,
        padding_B: mx.array | None = None,
        ends_B: mx.array | None = None,
    ) -> mx.array:
        """
        Purpose: Run a full prompt or extend an existing cache.
        Input: Token IDs, optional left pad counts and optional output positions.
        Output: Logits at all positions or one position per prompt.
        """
        batch, length = tokens_BL.shape
        offset = cache.offset if cache else 0
        if offset + length > LIMIT:
            raise ValueError(f"Mistral 5 Nano supports up to {LIMIT} tokens here")
        x_BLD = self.embedding_AD[tokens_BL]
        mask = "causal" if length > 1 else None
        if padding_B is not None:
            positions_L = mx.arange(offset, offset + length)
            keys_T = mx.arange(offset + length)
            valid_BT = keys_T[None, :] >= padding_B[:, None]
            x_BLD = x_BLD * valid_BT[:, offset:, None]
            # A pad query can see itself. It must produce a finite zero vector.
            mask = (keys_T < positions_L[:, None]) & valid_BT[:, None, None, :]
            mask = mask | (keys_T == positions_L[:, None])
        streams_BLCD = mx.broadcast_to(
            x_BLD[:, :, None, :], (batch, length, 3, x_BLD.shape[-1])
        )
        states = []
        for index, block in enumerate(self.layers):
            previous = cache.states[index] if cache and offset else None
            streams_BLCD, state = block(streams_BLCD, previous, mask)
            if cache is not None:
                states.append(state)
        if cache is not None:
            cache.states = states
            cache.offset += length
        if ends_B is not None:
            streams_BLCD = streams_BLCD[mx.arange(batch), ends_B][:, None]
        out_BLD = _read(streams_BLCD, self.read_C, self.norm_D)
        return self._logits(out_BLD, cache)

    def _logits(self, x_BLD: mx.array, cache: Cache | None) -> mx.array:
        """
        Purpose: Use Metal for supported decode batches and preserve FP32 KL scores.
        Input: The final residual readout and an optional generation cache.
        Output: One vocabulary distribution per selected position.
        """
        weight_AD = self.output_AD
        if cache is not None and self._head is not None:
            if len(x_BLD) <= 16 and x_BLD.shape[1] == 1:
                return _vocabulary(self._head, x_BLD, weight_AD)
            if len(x_BLD) > 16:
                # Avoid a 3 GiB conversion on every decode step.
                if cache.wide_output_AD is None:
                    cache.wide_output_AD = weight_AD.astype(mx.float32)
                weight_AD = cache.wide_output_AD
        return x_BLD.astype(mx.float32) @ weight_AD.astype(mx.float32).T

    def generate(self, prompts: list[list[int]], max_tokens: int) -> list[list[int]]:
        """
        Purpose: Decode one batch with one recurrent state per prompt.
        Input: Variable length prompts and the maximum number of new tokens.
        Output: Greedy token IDs up to the first EOS for each row.
        """
        width = max(map(len, prompts))
        if width + max_tokens > LIMIT:
            raise ValueError(f"Prompt and response must fit in {LIMIT} tokens")
        pads = [width - len(row) for row in prompts]
        tokens_BL = mx.array([[0] * pad + row for pad, row in zip(pads, prompts)])
        padding_B = mx.array(pads) if any(pads) else None
        ends_B = mx.full((len(prompts),), width - 1, dtype=mx.int32)
        cache = Cache()
        answers = [[] for _ in prompts]
        done = [False] * len(prompts)
        pending_B = None
        # Submit the next GPU step before the host reads the previous token.
        # One final iteration drains the last result without a new forward pass.
        for index in range(max_tokens + 1):
            next_B = None
            if index < max_tokens:
                logits_BLA = self(
                    tokens_BL, cache=cache, padding_B=padding_B, ends_B=ends_B
                )
                next_B = mx.argmax(logits_BLA[:, 0], axis=-1)
                mx.async_eval(next_B, cache.states)
                tokens_BL = next_B[:, None]
                ends_B = None
            if pending_B is not None:
                step = pending_B.tolist()
                assert isinstance(step, list)
                for i, token in enumerate(step):
                    if token == 2:
                        done[i] = True
                    if not done[i]:
                        answers[i].append(token)
                if all(done):
                    if next_B is not None:
                        mx.eval(next_B, cache.states)
                    break
            pending_B = next_B
        return answers


def load_nemochonk(
    path: Path, config: dict, adapter_path: Path | None = None
) -> tuple[NemoChonk, PreTrainedTokenizerFast]:
    """
    Purpose: Load a local lossless text checkpoint without the vision or draft heads.
    Input: The directory, its config and an optional Heretic adapter.
    Output: A decoder and the checkpoint's Tekken tokenizer with a single-turn template.
    """
    if (
        config.get("hybrid_layer_pattern") != PATTERN
        or config.get("dim") != 3072
        or config.get("head_dim") != 256
        or config.get("n_heads") != 16
        or config.get("n_kv_heads") != 1
        or config.get("dsa", {}).get("topk") != LIMIT
        or config.get("moe", {}).get("num_experts_per_tok") != 10
        or config.get("gdp", {}).get("num_householder") != 3
        or config.get("quantization", {}).get("mode") != "mxfp4"
        or not config.get("converted", {}).get("PackMxfp4RoutedExperts")
    ):
        raise ValueError("Expected the Mistral 5 Nano 95B MLX lossless checkpoint")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(path / "tokenizer.json"),
        chat_template=CHAT,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
    )
    index = json.loads((path / "model.safetensors.index.json").read_text())
    weights = {}
    for filename in sorted(set(index["weight_map"].values())):
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Expected a local safetensors shard: {filename}")
        shard = mx.load(str(path / filename))
        assert isinstance(shard, dict)
        text = {
            k: v
            for k, v in shard.items()
            if k.startswith(
                (
                    "layers.",
                    "norm.",
                    "output.",
                    "tok_embeddings.",
                    "wide_residual_readout.",
                )
            )
            and ".indexer." not in k
        }
        mx.eval(text)
        weights.update(text)
    model = NemoChonk(weights)
    if adapter_path is not None:
        from mlx_lm.tuner.utils import load_adapters

        load_adapters(model, str(adapter_path))
    model.eval()
    mx.eval(model.parameters())
    return model, tokenizer


def _load_head(weight_AD: mx.array) -> HeadKernel | None:
    """
    Purpose: Reuse the local mlx-serve vocabulary kernel on supported hardware.
    Input: The checkpoint output matrix and optional HERETIC_MLX_LM_HEAD path.
    Output: The verified Metal kernel or None for the standard MLX projection.
    Note: Only compile the exact source with the tested argument and tile layout.
    """
    location = os.environ.get("HERETIC_MLX_LM_HEAD", HEAD_PATH)
    if (
        not location
        or weight_AD.dtype != BF
        or weight_AD.shape != (262144, 3072)
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return None
    path = Path(location).expanduser()
    if not path.is_file():
        return None
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != HEAD_SHA256:
        warnings.warn(f"Unknown vocabulary kernel at {path}. Using MLX.", stacklevel=2)
        return None
    kernel = mx.fast.metal_kernel(
        name="heretic_lm_head_f32",
        input_names=["x", "w"],
        output_names=["out"],
        source=source.decode(),
    )
    assert callable(kernel)
    return cast(HeadKernel, kernel)


def _vocabulary(kernel: HeadKernel, x_BLD: mx.array, weight_AD: mx.array) -> mx.array:
    """
    Purpose: Project a single position per row with the mlx-serve Metal kernel.
    Input: BF16 hidden states and the original BF16 vocabulary matrix.
    Output: FP32 logits. Each workgroup processes up to eight prompts at once.
    """
    batch, length, width = x_BLD.shape
    assert length == 1 and 1 <= batch <= 16 and width == weight_AD.shape[1]
    assert x_BLD.dtype == weight_AD.dtype == BF
    vocab = weight_AD.shape[0]
    # Match mlx-serve's matvecTile for large vocabularies.
    sn, tm = (4, 4) if batch <= 2 else (8, 2)
    rt = min(batch, 8)
    rows_per_group = 4 * (32 // sn) * tm
    groups = (vocab + rows_per_group - 1) // rows_per_group
    return kernel(
        inputs=[x_BLD, weight_AD],
        template=[
            ("T", BF),
            ("V", vocab),
            ("D", width),
            ("R", batch),
            ("RT", rt),
            ("SN", sn),
            ("TM", tm),
        ],
        grid=(groups * 128, 1, (batch + rt - 1) // rt),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, 1, vocab)],
        output_dtypes=[mx.float32],
    )[0]


class _Block(nn.Module):
    """
    Purpose: Combine a mixer and its optional dense or expert feed-forward network.
    Input: The sublayer index in the checkpoint pattern.
    Output: One block with two independent read paths for the shortcut MoE.
    """

    def __init__(self, weights: Weights, index: int):
        super().__init__()
        w = _subtree(weights, f"layers.{index}.")
        attn = _subtree(w, "attention.")
        self.attention = _Delta(attn) if PATTERN[index] == "M" else _Attention(attn)
        self.attn_conn = _Connection(w, "attention")
        kind = PATTERN[index + 1 : index + 2]
        if kind == "-":
            w = _subtree(weights, f"layers.{index + 1}.")
            self.feed_forward = _Dense(_subtree(w, "ffn.ffn."))
        elif kind == "E":
            self.feed_forward = _Experts(w)
        else:
            return
        self.ffn_conn = _Connection(w, "ffn")

    def __call__(
        self, streams_BLCD: mx.array, state: State | None, mask: str | mx.array | None
    ) -> tuple[mx.array, State]:
        x_BLD = self.attn_conn.read(streams_BLCD)
        y_BLD, state = self.attention(x_BLD, state, mask)
        mid_BLCD = self.attn_conn.write(streams_BLCD, y_BLD)
        if "feed_forward" not in self:
            return mid_BLCD, state
        shared_BLD = self.feed_forward(self.ffn_conn.read(mid_BLCD))
        if isinstance(self.feed_forward, _Experts):
            routed_BLD = self.feed_forward.routed(streams_BLCD)
            shared_BLD = shared_BLD.astype(mx.float32) + routed_BLD
        return self.ffn_conn.write(mid_BLCD, shared_BLD), state


class _Connection(nn.Module):
    """
    Purpose: Mix three residual streams with learned read, write and retention gates.
    Input: A connection's logits and RMSNorm weights.
    Output: The normalized input or updated streams for a sublayer.
    """

    def __init__(self, w: Weights, name: str):
        super().__init__()
        self.norm_D = w[name + "_norm.weight"]
        conn = _subtree(w, name + "_connection.")
        self.read_C = _read_gate(conn["reader.read_logit"])
        self.write_C = 2 * mx.sigmoid(conn["writer.write_logit"].astype(mx.float32))
        logits_C = conn["writer.discount.retention_logit"].astype(mx.float32)
        self.keep_C = 1 - 0.1 * mx.sigmoid(-logits_C)

    def read(self, streams_BLCD: mx.array) -> mx.array:
        return _read(streams_BLCD, self.read_C, self.norm_D)

    def write(self, streams_BLCD: mx.array, update_BLD: mx.array) -> mx.array:
        return (
            streams_BLCD * self.keep_C[:, None]
            + update_BLD[:, :, None, :] * self.write_C[:, None]
        ).astype(BF)


class _Dense(nn.Module):
    """Apply the two projections and the clamped squared ReLU."""

    def __init__(self, w: Weights):
        super().__init__()
        self.w1 = _linear(w, "w1")
        self.w2 = _linear(w, "w2")

    def __call__(self, x_BLD: mx.array) -> mx.array:
        return self.w2(_relu2(self.w1(x_BLD), routed=False))


class _Experts(_Dense):
    """
    Purpose: Route the pre-attention shortcut through ten of the 512 experts.
    Input: The original streams for routing and the updated streams for the shared FFN.
    Output: Separate routed and shared contributions to the same residual update.
    """

    def __init__(self, w: Weights):
        super().__init__(_subtree(w, "shared_experts."))
        self.read_C = _read_gate(w["shortcut_moe_reader.read_logit"])
        self.norm_D = w["shortcut_moe_pre_norm.weight"]
        self.gate_ED = w["gate.weight"].astype(mx.float32)
        self.bias_E = w["router_biases"]
        self.down_RD = w["routed_expert_down_proj.weight"]
        self.norm_R = w["routed_expert_norm.weight"]
        self.routed_expert_up_proj = _linear(w, "routed_expert_up_proj")
        self.w1_experts = _subtree(w, "experts.w1.")
        self.w2_experts = _subtree(w, "experts.w2.")

    def routed(self, streams_BLCD: mx.array) -> mx.array:
        """
        Purpose: Compute the contribution from the selected experts in latent space.
        Input: The streams before attention.
        Output: One projected vector per token.
        """
        x_BLD = _read(streams_BLCD, self.read_C, self.norm_D)
        ids_BLN, weights_BLN = self._route(x_BLD)
        x_BLR = x_BLD @ self.down_RD.T
        hidden_BLNJ = _gather(x_BLR[..., None, :], self.w1_experts, ids_BLN)
        y_BLNR = _gather(_relu2(hidden_BLNJ, routed=True), self.w2_experts, ids_BLN)
        y_BLR = mx.sum(y_BLNR * weights_BLN[..., None], axis=-2).astype(BF)
        return self.routed_expert_up_proj(mx.fast.rms_norm(y_BLR, self.norm_R, EPS))

    def _route(self, x_BLD: mx.array) -> tuple[mx.array, mx.array]:
        """
        Purpose: Select the ten experts for each token.
        Input: The normalized shortcut input.
        Output: Expert indices and normalized sigmoid weights.
        Note: Router bias affects selection only.
        """
        scores_BLE = mx.sigmoid(x_BLD.astype(mx.float32) @ self.gate_ED.T)
        ids_BLN = mx.argsort(-(scores_BLE + self.bias_E), axis=-1)[..., :10]
        scores_BLN = mx.take_along_axis(scores_BLE, ids_BLN, axis=-1)
        weights_BLN = scores_BLN / scores_BLN.sum(axis=-1, keepdims=True) * 3.16
        return ids_BLN, weights_BLN


class _Delta(nn.Module):
    """
    Purpose: Apply a causal convolution and three gated delta updates per token.
    Input: The 24-head Gated DeltaProduct mixer weights.
    Output: A projection into the residual streams and two cache tensors.
    """

    def __init__(self, w: Weights):
        super().__init__()
        self.qkv_FD = mx.concatenate([w[f"w{p}.weight"] for p in "qkv"])
        self.conv_FW = mx.concatenate([w[f"{p}_conv1d.weight"] for p in "qkv"])
        self.gate = _linear(w, "wo_gate")
        self.decay = _linear(w, "w_decay")
        self.beta = _linear(w, "w_beta")
        self.rate_H = -mx.exp(w["decay.A_log"].astype(mx.float32))
        self.bias_H = w["decay.dt_bias"].astype(mx.float32)
        self.norm_HV = w["o_norm.weight"].reshape(24, 64)
        self.wo = _linear(w, "wo")

    def __call__(
        self, x_BLD: mx.array, state: State | None, mask: str | mx.array | None
    ) -> tuple[mx.array, State]:
        """
        Purpose: Apply the recurrent mixer to real tokens and any zero pad vectors.
        Input: The block input and the previous convolution and matrix states.
        Output: A residual update and the states for the next token.
        """
        batch, length, _ = x_BLD.shape
        if state is None:
            state = (
                mx.zeros((batch, 3, len(self.conv_FW)), BF),
                mx.zeros((batch, 24, 64, 128)),
            )
        history_BWF, memory_BHVK = state
        raw_BLF = mx.concatenate([history_BWF, x_BLD @ self.qkv_FD.T], axis=1)
        conv_BLF = mx.conv1d(
            raw_BLF.astype(mx.float32),
            self.conv_FW[:, :, None].astype(mx.float32),
            groups=len(self.conv_FW),
        )
        q_BLK, k_BLK, v_BLV = mx.split(nn.silu(conv_BLF).astype(BF), [3072, 12288], -1)
        decay_BLH = mx.exp(self.rate_H * nn.softplus(self.decay(x_BLD) + self.bias_H))
        beta_BLH = mx.sigmoid(self.beta(x_BLD).astype(mx.float32))
        out_BLHV, memory_BHVK = _delta_product(
            q_BLK.reshape(batch, length, 24, 128),
            k_BLK.reshape(batch, length, 24, 3, 128),
            v_BLV.reshape(batch, length, 24, 3, 64),
            decay_BLH,
            beta_BLH.reshape(batch, length, 24, 3),
            memory_BHVK,
        )
        gate_BLHV = self.gate(x_BLD).reshape(out_BLHV.shape).astype(mx.float32)
        gated_BLHV = out_BLHV.astype(BF) * nn.silu(gate_BLHV)
        y_BLHV = mx.fast.rms_norm(gated_BLHV, None, EPS) * self.norm_HV
        y_BLD = self.wo(y_BLHV.reshape(batch, length, -1).astype(BF))
        return y_BLD, (mx.contiguous(raw_BLF[:, -3:]), memory_BHVK)


class _Attention(nn.Module):
    """
    Purpose: Use causal multi-query attention while the indexer selects all keys.
    Input: The 16 query heads and one key and value head.
    Output: A projected update and the FP8-rounded key and value cache.
    """

    def __init__(self, w: Weights):
        super().__init__()
        self.wq = _linear(w, "wq")
        self.wk = _linear(w, "wk")
        self.wv = _linear(w, "wv")
        self.wo = _linear(w, "wo")

    def __call__(
        self, x_BLD: mx.array, state: State | None, mask: str | mx.array | None
    ) -> tuple[mx.array, State]:
        batch, length, _ = x_BLD.shape
        q_BHLK = self.wq(x_BLD).reshape(batch, length, 16, 256).swapaxes(1, 2)
        k_BHLK = _round_fp8(self.wk(x_BLD))[:, None]
        v_BHLV = _round_fp8(self.wv(x_BLD))[:, None]
        if state is not None:
            k_BHLK = mx.concatenate([state[0], k_BHLK], axis=2)
            v_BHLV = mx.concatenate([state[1], v_BHLV], axis=2)
        out_BHLV = mx.fast.scaled_dot_product_attention(
            q_BHLK, k_BHLK, v_BHLV, scale=256**-0.5, mask=mask
        )
        y_BLD = self.wo(out_BHLV.swapaxes(1, 2).reshape(batch, length, -1))
        return y_BLD, (k_BHLK, v_BHLV)


def _delta_product(
    q_BLHK: mx.array,
    k_BLHNK: mx.array,
    v_BLHNV: mx.array,
    decay_BLH: mx.array,
    beta_BLHN: mx.array,
    state_BHVK: mx.array,
) -> tuple[mx.array, mx.array]:
    """
    Purpose: Use the MLX-LM gated delta kernel for a rank-three update.
    Input: Queries, three key-value pairs per head, gates and FP32 state.
    Output: The last read per token and the final state.
    Method:
        1. Expand each token into three steps and decay only on the first step.
        2. Apply one update per step. Keep only the third read.
    """
    batch, length, heads, width = q_BLHK.shape
    assert decay_BLH.shape == (batch, length, heads)
    assert beta_BLHN.shape == (batch, length, heads, 3)
    assert state_BHVK.shape == (batch, heads, v_BLHNV.shape[-1], width)
    assert k_BLHNK.shape == (batch, length, heads, 3, width)
    assert v_BLHNV.shape == (batch, length, heads, 3, state_BHVK.shape[-2])
    q_BLHK = _unit(q_BLHK) * width**-0.5
    q_BTHK = mx.repeat(q_BLHK, 3, axis=1)
    k_BTHK = _unit(k_BLHNK.swapaxes(2, 3).reshape(batch, 3 * length, heads, width))
    v_BTHV = v_BLHNV.swapaxes(2, 3).reshape(batch, 3 * length, heads, -1)
    beta_BTH = beta_BLHN.swapaxes(2, 3).reshape(batch, 3 * length, heads)
    ones_BLH = mx.ones_like(decay_BLH)
    g_BTH = mx.stack([decay_BLH, ones_BLH, ones_BLH], axis=2).reshape(beta_BTH.shape)
    y_BTHV, state_BHVK = gated_delta_kernel(
        q_BTHK, k_BTHK, v_BTHV.astype(mx.float32), g_BTH, beta_BTH, state_BHVK
    )
    return y_BTHV[:, 2::3], state_BHVK


def _unit(x_BLHK: mx.array) -> mx.array:
    x_BLHK = x_BLHK.astype(mx.float32)
    return x_BLHK * mx.rsqrt(mx.sum(mx.square(x_BLHK), axis=-1, keepdims=True) + 1e-6)


def _round_fp8(x_BLK: mx.array) -> mx.array:
    """Round each group of 128 KV values with a power-of-two scale."""
    groups_NK = x_BLK.reshape(-1, 128).astype(mx.float32)
    peak_N = mx.max(mx.abs(groups_NK), axis=1, keepdims=True)
    scale_N = 2 ** mx.ceil(mx.log2(mx.where(peak_N == 0, 1.0, peak_N) / 448))
    values_NK = mx.from_fp8(mx.to_fp8(groups_NK / scale_N), dtype=mx.float32)
    return (values_NK * scale_N).reshape(x_BLK.shape).astype(BF)


def _gather(x_BLNI: mx.array, w: Weights, ids_BLN: mx.array) -> mx.array:
    return mx.gather_qmm(
        x_BLNI[..., None, :],
        w["weight"],
        scales=w["scales"],
        rhs_indices=ids_BLN,
        group_size=32,
        bits=4,
        mode="mxfp4",
    ).squeeze(-2)


def _relu2(x_BLJ: mx.array, *, routed: bool) -> mx.array:
    y_BLJ = 16 * mx.tanh(x_BLJ.astype(mx.float32) / 16)
    if routed:
        y_BLJ = y_BLJ.astype(BF)
    return mx.square(mx.maximum(y_BLJ, 0)).astype(BF)


def _read_gate(logits_C: mx.array) -> mx.array:
    return mx.sigmoid(logits_C.astype(mx.float32)).astype(BF).astype(mx.float32)


def _read(streams_BLCD: mx.array, read_C: mx.array, norm_D: mx.array) -> mx.array:
    mix_BLD = mx.sum(streams_BLCD * read_C[:, None], axis=2).astype(BF)
    return mx.fast.rms_norm(mix_BLD, norm_D, EPS)


def _subtree(weights: Weights, prefix: str) -> Weights:
    return {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}


def _linear(w: Weights, name: str) -> nn.Linear | nn.QuantizedLinear:
    """Use the stored weights directly. MLX initializes the small placeholders lazily."""
    weight_OI = w[name + ".weight"]
    if name + ".scales" in w:
        scales_OI = w[name + ".scales"]
        if weight_OI.shape != (scales_OI.shape[0], scales_OI.shape[1] * 8):
            raise ValueError(f"Expected an MXFP8 projection for {name}")
        layer = nn.QuantizedLinear(32, 1, bias=False, mode="mxfp8")
        layer.scales = scales_OI
    else:
        layer = nn.Linear(1, 1, bias=False)
    layer.weight = weight_OI
    return layer
