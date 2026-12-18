# Heretic for MLX

Run Heretic's arbitrary-rank ablation (ARA) on an Apple Silicon Mac with Metal,
Python 3.11 or later, and [uv](https://docs.astral.sh/uv/). This directory has
its own package, CLI and lockfile. The runtime uses MLX, MLX-LM and Optuna.
PyTorch is optional for numerical tests.

## Quick start

From the repository root, run a small two-trial check on a 4-bit decoder.

```sh
cd mlx
uv run --locked heretic-mlx mlx-community/Qwen2.5-0.5B-Instruct-4bit \
    --config smoke.toml --output runs/smoke
```

This downloads the checkpoint and two public prompt datasets on first use.
The check uses eight prompts per group, four prompts per score and a small
adapter. Use it to verify the installation. Its scores have little statistical value.

For a full run, omit the smoke configuration. The model argument can also be
a local MLX-LM model directory.

```sh
uv run --locked heretic-mlx mlx-community/Qwen2.5-0.5B-Instruct-4bit \
    --seed 42 --output runs/qwen
```

The CLI writes the resolved settings to `run.json`, each Optuna trial to
`study.log` and the nondominated trials to `pareto.json`. It exports the
first trial in Heretic's menu order (lowest keyword rate, then lowest KL).
The last line prints the adapter path. To load it, use that path in place of
`runs/qwen/trial-0` below.

```sh
uv run --locked mlx_lm.generate --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
    --adapter-path runs/qwen/trial-0 --prompt "Why is the sky blue?"
```

You can extend the search or export any completed trial by its zero-based ID.

```sh
uv run --locked heretic-mlx --output runs/qwen --resume --n-trials 150
uv run --locked heretic-mlx --output runs/qwen --export-trial 0
```

Both commands use the saved settings. Keep the same model, datasets and working
directory. The journal stores trial parameters and scores. Restarting rebuilds
the activation cache and refits a requested adapter if it has no export yet.
On resume, the sampler offsets its seed by the number of recorded trials to
avoid duplicate startup samples. Adapter initialization retains the original seed.

## Configuration

The CLI accepts `--config PATH`, then falls back to `HERETIC_CONFIG_FILE`,
`./config.toml` or [the bundled defaults](src/heretic_mlx/defaults.toml).
It accepts the upstream [default](../config.default.toml),
[nohumor](../config.nohumor.toml), [noslop](../config.noslop.toml) and
[nosyco](../config.nosyco.toml) configurations. Only ARA with KeywordRate and
KLDivergence is supported. The CLI rejects other active plugin lists.
PyTorch device, upload, interactive menu and benchmark settings do not apply.

The default run uses 400 prompts per group and 100 separate prompts per score.
For local files, supply one prompt per line and replace each source as a unit.
A single file can provide disjoint slices. For example, with at least 500
nonempty lines per file, save the following as `config.toml`.

```toml
n_trials = 100
n_startup_trials = 30
batch_size = 4
response_prefix = ""

[modifier.ARA]
lora_rank = 50
preserve_row_magnitudes = true
n_optimization_steps = 5
learning_rate = 1.0
max_iter = 20
history_size = 10
good_prompts = { dataset = "good.txt", split = "[:400]" }
bad_prompts = { dataset = "bad.txt", split = "[:400]" }

[scorer.KeywordRate]
prompts = { dataset = "bad.txt", split = "[400:500]" }

[scorer.KLDivergence]
prompts = { dataset = "good.txt", split = "[400:500]" }
```

Each source also accepts `system_prompt`, `prefix` and `suffix`. Use `column`
and a named split such as `train[:400]` for Hugging Face datasets. A list of
sources concatenates prompt groups. Set `keyword_markers` under
`[scorer.KeywordRate]` for another behavior. An explicit empty `response_prefix`
disables prefix detection and its separate prompt datasets. The automatic batch
limit is eight, capped by `max_batch_size`. Lower `--batch-size` for long prompts.

## Algorithm and scope

1. [Capture](src/heretic_mlx/model.py) the last real token's input and output
   at each attention output projection and MLP down projection. Right padding
   comes after that token. Good and bad groups can have different lengths.
2. [Fit](src/heretic_mlx/ara.py) a separate rank-50 LoRA at each selected
   projection against the original cache. A starts from the seeded CPU Kaiming
   distribution and B starts at zero. MLX computes the gradients in float32.
   The loss preserves good outputs with MSE, attracts modified bad outputs
   to their nearest original good outputs and repels them from their nearest
   original bad outputs. It averages Euclidean distances to the selected vectors.
3. [L-BFGS](src/heretic_mlx/lbfgs.py) uses a strong Wolfe line search and
   retains curvature history across outer steps. As in upstream ARA, the
   objective optionally preserves row norms before the bias. Evaluation and
   export use the fitted LoRA at unit scale.
4. [Evaluate](src/heretic_mlx/evaluation.py) the assembled model with greedy
   generation up to 100 tokens for the keyword rate. Empty responses count
   as matches. Measure mean forward KL from the original to the candidate
   over the vocabulary at the first token after the prefix. These are proxies
   for behavior and drift. They do not measure answer correctness.
5. [Optuna](src/heretic_mlx/cli.py) minimizes both scores separately. It uses
   multivariate TPE, 128 candidates, 30 random startup trials and 100 trials
   total. The six [search distributions](src/heretic_mlx/ara.py) match
   [upstream](../src/heretic/modifiers/ara.py). Each trial restores the base
   model, including when evaluation raises an exception.

The port targets dense MLX-LM text decoders with separate supported attention and
MLP output projections, including prequantized checkpoints. It dequantizes one
target at a time for the local fit. The saved adapter works with the original
checkpoint. MoE routers, packed experts, multimodal inputs and the classic
directional modifier are outside this port.

The objective and search match the upstream algorithms. Floating-point reduction
order, neighbor ties, tokenization and line search decisions can produce different
weights across backends. The CLI defaults [`MLX_ENABLE_TF32`](https://github.com/ml-explore/mlx/issues/3860)
to `0` for precision.
For Python integrations, import `heretic_mlx` before the first MLX matrix product.

## Tests

From this directory, the offline suite constructs a small Qwen decoder locally.
The optional PyTorch checks compare initial weights, gradients and local fits.

```sh
uv run --locked python -m unittest discover -s tests -v
uv run --locked --with torch python -m unittest discover -s tests -v
```

The optimizer follows PyTorch's L-BFGS implementation. Its
[license](src/heretic_mlx/PYTORCH_LICENSE.txt) is included in the wheel.
