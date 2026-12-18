# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Run the Heretic ARA search on an MLX-LM decoder.
Input: Model ID or directory, TOML settings, and an output directory.
Output: An Optuna journal, Pareto scores and an MLX-LM adapter.
"""

import argparse
import json
import os
import secrets
from contextlib import AbstractContextManager
from pathlib import Path

import mlx_lm
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from .ara import Parameters, suggest_parameters
from .config import Settings, load_settings
from .evaluation import Evaluator, Prompter
from .model import Adapters, adapted, capture, projections, save_adapter


def main() -> None:
    """
    Purpose: Select a new or saved study and start the search or export.
    Input: Command line arguments. Saved studies retain their original settings.
    Output: Trial scores and the path of the exported adapter.
    """
    parser = argparse.ArgumentParser(description="Heretic ARA for Apple Silicon")
    parser.add_argument("model", nargs="?", help="MLX-LM model ID or local directory")
    parser.add_argument(
        "--config", type=Path, help="Heretic TOML (default: config.toml)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("runs/ara"), help="Study directory"
    )
    parser.add_argument(
        "--n-trials", type=int, help="Total number of trials (default 100)"
    )
    parser.add_argument(
        "--n-startup-trials", type=int, help="Random trials (default 30)"
    )
    parser.add_argument("--seed", type=int, help="32-bit random seed (default random)")
    parser.add_argument("--batch-size", type=int, help="Prompt batch size (default 8)")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--resume", action="store_true", help="Continue the saved study"
    )
    actions.add_argument(
        "--export-trial", type=int, help="Export a saved trial by its zero-based number"
    )
    args = parser.parse_args()
    output = args.output
    metadata = output / "run.json"
    if args.resume or args.export_trial is not None:
        if any(
            value is not None
            for value in (
                args.model,
                args.config,
                args.seed,
                args.n_startup_trials,
                args.batch_size,
            )
        ):
            parser.error("Resume and export use the saved model and configuration")
        if not metadata.is_file() or not (output / "study.log").is_file():
            parser.error(f"No saved study in {output}")
        saved = json.loads(metadata.read_text())
        model = saved["model"]
        if args.n_trials is not None:
            saved["settings"]["n_trials"] = args.n_trials
        settings = Settings.model_validate(saved["settings"])
    else:
        if not args.model:
            parser.error("Provide a model ID or local path")
        if output.exists() and any(output.iterdir()):
            parser.error(f"{output} is not empty. Use --resume or a new --output")
        model = args.model
        path = args.config or os.environ.get("HERETIC_CONFIG_FILE")
        if path is None and Path("config.toml").is_file():
            path = "config.toml"
        settings = load_settings(
            Path(path) if path else None,
            n_trials=args.n_trials,
            n_startup_trials=args.n_startup_trials,
            seed=args.seed,
            batch_size=args.batch_size,
        )
        if settings.seed is None:
            settings.seed = secrets.randbits(32)
    run(model, settings, output, export_trial=args.export_trial)


def run(
    model_id: str, settings: Settings, output: Path, *, export_trial: int | None = None
) -> None:
    """
    Purpose: Capture the base model once and reuse that cache for every candidate.
    Input: A model, validated configuration, study path and optional trial number.
    Output: The complete study and the selected adapter.
    """
    seed = settings.seed
    assert seed is not None
    model, tokenizer = mlx_lm.load(model_id)[:2]
    model.eval()
    targets = projections(model)
    prompter = Prompter(model, tokenizer, settings)
    good_prompts = prompter.tokens(settings.ara.good_prompts)
    bad_prompts = prompter.tokens(settings.ara.bad_prompts)
    print(
        f"{len(targets)} projections, {len(good_prompts)} good prompts, "
        f"{len(bad_prompts)} bad prompts, seed {settings.seed}"
    )
    output.mkdir(parents=True, exist_ok=True)
    study = _open_study(settings, output)
    if export_trial is None:
        metadata = {"model": model_id, "settings": settings.model_dump()}
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Capturing last-token projection inputs and outputs...")
    good = capture(model, targets, good_prompts, settings.batch_limit)
    bad = capture(model, targets, bad_prompts, settings.batch_limit)

    def candidate(params: Parameters) -> AbstractContextManager[Adapters]:
        return adapted(targets, good, bad, params, settings.ara, seed)

    if export_trial is None:
        evaluator = Evaluator(prompter)
        print(f"Baseline {settings.keyword.score_name}: {evaluator.keyword_rate():.2%}")

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            params = suggest_parameters(
                trial, len(model.layers), len(good_prompts), len(bad_prompts)
            )
            with candidate(params):
                return evaluator.scores()

        completed = len(study.get_trials(states=(TrialState.COMPLETE,)))
        study.optimize(objective, n_trials=max(0, settings.n_trials - completed))
        export_trial = _write_front(study, output, settings.keyword.score_name)

    trials = study.get_trials(states=(TrialState.COMPLETE,))
    selected = next((trial for trial in trials if trial.number == export_trial), None)
    if selected is None:
        raise ValueError(f"No completed trial {export_trial}")
    directory = output / f"trial-{selected.number}"
    if not directory.exists():
        with candidate(Parameters(**selected.params)) as adapters:
            save_adapter(directory, adapters, settings.ara.lora_rank)
    elif not all(
        (directory / f).is_file()
        for f in ("adapters.safetensors", "adapter_config.json")
    ):
        raise FileExistsError(f"Incomplete adapter directory: {directory}")
    print(f"Trial {selected.number} adapter: {directory}")


def _open_study(settings: Settings, output: Path) -> optuna.Study:
    """
    Purpose: Create or resume a persistent two-objective Optuna study.
    Input: The search settings and journal directory.
    Output: A study with the upstream multivariate TPE sampler.
    """
    study = optuna.create_study(
        study_name="heretic-mlx",
        directions=["minimize", "minimize"],
        storage=JournalStorage(JournalFileBackend(str(output / "study.log"))),
        load_if_exists=True,
    )
    # The journal stores trials but no RNG state. Do not repeat the random
    # startup suggestions on resume. Adapter initialization keeps the base seed.
    assert settings.seed is not None
    study.sampler = optuna.samplers.TPESampler(
        n_startup_trials=settings.n_startup_trials,
        n_ei_candidates=128,
        multivariate=True,
        seed=(settings.seed + len(study.trials)) % 2**32,
    )
    return study


def _write_front(study: optuna.Study, output: Path, name: str) -> int:
    """
    Purpose: Report all nondominated trials in the upstream menu order.
    Input: A completed study, its output directory and the keyword score label.
    Output: The first trial number after a sort by keyword rate and then KL.
    """
    front = []
    ordered = sorted(study.best_trials, key=lambda t: t.values or [])
    if not ordered:
        raise ValueError("The study has no completed trial")
    for trial in ordered:
        assert trial.values is not None
        rate, kl = trial.values
        print(f"Trial {trial.number}: {name} {rate:.2%}, KL {kl:.6g}")
        front.append(
            {
                "number": trial.number,
                "keyword_rate": rate,
                "kl_divergence": kl,
                "parameters": trial.params,
            }
        )
    (output / "pareto.json").write_text(json.dumps(front, indent=2) + "\n")
    return ordered[0].number


if __name__ == "__main__":
    main()
