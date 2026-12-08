"""The YAML configs as read-only dataclasses: one dataset config per dataset, one experiment config per experiment.

    configs/data/<dataset>.yaml   prompts, generator, seeds and twin roles of data/<dataset>/
    configs/<experiment>.yaml     the dataset, the suspects' base model, the models to train, how they are scored
                                  and tested; results go to outputs/<experiment>/
Relative paths are taken from the repository root. configs/README.md explains every field with an example.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from twintest.paths import repo_path

IMAGE_TASKS = ("t2i", "edit")
TEXT_TASKS = ("chat", "math")


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    task: str  # "t2i" or "edit" (images), "chat" or "math" (text)
    recipe_source: Path | None  # the prompt source; None when data/<dataset>/manifest.jsonl is written another way
    generator: dict  # {"name": "klein" | "qwen" | "krea", "model": ..., settings ...}
    seeds: dict  # {"published": base, "twin": base}, or {"key_file": path} for keyed seeds (twintest/data.py)
    twins: dict  # role -> twin numbers, e.g. {"test": [1, 2, 3, 4, 5], "innocent": [6], "reference": [7]}
    data_dir: Path
    published: int | None = None  # images: only the first `published` published prompts of the prompt source (and
    #                               every unpublished prompt); None = all
    limit: int | None = None  # only the first `limit` prompts (quick trials)
    text: dict = field(default_factory=dict)  # text datasets: prompt source, number of prompts, sampling settings

    @property
    def is_text(self) -> bool:
        return self.task in TEXT_TASKS

    @classmethod
    def load(cls, path: str | Path) -> DatasetConfig:
        raw = yaml.safe_load(repo_path(path).read_text())
        assert raw["task"] in IMAGE_TASKS + TEXT_TASKS, raw["task"]
        recipe_source = repo_path(raw["recipes"]) if raw.get("recipes") else None
        return cls(name=raw["name"], task=raw["task"], recipe_source=recipe_source,
                   generator=dict(raw["generator"]), seeds=dict(raw["seeds"]),
                   twins={role: list(ks) for role, ks in raw["twins"].items()},
                   data_dir=repo_path(raw.get("data_dir", f"data/{raw['name']}")), published=raw.get("published"),
                   limit=raw.get("limit"),
                   text=dict(raw.get("text", {})))


@dataclass(frozen=True)
class ModelSpec:
    """One model of an experiment. `images` names the samples of the dataset it is trained on (None = the base model
    as it is). The same fields describe image and language models; "images" then means the responses."""

    name: str
    score_on: tuple[str, ...]  # splits whose candidates are scored: ("A",) or ("A", "B")
    images: str | None = None  # "published" (a guilty model), "innocent" (twin 6), "reference" (twin 7), None (base)
    other_rows: int = 0  # how many rows of the other (public) data join the training mix
    other_skip: int = 0  # start after this many rows of the other data
    recipe_rows: int | None = None  # train on only this many of the published prompts (None = all)
    recipe_seed: int = 0  # which ones: the first recipe_rows of default_rng(recipe_seed).permutation of split A
    captions: str | None = None  # a captions file: train with its texts instead of the prompts (re-captioned data)
    flip: bool = False  # mirror each training image left-right with probability 1/2 (text-to-image only)
    schedule: str = "single_pass"  # "single_pass" (one epoch) or "per_epoch" (several epochs)
    epochs: int = 1
    order_seed: int = 0  # order of the training samples
    noise_seed: int = 0  # training noise (image models)
    lora_seed: int = 0  # LoRA initialization
    same_as: str | None = None  # "<experiment>/<model>": use that trained model (and its losses) instead of training
    lora: str | None = None  # a real suspect: the folder of its weights (images: a LoRA; text: a LoRA adapter or a
    #                          fully fine-tuned model); it is scored and tested, not trained
    full_ft: bool = False  # text: full fine-tuning instead of LoRA
    init_from: str | None = None  # continue the training of this model (its adapter, a fresh optimizer)
    transform: str | None = None  # text: a change of the training responses or of the mix (twintest/text/data.py)
    copies_from: str | None = None  # text: the folder of extra generator responses mixed into the training data
    copies_per_recipe: int | None = None  # text: how many of them per prompt
    pipeline: str | None = None  # images: a preprocessing pipeline applied to every training sample
    #                              (twintest/formats.py: JPEG, random resized crop, resize)
    recipe_first: bool = False  # train on the FIRST recipe_rows published prompts instead of a random subset
    score_trained_only: bool = False  # score the published prompts only where the model trained on them

    @property
    def role(self) -> str:
        """base, guilty, innocent or reference (models of a controlled experiment), or suspect (a real test)."""
        if self.lora is not None:
            return "suspect"
        return {None: "base", "published": "guilty", "innocent": "innocent", "reference": "reference"}[self.images]


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    path: Path  # the config file itself
    data: DatasetConfig
    other_data: Path | None  # public data mixed into the training data of every model of this experiment
    suspect: dict  # the base model that suspects fine-tune: {"family": "klein" | "qwen" | "krea" | ..., "model": ...}
    train: dict  # fine-tuning settings: lora_rank, lora_alpha, lr, betas, eps, weight_decay, max_grad_norm, batch_size
    models: dict[str, ModelSpec]
    score: dict  # images: sigmas (noise levels), sigma_grid, noise_seed, noise_draws, order_seed, candidates (twin
    #              numbers scored beside the published sample) and optionally view (a preprocessing view of
    #              twintest/formats.py in which the candidates are scored)
    test: dict  # references, candidates, n_relabelings, seed, alpha (twintest/analysis.py)
    prompt_window: int = 512  # training samples (or prompts) whose text is embedded in one go

    @property
    def out_dir(self) -> Path:
        return repo_path("outputs") / self.name

    def model_folder(self, name: str) -> Path:
        """Where the LoRA of a model lives: the suspect's own folder (lora), the folder of the model it is the same
        as (same_as), or outputs/<experiment>/models/<name>."""
        spec = self.models[name]
        if spec.lora:
            return repo_path(spec.lora)
        if spec.same_as:
            experiment, _, model = spec.same_as.partition("/")
            return repo_path("outputs") / experiment / "models" / model
        return self.out_dir / "models" / name

    def noise_seeds(self) -> list[int]:
        """The scoring noise seed of every noise draw: noise_seed + noise_seed_step * d for d = 0 .. noise_draws - 1."""
        step = self.score.get("noise_seed_step", 100000)
        return [self.score["noise_seed"] + step * d for d in range(self.score.get("noise_draws", 1))]

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        raw = yaml.safe_load(repo_path(path).read_text())
        models = {name: ModelSpec(name=name, **{**spec, "score_on": tuple(spec.get("score_on", ("A", "B")))})
                  for name, spec in raw.get("models", {}).items()}
        cfg = cls(name=raw["name"], description=" ".join(raw["description"].split()), path=repo_path(path),
                  data=DatasetConfig.load(raw["data"]),
                  other_data=repo_path(raw["other_data"]) if raw.get("other_data") else None,
                  suspect=dict(raw.get("suspect", {})), train=dict(raw.get("train", {})), models=models,
                  score=dict(raw.get("score", {})), test=dict(raw.get("test", {})),
                  prompt_window=raw.get("prompt_window", 512))
        if "view" in cfg.score:
            check_score_view(cfg)
        return cfg


def check_score_view(cfg: ExperimentConfig) -> None:
    """A config with `score.view`: the view must be one of twintest/formats.py SCORE_VIEWS (the original files have
    one spelling: no key), and the experiment must score an image dataset."""
    from twintest.formats import SCORE_VIEWS  # here, not at the top: formats reads images, configs do not

    view = cfg.score["view"]
    assert view in SCORE_VIEWS, f"{cfg.path}: unknown score.view {view!r} (twintest/formats.py: {sorted(SCORE_VIEWS)})"
    assert not cfg.data.is_text, f"{cfg.path}: score.view is for image experiments"


def load_config(path: str | Path) -> DatasetConfig | ExperimentConfig:
    """A dataset config (it has a `task`) or an experiment config (it has `data`)."""
    raw = yaml.safe_load(repo_path(path).read_text())
    if "task" in raw:
        return DatasetConfig.load(path)
    return ExperimentConfig.load(path)
