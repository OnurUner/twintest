"""TwinTest: the pipeline, one stage at a time.

    python run.py configs/data/<dataset>.yaml [--stage recipes|generate|blindcheck]
    python run.py configs/<experiment>.yaml   [--stage train|score|check|test] [--models guilty_1,innocent_1]

Without --stage a dataset config runs its three stages and an experiment config runs train, score and test, in
order (train and score if it has no `test` section, as the configs of the reference models). A stage whose outputs
exist is skipped (an image, a model or a loss table that exists is never made again; delete it to redo it).

    recipes     the prompt source                -> data/<dataset>/manifest.jsonl, items/<id>/item.json
    generate    the prompts                      -> the published sample and the twins of every prompt (GPU)
    blindcheck  the samples                      -> data/<dataset>/blind_check.json: no model-free property may
                                                    tell the published samples from their twins (CPU)
    train       the dataset + other public data  -> outputs/<experiment>/models/<model>/ (LoRA, train_info.json) (GPU)
    score       the models + the candidates      -> outputs/<experiment>/losses/<model>.npz (GPU)
    check       the losses                       -> outputs/<experiment>/check.json: the dress-rehearsal check (CPU)
    test        the losses                       -> outputs/<experiment>/tests.json and README.md (CPU)

Keyed publication sits between `generate` and `train`: `python -m twintest.keys assign ...` writes a keyed dataset
in which a secret key has chosen the published sample of every prompt (twintest/keys.py). Experiments then name the
keyed dataset's config; of the dataset stages only `blindcheck` applies to it.

Text configs (dataset task chat or math: the generator and the suspects are language models) run the same stages;
their dataset and training stages are in twintest/text/stages.py.

--models limits train and score to the named models (for example one model per cluster job); check and test always
read every loss table.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from twintest.config import DatasetConfig, ExperimentConfig, load_config
from twintest.data import (
    load_other,
    load_recipes,
    make_recipes,
    recaption,
    recipe_subset,
    seed_rule_text,
    training_pairs,
)
from twintest.paths import REPO_ROOT, load_env, repo_path, shown

DATA_STAGES = ("recipes", "generate", "blindcheck")
EXPERIMENT_STAGES = ("train", "score", "check", "test")
STAGES = DATA_STAGES + EXPERIMENT_STAGES
DEFAULT_STAGES = ("train", "score", "test")  # of an experiment; the check runs when asked for


class Log:
    """Prints time-stamped lines and appends them to a log file."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a")

    def __call__(self, message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


# --------------------------------------------------------------------------------------------------------------------
# Dataset stages
# --------------------------------------------------------------------------------------------------------------------
def dataset_readme(data: DatasetConfig, recipes: list) -> str:
    """data/<dataset>/README.md: what the folder holds."""
    n_a = sum(r.split == "A" for r in recipes)
    roles = ", ".join(f"{role}: {ks}" for role, ks in data.twins.items())
    rule = seed_rule_text(data.seeds)
    return "\n".join([
        f"# {data.name}", "",
        f"{len(recipes)} prompts (task `{data.task}`): {n_a} published prompts (split A) and {len(recipes) - n_a} "
        f"unpublished prompts (split B).", "",
        f"Generator: `{json.dumps(data.generator)}`.", "",
        "Every prompt has a published sample and twins made by the same generator call with other seeds: "
        f"published seed = {rule['published']}; seed of twin k = {rule['twin']} (j is the prompt's index)."
        + (f" The seeds come from a secret key with commitment `{rule['key_commitment_sha256']}` (the SHA-256 of "
           "its 64 hexadecimal characters)." if "key_commitment_sha256" in rule else "")
        + f" Twin roles: {roles}.", "",
        "`manifest.jsonl` lists every prompt with its files and seeds; `items/<id>/item.json` holds the same "
        "record beside the files.", "",
        "The published sample of this folder is the first seed's output. If a keyed dataset is made from it "
        "(`python -m twintest.keys assign`), the key decides which stored output of a prompt is published: the keyed "
        "dataset's manifest names it, and `python -m twintest.keys export` of the keyed dataset writes what is "
        "released.", ""])


def stage_recipes(data: DatasetConfig, log) -> None:
    """Reads the prompt source. Writes data/<dataset>/manifest.jsonl, items/<id>/item.json (and source.png for
    edits) and README.md; no sample is generated yet. Next stage: generate."""
    if data.is_text:
        from twintest.text import stages as text_stages

        return text_stages.recipes(data, log)
    if (data.data_dir / "manifest.jsonl").exists():
        log(f"recipes: {data.data_dir}/manifest.jsonl exists, skipped")
        return
    if data.recipe_source is None:
        sys.exit(f"{shown(data.data_dir)}/manifest.jsonl is missing and the config names no prompt source "
                 "(`recipes`); a keyed dataset is written by `python -m twintest.keys assign` (twintest/keys.py)")
    recipes = make_recipes(data.data_dir, data.task, data.recipe_source, dict(data.generator), data.seeds, data.twins,
                           data.limit, data.published)
    (data.data_dir / "README.md").write_text(dataset_readme(data, recipes))
    log(f"recipes: wrote {len(recipes)} prompts to {data.data_dir}")


def stage_generate(data: DatasetConfig, log) -> None:
    """Reads the manifest. Writes published.png and twin_<k>.png of every prompt with the dataset's generator, then
    data/<dataset>/generation.json (settings, software, GPU), which marks the stage as done. Next stage: blindcheck."""
    if data.is_text:
        from twintest.text import stages as text_stages

        return text_stages.generate(data, log)
    import diffusers
    import torch
    import transformers

    from twintest.generators import load_generator
    from twintest.generators.base import generate_images

    marker = data.data_dir / "generation.json"
    if marker.exists():
        log(f"generate: {marker} exists, skipped")
        return
    recipes = load_recipes(data.data_dir)
    t0 = time.time()
    n = generate_images(load_generator(data.generator), recipes, log=log)
    record = {"generator": data.generator, "n_recipes": len(recipes), "n_images_made_in_last_run": n,
              "seconds": round(time.time() - t0), "dtype": "bfloat16", "batch_size": 1,
              "seed_rule": seed_rule_text(data.seeds),
              "versions": {"torch": torch.__version__, "diffusers": diffusers.__version__,
                           "transformers": transformers.__version__, "cuda": torch.version.cuda,
                           "gpu": torch.cuda.get_device_name()},
              "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    marker.write_text(json.dumps(record, indent=1) + "\n")
    log(f"generate: made {n} images")


def stage_blindcheck(data: DatasetConfig, log) -> None:
    """Reads every prompt's samples. Writes data/<dataset>/blind_check.json: can any model-free property tell the
    published samples from their twins? Next stage: train."""
    if data.is_text:
        from twintest.text import stages as text_stages

        return text_stages.blindcheck(data, log)
    from twintest.blindcheck import blind_check

    out = data.data_dir / "blind_check.json"
    if out.exists():
        log(f"blindcheck: {out} exists, skipped")
        return
    recipes = load_recipes(data.data_dir)
    result = blind_check(recipes, data.twins["test"], log=log)
    out.write_text(json.dumps(result, indent=1) + "\n")
    log(f"blindcheck: {result['conclusion']}")


# --------------------------------------------------------------------------------------------------------------------
# Experiment stages
# --------------------------------------------------------------------------------------------------------------------
def train_info(cfg: ExperimentConfig, spec, n_recipe_images: int, n_other: int, recipe_ids: list[str]) -> dict:
    """The record written beside a trained model: what it was trained on and with which seeds."""
    share = n_recipe_images / (n_recipe_images + n_other)
    info = {"model": spec.name, "role": spec.role, "experiment": cfg.name,
            "config": shown(cfg.path), "start_model": cfg.suspect["model"],
            "family": cfg.suspect["family"],
            "trained_on": {"dataset": f"data/{cfg.data.name}", "recipe_images": spec.images, "split": "A",
                           "n_recipe_images": n_recipe_images,
                           "recipe_ids": recipe_ids if spec.recipe_rows is not None else "all of split A",
                           "recipe_rows": spec.recipe_rows, "recipe_seed": spec.recipe_seed,
                           "other_data": shown(cfg.other_data) if n_other else None,
                           "n_other_rows": n_other, "first_other_row": spec.other_skip,
                           "share_of_recipe_images": round(share, 4)},
            "schedule": spec.schedule, "epochs": spec.epochs, "captions": spec.captions, "flip": spec.flip,
            "seeds": {"order": spec.order_seed, "noise": spec.noise_seed, "lora_init": spec.lora_seed},
            "lora_recipe": cfg.train}
    if spec.recipe_first:
        info["trained_on"]["recipe_rule"] = "the first recipe_rows published prompts in manifest order"
    return info


def training_recipes(recipes: list, spec) -> list:
    """The published prompts a model trains on: all of split A, a seeded random subset of recipe_rows of them, or
    (recipe_first) the first recipe_rows in manifest order."""
    if not spec.recipe_first:
        return recipe_subset(recipes, spec.recipe_rows, spec.recipe_seed)
    a = [r for r in recipes if r.split == "A"]
    assert spec.recipe_rows is not None and 0 < spec.recipe_rows <= len(a), \
        f"recipe_first needs 0 < recipe_rows <= {len(a)}, got {spec.recipe_rows}"
    return a[:spec.recipe_rows]


def scored_recipes(recipes: list, spec) -> list:
    """The prompts whose candidates a model's loss table holds: those of the splits in spec.score_on; with
    spec.score_trained_only, split A only where the model trained."""
    scored = [r for r in recipes if r.split in spec.score_on]
    if spec.score_trained_only:
        trained = {r.id for r in training_recipes(recipes, spec)}
        scored = [r for r in scored if r.split != "A" or r.id in trained]
    return scored


def stage_train(cfg: ExperimentConfig, log, only: set | None = None) -> None:
    """Reads the published prompts and the other data. Writes outputs/<experiment>/models/<model>/ for every model
    that has no train_info.json yet: the LoRA weights and train_info.json (what it was trained on, steps, seeds, the
    base model's loss). The base model gets an info file only. Next stage: score."""
    if cfg.data.is_text:
        from twintest.text import stages as text_stages

        return text_stages.train(cfg, log, only)
    from twintest.suspects import load_suspect
    from twintest.suspects.base import train_lora

    recipes = load_recipes(cfg.data.data_dir)
    suspect = None
    for name, spec in cfg.models.items():
        if only is not None and name not in only:
            continue
        folder = cfg.out_dir / "models" / name
        if (folder / "train_info.json").exists():
            log(f"train: {name} exists, skipped")
            continue
        if spec.images is None or spec.same_as or spec.lora:
            folder.mkdir(parents=True, exist_ok=True)
            info = {"model": name, "role": spec.role, "start_model": cfg.suspect.get("model"),
                    "same_as": spec.same_as, "lora": spec.lora}
            (folder / "train_info.json").write_text(json.dumps(info, indent=1) + "\n")
            log(f"train: {name} needs no training ({spec.same_as or spec.lora or 'the base model'})")
            continue
        other = []
        if spec.other_rows:
            other = load_other(cfg.other_data, spec.other_skip + spec.other_rows)[spec.other_skip:]
        trained = training_recipes(recipes, spec)
        pairs = training_pairs(trained, spec.images, other)
        if spec.captions:
            pairs = recaption(pairs, repo_path(spec.captions))
        if suspect is None:
            suspect = load_suspect(cfg.suspect["family"], cfg.suspect["model"],
                                   resolution=cfg.suspect.get("resolution", 512), revision=cfg.suspect.get("revision"))
        info = train_info(cfg, spec, len(pairs) - len(other), len(other), [r.id for r in trained])
        train_lora(suspect, pairs, spec, cfg.train, folder, info, cfg.prompt_window, log)
        suspect.use(None)
        suspect.transformer.delete_adapters(name)
        suspect.transformer.disable_gradient_checkpointing()


def same_dataset(cfg: ExperimentConfig, experiment: str) -> bool:
    """Whether `experiment` (the source of a `same_as` model) scored this experiment's dataset. A loss table measured
    on another dataset must not be reused even if prompt ids and twin numbers agree."""
    path = repo_path("configs") / f"{experiment}.yaml"
    if not path.exists():
        return True
    return ExperimentConfig.load(path).data.name == cfg.data.name


def reusable_losses(cfg: ExperimentConfig, name: str, recipes: list) -> dict | None:
    """The loss table of a `same_as` model, if it was measured on this experiment's dataset with its scoring
    settings (noise levels, noise seeds and draws, candidate order, scoring view) and covers its prompts and
    candidates."""
    from twintest.score import load_losses

    spec = cfg.models[name]
    experiment, _, model = spec.same_as.partition("/")
    path = repo_path("outputs") / experiment / "losses" / f"{model}.npz"
    if not path.exists() or not same_dataset(cfg, experiment):
        return None
    table = load_losses(path)
    sc = cfg.score
    if (str(table["view"]) if "view" in table else None) != sc.get("view"):
        return None
    same = (int(table["noise_seed"]) == sc["noise_seed"] and int(table["order_seed"]) == sc["order_seed"]
            and int(table["noise_draws"]) == sc.get("noise_draws", 1)
            and list(table["sigmas"]) == list(sc["sigmas"]) and list(table["sigma_grid"]) == list(sc["sigma_grid"]))
    wanted = {r.id for r in recipes if r.split in spec.score_on}
    covers = wanted <= set(table["recipe_ids"].tolist()) and set(sc["candidates"]) <= set(table["candidates"])
    if same and covers:
        return table
    return None


def write_losses(path, scored: list, ks: list[int], losses, settings: dict) -> None:
    """A loss table, written under a temporary name and renamed when complete. A table scored in a view carries the
    field `view`, which tells it from a table of the original files."""
    import numpy as np

    from twintest.score import save_losses

    tmp = path.parent / ".partial" / path.name
    save_losses(tmp, scored, ks, losses, settings)
    if settings.get("view") is not None:
        with np.load(tmp) as z:
            fields = {k: z[k] for k in z.files}
        np.savez(tmp, **fields, view=np.array(settings["view"]))
    os.replace(tmp, path)


def stage_score(cfg: ExperimentConfig, log, only: set | None = None) -> None:
    """Reads the models and the candidates. Writes outputs/<experiment>/losses/<model>.npz for every model not
    scored yet: the loss of every candidate at every noise level and noise draw. A `same_as` model reuses the
    losses of its source experiment when the scoring settings match. Next stage: check or test."""
    if cfg.data.is_text:
        from twintest.text import stages as text_stages

        return text_stages.score(cfg, log, only)
    import numpy as np

    from twintest.score import select
    from twintest.suspects import load_suspect
    from twintest.suspects.base import score

    recipes = load_recipes(cfg.data.data_dir)
    ks = list(cfg.score["candidates"])
    out_dir = cfg.out_dir / "losses"
    view = cfg.score.get("view")  # a preprocessing view of twintest/formats.py; None = the files as published
    todo = {}
    for name, spec in cfg.models.items():
        if only is not None and name not in only:
            continue
        path = out_dir / f"{name}.npz"
        if path.exists():
            log(f"score: {name} exists, skipped")
            continue
        scored = scored_recipes(recipes, spec)
        if spec.same_as:
            table = reusable_losses(cfg, name, recipes)
            if table is not None:
                write_losses(path, scored, ks, select(table, [r.id for r in scored], ks), cfg.score)
                log(f"score: {name} copied from {spec.same_as}")
                continue
        folder = None
        if spec.images is not None or spec.lora:
            folder = cfg.model_folder(name)
        todo[name] = (folder, {r.id for r in scored})
    if not todo:
        return
    suspect = load_suspect(cfg.suspect["family"], cfg.suspect["model"], resolution=cfg.suspect.get("resolution", 512),
                           revision=cfg.suspect.get("revision"))
    seeds = cfg.noise_seeds()
    log(f"score: {list(todo)} on {len(recipes)} prompts, noise levels {cfg.score['sigmas']}, {len(seeds)} noise "
        f"draw(s)" + (f", view {view}" if view else ""))
    draws = {name: [] for name in todo}
    for noise_seed in seeds:  # one pass over the candidates per noise draw; the same noise for every model
        args = (suspect, recipes, ks, todo, cfg.score["sigmas"], cfg.score["sigma_grid"], noise_seed,
                cfg.score["order_seed"], cfg.prompt_window, log)
        tokens = score(*args, view) if view is not None else score(*args)
        for name in todo:
            draws[name].append(tokens[name].astype("float64").mean(-1))
    for name, (_, ids) in todo.items():
        scored = [r for r in recipes if r.id in ids]
        write_losses(out_dir / f"{name}.npz", scored, ks, np.concatenate(draws[name], axis=2), cfg.score)
        log(f"score: wrote {out_dir / name}.npz")


def stage_check(cfg: ExperimentConfig, log) -> None:
    """Reads the losses of the innocent and reference models. Writes outputs/<experiment>/check.json: the
    dress-rehearsal check of twintest/planning.py (run it before any guilty model or suspect is tested)."""
    from twintest.analysis import run_check

    if not cfg.test:
        sys.exit(f"{cfg.name} has no `test` section: it trains and scores models that another experiment tests")
    run_check(cfg, log)


def stage_test(cfg: ExperimentConfig, log) -> None:
    """Reads the losses. Writes outputs/<experiment>/tests.json (every test) and README.md (the same as a table).
    Last stage."""
    from twintest.analysis import run_tests

    if not cfg.test:
        sys.exit(f"{cfg.name} has no `test` section: it trains and scores models that another experiment tests")
    run_tests(cfg, log)
    log(f"test: wrote {cfg.out_dir}/README.md")


EXTRAS = {"pipeline": ("torch", "diffusers", "transformers", "peft", "accelerate", "safetensors"),
          "checks": ("lpips", "skimage", "scipy")}  # the optional dependencies of pyproject.toml, by import name


def missing_extra(error: ModuleNotFoundError) -> str | None:
    """The extra of pyproject.toml that provides the package a stage could not import (None: not one of ours)."""
    package = (error.name or "").split(".")[0]
    return next((extra for extra, packages in EXTRAS.items() if package in packages), None)


def default_stages(cfg) -> list[str]:
    """The stages run without --stage: all three of a dataset config; train, score and test of an experiment config
    (train and score when it has no `test` section, as the configs of reference models)."""
    if isinstance(cfg, DatasetConfig):
        return list(DATA_STAGES)
    return [stage for stage in DEFAULT_STAGES if stage != "test" or cfg.test]


# --------------------------------------------------------------------------------------------------------------------
def main() -> None:
    load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="configs/<experiment>.yaml or configs/data/<dataset>.yaml")
    ap.add_argument("--stage", choices=STAGES, help="run only this stage (default: all, skipping finished ones)")
    ap.add_argument("--models", help="comma-separated model names: train and score only these (default: all)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    only = None
    if args.models:
        only = set(args.models.split(","))
        unknown = only - set(getattr(cfg, "models", {}))
        if unknown:
            sys.exit(f"unknown models {sorted(unknown)}")
    is_dataset = isinstance(cfg, DatasetConfig)
    data = cfg if is_dataset else cfg.data
    if is_dataset:
        log = Log(REPO_ROOT / "outputs" / "logs" / f"data_{data.name}.log")
    else:
        log = Log(cfg.out_dir / "logs" / "run.log")
    stages = [args.stage] if args.stage else default_stages(cfg)
    if is_dataset and any(s not in DATA_STAGES for s in stages):
        sys.exit(f"a dataset config has only the stages {DATA_STAGES}")
    if not is_dataset and any(s not in EXPERIMENT_STAGES for s in stages):
        sys.exit(f"an experiment config has only the stages {EXPERIMENT_STAGES}; build its dataset with "
                 f"{cfg.data.name}'s config")
    if is_dataset and (data.data_dir / "roles.jsonl").exists() and stages != ["blindcheck"]:
        log(f"{data.name} is a keyed dataset (made by twintest.keys from its source): only the blind check applies")
        stages = [s for s in stages if s == "blindcheck"]
    log(f"run.py {args.config} stages {stages}")
    for stage in stages:
        try:
            if stage == "recipes":
                stage_recipes(data, log)
            elif stage == "generate":
                stage_generate(data, log)
            elif stage == "blindcheck":
                stage_blindcheck(data, log)
            elif stage == "train":
                stage_train(cfg, log, only)
            elif stage == "score":
                stage_score(cfg, log, only)
            elif stage == "check":
                stage_check(cfg, log)
            elif stage == "test":
                stage_test(cfg, log)
        except ModuleNotFoundError as error:
            extra = missing_extra(error)
            if extra is None:
                raise
            sys.exit(f"the stage `{stage}` needs the package `{error.name}`: pip install -e '.[{extra}]'")
        except FileNotFoundError as error:  # an input that an earlier stage or a data script writes
            sys.exit(f"the stage `{stage}` needs a file that does not exist: {error.filename} "
                     "(the stages and what each one reads are listed in the README)")


if __name__ == "__main__":
    main()
