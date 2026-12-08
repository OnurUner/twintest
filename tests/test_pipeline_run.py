"""The image stages of run.py end to end on a tiny dataset: recipes, generate (a fake generator), blindcheck, train
and score (a tiny random FLUX.2 [klein] suspect), with outputs/ redirected to a temporary folder (CPU, no download)."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import sys
import tempfile
import unittest
import warnings
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_support import CHECKS_EXTRA, has_checks, require_pipeline  # noqa: E402

require_pipeline()  # the rest of this module needs PyTorch and the model libraries

import torch  # noqa: E402
from pipeline_fixtures import QUIET, read_json, recipe_source, tiny_klein, write_image  # noqa: E402

PUBLIC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PUBLIC_ROOT))
import run  # noqa: E402
import twintest.config as tconfig  # noqa: E402
import twintest.generators as tgenerators  # noqa: E402
import twintest.suspects as tsuspects  # noqa: E402
from twintest import blindcheck, paths  # noqa: E402
from twintest.config import DatasetConfig, ExperimentConfig, ModelSpec  # noqa: E402
from twintest.data import Recipe, load_recipes, published_seed, twin_seed, write_jsonl  # noqa: E402
from twintest.generators.base import Generator, generate_images, image_jobs  # noqa: E402
from twintest.score import load_losses, save_losses, select  # noqa: E402
from twintest.suspects import base as sbase  # noqa: E402
from twintest.suspects.base import TextEncoder  # noqa: E402

SCORE = {"sigmas": [0.5, 0.75], "sigma_grid": [0.25, 0.5, 0.75, 0.9], "noise_seed": 46000000, "noise_draws": 2,
         "order_seed": 4242, "candidates": [1, 2]}
TWINS = {"test": [1, 2], "innocent": [6], "reference": [7]}
HAVE_CHECKS = has_checks()  # the blind check's image features need the checks extra (scipy, scikit-image)


def setUpModule():
    warnings.filterwarnings("ignore", message="Already found a `peft_config` attribute")


# --------------------------------------------------------------------------------------------------------------------
# A fake generator: one 512 px random image per seed, drawn from that seed
# --------------------------------------------------------------------------------------------------------------------
def seed_image(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (512, 512, 3), dtype=np.uint8)


class FakeEncoder(TextEncoder):
    def load(self):
        pass

    def free(self):
        pass

    def embed(self, text, source):
        return torch.tensor([float(len(text))])


class FakeGenerator(Generator):
    """Records every call; its image depends on the seed only."""

    name = "fake"
    prompt_window = 3
    device = "cpu"

    def __init__(self, settings=None, device="cpu"):
        self.calls = []
        self.module = torch.nn.Linear(1, 1)

    def text_encoder(self):
        return FakeEncoder()

    def condition_key(self, text, source):
        return text

    def denoiser(self):
        return self.module

    def generate(self, cond, source, seed):
        self.calls.append((seed, cond))
        return seed_image(seed)


class TestGenerateImages(unittest.TestCase):
    def test_seeds_files_and_resume(self):
        """Every image is made from its own seed with its recipe's conditioning; existing images are not made again."""
        with tempfile.TemporaryDirectory() as tmp:
            recipes = load_recipes_of(Path(tmp), n=4)
            jobs = image_jobs(recipes)
            self.assertEqual(len(jobs), 4 * 5)
            self.assertEqual([seed for _, seed, _ in jobs[:5]],
                             [published_seed(10000, 0)] + [twin_seed(1000000, 0, k) for k in (1, 2, 6, 7)])
            recipes[1].published.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(seed_image(recipes[1].published_seed)).save(recipes[1].published)
            gen = FakeGenerator()
            made = generate_images(gen, recipes, log=QUIET)
            self.assertEqual(made, 4 * 5 - 1)
            self.assertNotIn(recipes[1].published_seed, [s for s, _ in gen.calls])
            for _, seed, path in jobs:
                np.testing.assert_array_equal(np.asarray(Image.open(path)), seed_image(seed))
            conds = {}
            for (seed, cond), (r, s, _) in zip(gen.calls, [j for j in jobs if j[2] != recipes[1].published],
                                               strict=True):
                self.assertEqual(seed, s)
                conds.setdefault(r.id, set()).add(float(cond))
            self.assertTrue(all(len(c) == 1 for c in conds.values()))
            self.assertEqual(generate_images(FakeGenerator(), recipes, log=QUIET), 0)


def load_recipes_of(root: Path, n: int) -> list[Recipe]:
    from twintest.data import make_recipes

    return make_recipes(root / "d", "t2i", recipe_source(root, n=n), {}, {"published": 10000, "twin": 1000000}, TWINS)


# --------------------------------------------------------------------------------------------------------------------
# Helpers of run.py
# --------------------------------------------------------------------------------------------------------------------
def flat_recipes(n: int = 40) -> list[Recipe]:
    return [Recipe(f"{j:04d}", j, "A" if j % 3 else "B", "t2i", "", None, Path("x"), 0, (), {}, {}) for j in range(n)]


class TestRecipeChoice(unittest.TestCase):
    def test_defaults(self):
        """By default a model trains on recipe_subset of split A and is scored on the splits in score_on."""
        from twintest.data import recipe_subset

        rec = flat_recipes()
        for rows, seed in ((None, 0), (5, 1650), (12, 3650), (0, 0)):
            for score_on in (("A",), ("A", "B"), ("B",)):
                spec = ModelSpec(name="m", score_on=score_on, images="published", recipe_rows=rows, recipe_seed=seed)
                self.assertEqual(run.training_recipes(rec, spec), recipe_subset(rec, rows, seed))
                self.assertEqual(run.scored_recipes(rec, spec), [r for r in rec if r.split in score_on])

    def test_first_rows_and_trained_only(self):
        """recipe_first takes the first published prompts; score_trained_only scores split A only where trained."""
        rec = flat_recipes()
        a = [r for r in rec if r.split == "A"]
        spec = ModelSpec(name="m", score_on=("A", "B"), images="published", recipe_rows=7, recipe_first=True,
                         score_trained_only=True)
        self.assertEqual(run.training_recipes(rec, spec), a[:7])
        self.assertEqual(run.scored_recipes(rec, spec), [r for r in rec if r in a[:7] or r.split == "B"])
        with self.assertRaises(AssertionError):
            run.training_recipes(rec, ModelSpec(name="m", score_on=("A",), recipe_rows=None, recipe_first=True))

    def test_train_info(self):
        """train_info records the share of published samples, the seeds and, only when used, the first-rows rule."""
        cfg = mock.Mock(name="cfg")
        cfg.name, cfg.path, cfg.suspect = "e", PUBLIC_ROOT / "configs" / "e.yaml", {"model": "m", "family": "klein"}
        cfg.data.name, cfg.other_data, cfg.train = "d", PUBLIC_ROOT / "data" / "o", {"lr": 1}
        spec = ModelSpec(name="g", score_on=("A", "B"), images="published", other_rows=1224, order_seed=4,
                         noise_seed=5, lora_seed=6)
        info = run.train_info(cfg, spec, 216, 1224, ["0000"])
        self.assertEqual(info["trained_on"]["share_of_recipe_images"], 0.15)
        self.assertEqual(info["trained_on"]["recipe_ids"], "all of split A")
        self.assertEqual((info["config"], info["trained_on"]["other_data"]), ("configs/e.yaml", "data/o"))
        self.assertEqual(info["seeds"], {"order": 4, "noise": 5, "lora_init": 6})
        self.assertNotIn("recipe_rule", info["trained_on"])
        first = ModelSpec(name="g", score_on=("A",), images="published", recipe_rows=2, recipe_first=True)
        info = run.train_info(cfg, first, 2, 0, ["0000", "0001"])
        self.assertEqual(info["trained_on"]["recipe_ids"], ["0000", "0001"])
        self.assertIn("recipe_rule", info["trained_on"])


# --------------------------------------------------------------------------------------------------------------------
# The whole image pipeline on a tiny dataset
# --------------------------------------------------------------------------------------------------------------------
class Redirect:
    """repo_path with outputs/ and configs/ inside a temporary folder (everything else as usual)."""

    def __init__(self, root: Path):
        self.root = root

    def __call__(self, p):
        p = Path(p).expanduser()
        if p.is_absolute():
            return p
        if p.parts and p.parts[0] in ("outputs", "configs"):
            return self.root / p
        return paths.REPO_ROOT / p

    def patches(self):
        return [mock.patch.object(tconfig, "repo_path", self), mock.patch.object(run, "repo_path", self),
                mock.patch.object(sbase, "repo_path", self),
                mock.patch.object(tsuspects, "load_suspect", lambda *a, **k: tiny_klein()),
                mock.patch.object(tgenerators, "load_generator", lambda *a, **k: FakeGenerator()),
                mock.patch.object(torch.cuda, "get_device_name", lambda *a: "cpu"),
                mock.patch.object(blindcheck, "Pool", SerialPool),
                mock.patch.object(blindcheck, "lpips_matrices", fake_lpips),
                mock.patch.object(blindcheck, "clip_scores", fake_clip)]


class SerialPool:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, items, chunksize=1):
        return [fn(x) for x in items]


def fake_lpips(recipes, ks, log=print):
    m = len(ks) + 1 + int(recipes[0].source is not None)
    x = np.full((len(recipes), m, m), 0.3)
    x[:, np.arange(m), np.arange(m)] = 0.0
    return x


def fake_clip(recipes, ks, log=print):
    return np.full((len(recipes), len(ks) + 1), 0.2)


def write_experiment(root: Path, name: str, models: dict, score: dict | None = None) -> Path:
    exp = {"name": name, "description": f"tiny experiment {name}", "data": str(root / "data.yaml"),
           "other_data": str(root / "other"), "suspect": {"family": "klein", "model": "tiny"},
           "train": {"lora_rank": 4, "lora_alpha": 4, "lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8,
                     "weight_decay": 1e-4, "max_grad_norm": 1.0, "batch_size": 2},
           "models": models, "score": score or SCORE, "test": {}}
    path = root / "configs" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(exp, sort_keys=False))  # the model order is the training order
    return path


GUILTY = {"images": "published", "other_rows": 2, "order_seed": 1, "noise_seed": 100, "lora_seed": 3}
MODELS = {
    "base": {"score_on": ["A", "B"]},
    "guilty_1": GUILTY,
    "innocent_1": {**GUILTY, "images": "innocent", "score_on": ["A"]},
    "reference_1": {"images": "reference", "other_rows": 2, "schedule": "per_epoch", "epochs": 2, "order_seed": 5,
                    "noise_seed": 200, "lora_seed": 6},
    "guilty_continued": {"images": "published", "other_rows": 2, "init_from": "tiny/guilty_1", "order_seed": 7,
                         "noise_seed": 300, "lora_seed": 3},
}


class TestImagePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmpdir.name)
        source = recipe_source(root, n=4)
        data = {"name": "tiny_data", "task": "t2i", "recipes": str(source), "data_dir": str(root / "tiny_data"),
                "generator": {"name": "fake"}, "seeds": {"published": 6000000, "twin": 7000000}, "twins": TWINS}
        (root / "data.yaml").write_text(yaml.safe_dump(data))
        write_jsonl(root / "other" / "manifest.jsonl",
                    [{"id": f"{i:06d}", "index": i, "task": "t2i", "prompt": f"other {i}",
                      "target": str(write_image(root / "other" / f"{i}.png", 900 + i))} for i in range(3)])
        write_experiment(root, "tiny", MODELS)
        write_experiment(root, "tiny_reuse", {
            "base": {"score_on": ["A", "B"]},
            "guilty_1": {"images": "published", "same_as": "tiny/guilty_1"},
            "reference_1": {"images": "reference", "same_as": "tiny/reference_1", "score_on": ["A"]}})
        write_experiment(root, "tiny_view", {"guilty_1": {"images": "published", "same_as": "tiny/guilty_1"}},
                         score={**SCORE, "view": "jpeg75"})
        cls.redirect = Redirect(root)
        cls.log = []
        with ExitStack() as stack:
            for p in cls.redirect.patches():
                stack.enter_context(p)
            cls.data = DatasetConfig.load(root / "data.yaml")
            run.stage_recipes(cls.data, cls.log.append)
            run.stage_generate(cls.data, cls.log.append)
            if HAVE_CHECKS:
                run.stage_blindcheck(cls.data, cls.log.append)
            cls.cfgs = {}
            for name in ("tiny", "tiny_reuse", "tiny_view"):
                cfg = cls.cfgs[name] = ExperimentConfig.load(root / "configs" / f"{name}.yaml")
                run.stage_train(cfg, cls.log.append)
                run.stage_score(cfg, cls.log.append)
        cls.recipes = load_recipes(root / "tiny_data")

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def table(self, experiment: str, model: str) -> dict:
        return load_losses(self.root / "outputs" / experiment / "losses" / f"{model}.npz")

    def test_dataset_stages(self):
        """recipes writes the manifest and README; generate makes every image from its own seed."""
        self.assertEqual(len(self.recipes), 4)
        readme = (self.root / "tiny_data" / "README.md").read_text()
        for fact in ("4 prompts", "2 published prompts", "2 unpublished prompts", "6000000 + j", "7000000 + 100 j + k"):
            self.assertIn(fact, readme)
        for _, seed, path in image_jobs(self.recipes):
            np.testing.assert_array_equal(np.asarray(Image.open(path)), seed_image(seed))
        gen = read_json(self.root / "tiny_data" / "generation.json")
        self.assertEqual((gen["n_recipes"], gen["n_images_made_in_last_run"]), (4, 20))
        self.assertEqual(gen["seed_rule"], {"published": "6000000 + j", "twin": "7000000 + 100 j + k"})

    @unittest.skipUnless(HAVE_CHECKS, CHECKS_EXTRA)
    def test_blindcheck_stage(self):
        """blindcheck writes the dataset's blind_check.json over the published sample and the test twins."""
        check = read_json(self.root / "tiny_data" / "blind_check.json")
        self.assertEqual(check["settings"]["candidates"], ["published", "twin_1", "twin_2"])

    def test_dataset_stages_skip_and_refuse(self):
        """Finished dataset stages are skipped; without a manifest and a prompt source the recipes stage stops."""
        log = []
        with ExitStack() as stack:
            for p in self.redirect.patches():
                stack.enter_context(p)
            run.stage_recipes(self.data, log.append)
            run.stage_generate(self.data, log.append)
            if HAVE_CHECKS:
                run.stage_blindcheck(self.data, log.append)
        self.assertEqual(sum("exists, skipped" in line for line in log), 2 + HAVE_CHECKS)
        empty = DatasetConfig(**{**self.data.__dict__, "recipe_source": None, "data_dir": self.root / "nothing"})
        with self.assertRaises(SystemExit):
            run.stage_recipes(empty, QUIET)
        self.assertFalse((self.root / "nothing").exists())

    def test_loss_tables(self):
        """Every model has a table of (prompts, published + twins 1-2, 2 noise levels x 2 draws) losses."""
        for name, spec in self.cfgs["tiny"].models.items():
            t = self.table("tiny", name)
            n = 2 if spec.score_on == ("A",) else 4
            self.assertEqual(t["losses"].shape, (n, 3, 4), name)
            self.assertTrue(np.isfinite(t["losses"]).all(), name)
            self.assertEqual(t["candidates"].tolist(), [0, 1, 2])
            self.assertEqual((int(t["noise_seed"]), int(t["noise_draws"]), int(t["order_seed"])),
                             (46000000, 2, 4242))
            self.assertNotIn("view", t)
        self.assertFalse(np.array_equal(self.table("tiny", "guilty_continued")["losses"],
                                        self.table("tiny", "guilty_1")["losses"]))
        self.assertFalse((self.root / "outputs" / "tiny" / "losses" / ".partial" / "base.npz").exists())

    def test_every_model_matches_a_fresh_single_model_run(self):
        """Evaluations 2 d, 2 d + 1 of each table equal that model scored alone with draw d's seed, bit for bit."""
        cfg = self.cfgs["tiny"]
        with ExitStack() as stack:
            for p in self.redirect.patches():
                stack.enter_context(p)
            for d, seed in enumerate(cfg.noise_seeds()):
                self.assertEqual(seed, 46000000 + 100000 * d)
                for name, spec in cfg.models.items():
                    folder = None if spec.images is None else cfg.model_folder(name)
                    ids = {r.id for r in run.scored_recipes(self.recipes, spec)}
                    alone = sbase.score(tiny_klein(), self.recipes, [1, 2], {name: (folder, ids)}, SCORE["sigmas"],
                                        SCORE["sigma_grid"], seed, 4242, 512, log=QUIET)[name]
                    np.testing.assert_array_equal(self.table("tiny", name)["losses"][:, :, 2 * d:2 * d + 2],
                                                  alone.astype("float64").mean(-1), err_msg=f"{name}, draw {d}")

    def test_training_records(self):
        """train_info.json says what each model was trained on; models without training get a short record."""
        models = self.root / "outputs" / "tiny" / "models"
        g = read_json(models / "guilty_1" / "train_info.json")
        self.assertEqual((g["role"], g["trained_on"]["n_recipe_images"], g["trained_on"]["n_other_rows"]),
                         ("guilty", 2, 2))
        self.assertEqual(g["trained_on"]["share_of_recipe_images"], 0.5)
        self.assertEqual(g["seeds"], {"order": 1, "noise": 100, "lora_init": 3})
        self.assertEqual(g["optimizer_steps"], 2)
        self.assertEqual(read_json(models / "reference_1" / "train_info.json")["optimizer_steps"], 4)
        self.assertEqual(read_json(models / "base" / "train_info.json")["role"], "base")
        continued = read_json(models / "guilty_continued" / "train_info.json")
        self.assertEqual((continued["init_from"]["model"], continued["optimizer_steps"]), ("tiny/guilty_1", 2))
        reuse = read_json(self.root / "outputs" / "tiny_reuse" / "models" / "guilty_1" / "train_info.json")
        self.assertEqual(reuse["same_as"], "tiny/guilty_1")

    def test_the_suspect_revision_reaches_load_suspect(self):
        """The train and score stages load the base model at the revision the config names (or at none)."""

        class Loaded(Exception):
            pass

        def load_suspect(*args, **kwargs):
            raise Loaded(kwargs.get("revision"))

        for revision in ("abc123", None):
            suspect = {**self.cfgs["tiny"].suspect, **({"revision": revision} if revision else {})}
            cfg = dataclasses.replace(self.cfgs["tiny"], name=f"tiny_revision_{revision}", suspect=suspect)
            for stage in (run.stage_train, run.stage_score):
                with ExitStack() as stack:
                    for p in self.redirect.patches():
                        stack.enter_context(p)
                    stack.enter_context(mock.patch.object(tsuspects, "load_suspect", load_suspect))
                    with self.assertRaises(Loaded) as cm:
                        stage(cfg, QUIET)
                self.assertEqual(cm.exception.args[0], revision, stage.__name__)

    def test_reused_tables_are_copies(self):
        """A same_as model on the same dataset with the same scoring settings gets its source's losses, row for row."""
        self.assertTrue(any("guilty_1 copied from tiny/guilty_1" in line for line in self.log))
        src = self.table("tiny", "guilty_1")
        np.testing.assert_array_equal(self.table("tiny_reuse", "guilty_1")["losses"], src["losses"])
        ref = self.table("tiny_reuse", "reference_1")
        a = [r.id for r in self.recipes if r.split == "A"]
        self.assertEqual(ref["recipe_ids"].tolist(), a)
        np.testing.assert_array_equal(ref["losses"], select(self.table("tiny", "reference_1"), a, [1, 2]))

    def test_a_view_is_scored_afresh(self):
        """A table of the original files is never reused in a scoring view: the model is scored in the view."""
        self.assertFalse(any("tiny_view" in line and "copied" in line for line in self.log))
        t = self.table("tiny_view", "guilty_1")
        self.assertEqual(str(t["view"]), "jpeg75")
        self.assertEqual(t["losses"].shape, (4, 3, 4))
        self.assertFalse(np.array_equal(t["losses"], self.table("tiny", "guilty_1")["losses"]))

    def test_finished_models_are_skipped(self):
        """A second train and score finds every model folder and table and loads no suspect."""
        log = []
        with ExitStack() as stack:
            for p in self.redirect.patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch.object(tsuspects, "load_suspect",
                                                  side_effect=AssertionError("nothing should be loaded")))
            cfg = self.cfgs["tiny"]
            run.stage_train(cfg, log.append)
            run.stage_score(cfg, log.append)
        self.assertEqual(sum("exists, skipped" in line for line in log), 2 * len(cfg.models))


class TestLossReuse(unittest.TestCase):
    """run.reusable_losses: the guard that decides whether a same_as model's table may be copied."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.root = Path(self.tmp.name)
        for name in ("d1", "d2"):
            (root / f"{name}.yaml").write_text(yaml.safe_dump({"name": name, "task": "t2i", "generator": {},
                                                               "seeds": {}, "twins": TWINS,
                                                               "data_dir": str(root / name)}))
        self.recipes = [Recipe(f"r{j}", j, "AB"[j % 2], "t2i", "", None, Path("x"), 0, (), {}, {}) for j in range(4)]
        self.redirect = Redirect(root)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, name: str, data: str, score: dict, models: dict) -> ExperimentConfig:
        path = write_experiment(self.root, name, models, score)
        raw = yaml.safe_load(path.read_text())
        raw["data"] = str(self.root / f"{data}.yaml")
        path.write_text(yaml.safe_dump(raw, sort_keys=False))
        return ExperimentConfig.load(path)

    def source_table(self, settings: dict, ks=(1, 2), view: str | None = None, n: int = 4):
        path = self.root / "outputs" / "src" / "losses" / "g.npz"
        losses = np.random.default_rng(0).normal(size=(n, 1 + len(ks), 4))
        save_losses(path, self.recipes[:n], list(ks), losses, settings)
        if view:
            with np.load(path) as z:
                fields = {k: z[k] for k in z.files}
            np.savez(path, **fields, view=np.array(view))

    def reusable(self, score=SCORE, data="d1", models=None) -> bool:
        models = models or {"g": {"images": "published", "same_as": "src/g"}}
        with mock.patch.object(run, "repo_path", self.redirect), mock.patch.object(tconfig, "repo_path", self.redirect):
            self.config("src", "d1", SCORE, {"g": GUILTY})
            cfg = self.config("dst", data, score, models)
            return run.reusable_losses(cfg, "g", self.recipes) is not None

    def test_the_guard(self):
        """A table is copied only for the same dataset, scoring settings and view, and only if it covers the need."""
        self.source_table(SCORE)
        self.assertTrue(self.reusable())
        self.assertFalse(self.reusable(data="d2"))
        for key, value in (("noise_seed", 1), ("noise_draws", 1), ("order_seed", 1), ("sigmas", [0.5]),
                           ("sigma_grid", [0.5, 0.75]), ("candidates", [1, 2, 3]), ("view", "jpeg75")):
            self.assertFalse(self.reusable(score={**SCORE, key: value}), key)
        self.assertTrue(self.reusable(score={**SCORE, "candidates": [2]}))
        self.source_table(SCORE, view="jpeg75")
        self.assertFalse(self.reusable())
        self.assertTrue(self.reusable(score={**SCORE, "view": "jpeg75"}))
        self.source_table(SCORE, n=3)  # the table lacks recipe r3
        self.assertFalse(self.reusable())
        self.assertTrue(self.reusable(models={"g": {"images": "published", "same_as": "src/g", "score_on": ["A"]}}))

    def test_missing_source_table_or_config(self):
        """Without a source table nothing is reused; an unknown source experiment counts as the same dataset."""
        self.assertFalse(self.reusable())
        with mock.patch.object(run, "repo_path", self.redirect):
            cfg = self.config("dst", "d1", SCORE, {"g": GUILTY})
            self.assertTrue(run.same_dataset(cfg, "no_such_experiment"))

    def test_write_losses_marks_a_view(self):
        """write_losses adds the view's name to a table scored in a view and leaves no partial file."""
        path = self.root / "losses" / "m.npz"
        run.write_losses(path, self.recipes, [1, 2], np.zeros((4, 3, 4)), {**SCORE, "view": "resize640"})
        self.assertEqual(str(load_losses(path)["view"]), "resize640")
        run.write_losses(path, self.recipes, [1, 2], np.zeros((4, 3, 4)), SCORE)
        self.assertNotIn("view", load_losses(path))
        self.assertEqual(list((self.root / "losses" / ".partial").iterdir()), [])


class TestCommandLine(unittest.TestCase):
    def test_refusals(self):
        """run.py refuses unknown model names and experiment stages on a dataset config."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data.yaml").write_text(yaml.safe_dump({"name": "d", "task": "t2i", "generator": {}, "seeds": {},
                                                            "twins": TWINS, "data_dir": str(root / "d")}))
            path = write_experiment(root, "e", {"g": GUILTY})
            raw = yaml.safe_load(path.read_text())
            raw["data"] = str(root / "data.yaml")
            path.write_text(yaml.safe_dump(raw))
            with mock.patch.object(run, "Log", lambda p: QUIET), mock.patch.object(run, "load_env", lambda: None):
                for argv, message in (([str(path), "--models", "g,nobody"], "unknown models"),
                                      ([str(root / "data.yaml"), "--stage", "train"], "only the stages")):
                    with mock.patch.object(sys, "argv", ["run.py", *argv]), self.assertRaises(SystemExit) as cm:
                        run.main()
                    self.assertIn(message, str(cm.exception.code))

    def test_log(self):
        """Log prints each line with a time stamp and appends it to its file."""
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                log = run.Log(Path(tmp) / "logs" / "run.log")
                log("first")
                log("second")
                log.file.close()
            lines = (Path(tmp) / "logs" / "run.log").read_text().splitlines()
        self.assertEqual([line.split(" ", 2)[2] for line in lines], ["first", "second"])
        self.assertEqual(out.getvalue().splitlines(), lines)


if __name__ == "__main__":
    unittest.main()
