"""Datasets on disk and the seed rules of twintest/data.py and twintest/paths.py (CPU, seconds)."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_support import TWIN_ROLES, recipe_source, write_image  # noqa: E402

import twintest  # noqa: E402
from twintest import data as tdata  # noqa: E402
from twintest import paths  # noqa: E402
from twintest.data import (  # noqa: E402
    OTHER_KEY_OFFSET,
    OtherRow,
    Recipe,
    candidate_order,
    format_view,
    load_other,
    load_recipes,
    make_recipes,
    pick_caption,
    published_seed,
    random_split,
    recaption,
    recipe_subset,
    score_noise_seed,
    train_samples,
    training_pairs,
    twin_seed,
    write_jsonl,
)

PUBLIC_ROOT = Path(__file__).resolve().parents[1]
SEEDS = {"published": 10000, "twin": 1000000}
TWINS = {"test": [1, 2, 3, 4, 5, 8, 9], "innocent": [6], "reference": [7]}


def flat_recipes(n: int = 60) -> list[Recipe]:
    """Recipes without files: split A unless j is a multiple of 3."""
    return [Recipe(f"{j:04d}", j, "A" if j % 3 else "B", "t2i", f"p{j}", None, Path(f"x{j}.png"), 0, (), {}, {})
            for j in range(n)]


class TestPublicPackage(unittest.TestCase):
    def test_tests_import_the_public_package(self):
        """The tests exercise the library of this repository, not another installed copy."""
        self.assertTrue(Path(twintest.__file__).resolve().is_relative_to(PUBLIC_ROOT), twintest.__file__)
        self.assertEqual(paths.REPO_ROOT, PUBLIC_ROOT)


class TestManifest(unittest.TestCase):
    def test_round_trip(self):
        """make_recipes writes item.json and manifest.jsonl that load back to the same recipes, with the seed rules."""
        with tempfile.TemporaryDirectory() as tmp:
            src = recipe_source(Path(tmp))
            for task in ("t2i", "edit"):
                out = Path(tmp) / task
                made = make_recipes(out, task, src, {"name": "klein"}, SEEDS, TWINS)
                self.assertEqual(load_recipes(out), made)
                for r in made:
                    folder = out / "items" / r.id
                    self.assertEqual(json.loads((folder / "item.json").read_text()), r.to_json(out))
                    self.assertEqual(r.published_seed, 10000 + r.index)
                    for t in r.twins:
                        self.assertEqual(t.seed, 1000000 + 100 * r.index + t.k)
                        self.assertEqual(t.path, folder / f"twin_{t.k}.png")
                    self.assertEqual([t.k for t in r.twins], sorted(k for ks in TWINS.values() for k in ks))
                    self.assertEqual(r.image("published"), folder / "published.png")
                    self.assertEqual(r.image("reference"), folder / "twin_7.png")
                    self.assertEqual(r.image("innocent"), folder / "twin_6.png")
                    self.assertEqual(r.source is not None, task == "edit")
                    self.assertEqual(r.text, f"cap {r.index}" if task == "t2i" else f"edit {r.index}")
                    self.assertEqual(r.split, "AB"[r.index % 2])
                    if task == "edit":
                        self.assertEqual(r.source.read_bytes(),
                                         (src / "items" / r.id / "source.png").read_bytes())
                        self.assertEqual(r.origin["edit_type"], "add")
                    else:
                        self.assertEqual(r.origin["caption_id"], 1000 + r.index)

    def test_limit_and_unknown_role(self):
        """`limit` keeps the first recipes of the source; a twin role outside test, innocent, reference is refused."""
        with tempfile.TemporaryDirectory() as tmp:
            src = recipe_source(Path(tmp), n=5)
            made = make_recipes(Path(tmp) / "lim", "t2i", src, {}, SEEDS, TWIN_ROLES, limit=2)
            self.assertEqual([r.index for r in made], [0, 1])
            self.assertEqual(len(load_recipes(Path(tmp) / "lim")), 2)
            with self.assertRaises(AssertionError):
                make_recipes(Path(tmp) / "bad", "t2i", src, {}, SEEDS, {"test": [1], "other": [2]})

    def test_candidates_and_roles(self):
        """The candidates are [published, twin k...] in the order asked; a missing twin or role is an error."""
        with tempfile.TemporaryDirectory() as tmp:
            r = make_recipes(Path(tmp) / "d", "t2i", recipe_source(Path(tmp), n=1), {}, SEEDS, TWIN_ROLES)[0]
        folder = r.published.parent
        self.assertEqual(r.candidates([3, 1]), [folder / "published.png", folder / "twin_3.png", folder / "twin_1.png"])
        with self.assertRaises(KeyError):
            r.twin(9)
        with self.assertRaises(AssertionError):
            r.image("test")  # five test twins: not a single training image

    def test_atomic_writes(self):
        """jsonl and PNG files are written through a temporary name that does not stay behind; PNG is lossless."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "m.jsonl"
            rows = [{"a": 1}, {"b": [2, 3]}]
            write_jsonl(path, rows)
            self.assertEqual(tdata.read_jsonl(path), rows)
            pixels = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
            tdata.save_png(Image.fromarray(pixels), Path(tmp) / "img" / "a.png")
            np.testing.assert_array_equal(np.asarray(tdata.load_rgb(Path(tmp) / "img" / "a.png")), pixels)
            self.assertEqual(sorted(p.name for p in Path(tmp).rglob("*.tmp")), [])


class TestSeeds(unittest.TestCase):
    def test_split_is_exact_and_seeded(self):
        """random_split marks exactly n_a recipes "A": the first n_a positions of default_rng(seed).permutation(n)."""
        labels = random_split(600, 300, 4321)
        self.assertEqual(labels.count("A"), 300)
        self.assertEqual(labels, random_split(600, 300, 4321))
        self.assertNotEqual(labels, random_split(600, 300, 4322))
        a = set(np.random.default_rng(4321).permutation(600)[:300].tolist())
        self.assertEqual({j for j, s in enumerate(labels) if s == "A"}, a)

    def test_generator_seeds_are_unique(self):
        """Published seeds (base + j) and twin seeds (base + 100 j + k) never repeat for 1,800 recipes and 12 twins."""
        seeds = [published_seed(6000000, j) for j in range(1800)]
        seeds += [twin_seed(7000000, j, k) for j in range(1800) for k in range(1, 13)]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(twin_seed(7000000, 3, 7), 7000307)
        with self.assertRaises(AssertionError):
            twin_seed(7000000, 0, 100)  # k >= 100 would run into the next recipe's seeds

    def test_scoring_noise_and_candidate_order(self):
        """Scoring noise is base + 10 j + q, and the candidates of recipe j are scored in a seeded permutation."""
        self.assertEqual(score_noise_seed(46000000, 12, 2), 46000122)
        seeds = {score_noise_seed(46000000, j, q) for j in range(500) for q in range(4)}
        self.assertEqual(len(seeds), 2000)
        order = candidate_order(4242, 7, 6)
        self.assertEqual(sorted(order.tolist()), list(range(6)))
        np.testing.assert_array_equal(order, np.random.default_rng([4242, 7]).permutation(6))
        self.assertGreater(len({tuple(candidate_order(4242, j, 6)) for j in range(50)}), 20)

    def test_caption_choice(self):
        """The caption of a photo is default_rng([seed, photo id]).integers(number of captions)."""
        for photo in (1, 77, 391895):
            self.assertEqual(pick_caption(["a", "b", "c", "d", "e"], 5, photo),
                             int(np.random.default_rng([5, photo]).integers(5)))
        picks = {pick_caption(["a", "b", "c"], 5, photo) for photo in range(60)}
        self.assertEqual(picks, {0, 1, 2})

    def test_training_samples(self):
        """Training order and noise seeds follow the single_pass and per_epoch rules; every pair once per epoch."""
        keys = [5, 6, 7, 100003]
        single = train_samples(keys, "single_pass", 1, 1, 100)
        self.assertEqual(len(single), 1)
        self.assertEqual([s for _, s in single[0]], [100, 101, 102, 103])
        self.assertEqual([i for i, _ in single[0]], np.random.default_rng(1).permutation(4).tolist())
        per_epoch = train_samples(keys, "per_epoch", 2, 1, 100)
        self.assertEqual(len(per_epoch), 2)
        for e, epoch in enumerate(per_epoch, 1):
            self.assertEqual([i for i, _ in epoch], np.random.default_rng([1, e]).permutation(4).tolist())
            self.assertEqual(sorted(s for _, s in epoch), sorted(100 + 1000 * e + k for k in keys))
            for i, s in epoch:
                self.assertEqual(s, 100 + 1000 * e + keys[i])
        with self.assertRaises(AssertionError):
            train_samples(keys, "single_pass", 2, 1, 100)
        with self.assertRaises(ValueError):
            train_samples(keys, "cosine", 1, 1, 100)

    def test_recipe_subset(self):
        """Training subsets are nested split-A prefixes of a seeded permutation, kept in recipe order."""
        recipes = flat_recipes()
        a = [r for r in recipes if r.split == "A"]
        self.assertEqual(recipe_subset(recipes, None, 7), a)
        self.assertEqual(recipe_subset(recipes, 0, 7), [])
        sets = [[r.index for r in recipe_subset(recipes, n, 7)] for n in (4, 8, 20)]
        self.assertEqual([len(s) for s in sets], [4, 8, 20])
        self.assertTrue(set(sets[0]) <= set(sets[1]) <= set(sets[2]) <= {r.index for r in a})
        for s in sets:
            self.assertEqual(s, sorted(s))
        self.assertNotEqual(sets[0], [r.index for r in recipe_subset(recipes, 4, 8)])
        for n, seed in ((1, 1650), (16, 3650), (len(a), 7)):
            keep = set(np.random.default_rng(seed).permutation(len(a))[:n].tolist())
            self.assertEqual(recipe_subset(recipes, n, seed), [r for i, r in enumerate(a) if i in keep])
        with self.assertRaises(AssertionError):
            recipe_subset(recipes, len(a) + 1, 0)


class TestTrainingData(unittest.TestCase):
    def test_training_pairs(self):
        """Split-A recipes with the role's image come first (key = recipe index), then the other rows (100000 + i)."""
        with tempfile.TemporaryDirectory() as tmp:
            recipes = make_recipes(Path(tmp) / "d", "edit", recipe_source(Path(tmp), n=6), {}, SEEDS, TWIN_ROLES)
        other = [OtherRow("000003", 3, "edit", "o3", Path("s3.jpg"), Path("t3.jpg"))]
        for role, k in (("published", None), ("innocent", 6), ("reference", 7)):
            pairs = training_pairs(recipes, role, other)
            a = [r for r in recipes if r.split == "A"]
            self.assertEqual([p.key for p in pairs], [r.index for r in a] + [OTHER_KEY_OFFSET + 3])
            self.assertEqual([p.kind for p in pairs], ["recipe"] * len(a) + ["other"])
            want = [r.published if k is None else r.twin(k).path for r in a]
            self.assertEqual([p.target for p in pairs[:-1]], want)
            self.assertEqual([p.source for p in pairs[:-1]], [r.source for r in a])
            self.assertEqual((pairs[-1].text, pairs[-1].source), ("o3", Path("s3.jpg")))
        self.assertEqual([p.kind for p in training_pairs(recipe_subset(recipes, 0, 0), "published", other)], ["other"])

    def test_load_other(self):
        """load_other returns the first rows of an other-data set and refuses to give more than it holds."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_jsonl(d / "manifest.jsonl",
                        [{"id": f"{i:06d}", "index": i, "task": "edit", "instruction": f"do {i}",
                          "source": f"s{i}.jpg", "target": f"t{i}.jpg"} for i in range(5)])
            rows = load_other(d, 3)
            self.assertEqual([(o.index, o.text, o.source, o.target) for o in rows],
                             [(i, f"do {i}", d / f"s{i}.jpg", d / f"t{i}.jpg") for i in range(3)])
            with self.assertRaises(AssertionError):
                load_other(d, 6)

    def test_recaption(self):
        """recaption replaces each pair's text with the caption written for its image, and changes nothing else."""
        with tempfile.TemporaryDirectory() as tmp:
            pairs = [tdata.TrainingPair(None, write_image(Path(tmp) / f"{i}.png", i, 8), f"old {i}", i, "recipe")
                     for i in range(3)]
            path = Path(tmp) / "captions.jsonl"
            write_jsonl(path, [{"image": paths.shown(p.target), "caption": f"new {p.key}"} for p in reversed(pairs)])
            new = recaption(pairs, path)
        self.assertEqual([p.text for p in new], ["new 0", "new 1", "new 2"])
        self.assertEqual([(p.target, p.key, p.kind) for p in new], [(p.target, p.key, p.kind) for p in pairs])


class TestPixels(unittest.TestCase):
    def test_to_uint8(self):
        """Pipeline floats in [0, 1] become uint8 by rounding x * 255, NaN becoming 0."""
        x = np.array([[[0.0, 0.5, 1.0], [np.nan, 0.002, 0.998]]])
        np.testing.assert_array_equal(tdata.to_uint8(x), np.array([[[0, 128, 255], [0, 1, 254]]], dtype=np.uint8))

    def test_downscale(self):
        """downscale leaves an image of the asked size untouched and otherwise resizes it with PIL's Lanczos filter."""
        pixels = np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        self.assertIs(tdata.downscale(pixels, 64), pixels)
        want = np.asarray(Image.fromarray(pixels).resize((32, 32), Image.Resampling.LANCZOS))
        np.testing.assert_array_equal(tdata.downscale(pixels, 32), want)


def documented_format_view(image: Image.Image, seed: int) -> tuple[Image.Image, dict]:
    """The format pipeline as data.py documents it, written out step by step: JPEG at quality 75, a square crop of
    area fraction U[0.7, 1.0] at a uniform corner drawn from default_rng([seed, 3]), a bilinear resize to 640 x 640."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=75)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    w, h = im.size
    rng = np.random.default_rng([seed, 3])
    scale = float(rng.uniform(0.7, 1.0))
    side = int(round(np.sqrt(scale * w * h)))
    top = int(rng.integers(0, h - side + 1))
    left = int(rng.integers(0, w - side + 1))
    view = im.crop((left, top, left + side, top + side)).resize((640, 640), Image.Resampling.BILINEAR)
    return view, {"crop": [left, top, side], "scale": scale}


class TestFormatPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.image = Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8))

    def test_matches_the_documented_steps(self):
        """format_combined is JPEG q75, a seeded random square crop and a 640 px bilinear resize, bit for bit."""
        self.assertEqual(tdata.FORMAT_PIPELINES,
                         {"format_combined": {"jpeg_quality": 75, "scale": (0.7, 1.0), "size": 640}})
        for seed in (0, 1, 54000000, 123456789):
            view, rec = format_view(self.image, "format_combined", seed)
            want, rec_want = documented_format_view(self.image, seed)
            np.testing.assert_array_equal(np.asarray(view), np.asarray(want))
            self.assertEqual(rec, rec_want)

    def test_one_fresh_draw_per_sample_seed(self):
        """The same sample seed gives the same view; different seeds give different crops inside the image."""
        views = {}
        for seed in range(40):
            v, rec = format_view(self.image, "format_combined", seed)
            self.assertEqual(v.size, (640, 640))
            self.assertTrue(0.7 <= rec["scale"] <= 1.0)
            left, top, side = rec["crop"]
            self.assertEqual(side, int(round(np.sqrt(rec["scale"]) * 512)))
            self.assertTrue(0 <= left <= 512 - side and 0 <= top <= 512 - side)
            views[seed] = (np.asarray(v), rec)
        again, rec = format_view(self.image, "format_combined", 7)
        np.testing.assert_array_equal(np.asarray(again), views[7][0])
        self.assertEqual(rec, views[7][1])
        self.assertGreater(len({tuple(r["crop"]) for _, r in views.values()}), 30)
        self.assertEqual(tdata.pipeline_rng(5).random(), np.random.default_rng([5, 3]).random())

    def test_jpeg_step_changes_the_pixels(self):
        """With a full crop and no resize the view is the JPEG-decoded image, which differs from the original."""
        with mock.patch.dict(tdata.FORMAT_PIPELINES, {"t": {"jpeg_quality": 75, "scale": (1.0, 1.0), "size": 512}}):
            v, rec = format_view(self.image, "t", 0)
        self.assertEqual(rec["crop"], [0, 0, 512])
        self.assertGreater(np.abs(np.asarray(v).astype(int) - np.asarray(self.image).astype(int)).mean(), 1.0)


class TestPaths(unittest.TestCase):
    def test_repo_path_and_shown(self):
        """Config paths are taken from the repository root; report paths are shown relative to it when inside."""
        self.assertEqual(paths.repo_path("configs/x.yaml"), PUBLIC_ROOT / "configs" / "x.yaml")
        self.assertEqual(paths.repo_path("/abs/x"), Path("/abs/x"))
        self.assertEqual(paths.repo_path("~/x"), Path.home() / "x")
        self.assertEqual(paths.shown(PUBLIC_ROOT / "data" / "d"), "data/d")
        self.assertEqual(paths.shown(Path("/elsewhere/d")), "/elsewhere/d")

    def test_model_path(self):
        """A model is read from $TWINTEST_MODELS_DIR when a copy is there, else named by its hub id."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "org" / "local").mkdir(parents=True)
            with mock.patch.dict("os.environ", {"TWINTEST_MODELS_DIR": tmp}):
                self.assertEqual(paths.model_path("org/local"), str(Path(tmp) / "org" / "local"))
                self.assertEqual(paths.model_path("org/remote"), "org/remote")
            with mock.patch.dict("os.environ", {}, clear=True):
                self.assertEqual(paths.model_path("org/local"), "org/local")

    def test_load_env(self):
        """load_env exports KEY=VALUE lines, strips quotes, skips comments and never overrides the shell."""
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("# a comment\nTT_A='one'\nTT_B = \"two\"\nnot a line\nTT_C=three\n")
            with mock.patch.dict("os.environ", {"TT_C": "shell"}, clear=False):
                paths.load_env(env)
                self.assertEqual((os.environ["TT_A"], os.environ["TT_B"], os.environ["TT_C"]), ("one", "two", "shell"))
            paths.load_env(Path(tmp) / "missing.env")  # no file: nothing happens


if __name__ == "__main__":
    unittest.main()
