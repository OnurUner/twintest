"""Image suspects (twintest/suspects/): the LoRA trainer, the loss scorer, scoring views, training-format pipelines,
continued and resumable training, and the hub revision of every load, on a tiny random FLUX.2 [klein] (the real
diffusers and peft classes, a few thousand weights; CPU, no download)."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_support import require_pipeline  # noqa: E402

require_pipeline()  # the rest of this module needs PyTorch and the model libraries

import torch  # noqa: E402
from pipeline_fixtures import (  # noqa: E402
    QUIET,
    TRAIN_RECIPE,
    drop_adapter,
    fake_embed,
    image_recipes,
    lora_tensors,
    model_spec,
    random_lora,
    read_json,
    tiny_klein,
    training_pairs_on_disk,
    write_image,
)

from twintest import data as tdata  # noqa: E402
from twintest import formats  # noqa: E402
from twintest.data import TrainingPair, candidate_order, score_noise_seed, train_samples  # noqa: E402
from twintest.suspects import base as sbase  # noqa: E402
from twintest.suspects.base import to_device  # noqa: E402

SIGMAS, GRID = [0.5, 0.75], [0.25, 0.5, 0.75, 0.9]


def setUpModule():
    # Loading a second adapter into a model that holds one is what the scorer does on purpose.
    warnings.filterwarnings("ignore", message="Already found a `peft_config` attribute")


# --------------------------------------------------------------------------------------------------------------------
# The training loop and the scoring loop as base.py documents them, written out without any option
# --------------------------------------------------------------------------------------------------------------------
def plain_train_lora(suspect, pairs, spec, recipe, folder, info, window):
    """One LoRA run by the documented rules: samples of data.train_samples (a remainder below one batch dropped);
    each sample's CPU generator draws the noise, then the noise level; a sample is mirrored when spec.flip and
    default_rng([seed, 2]).random() < 0.5; AdamW over micro-batches of one pair, gradients summed over a batch."""
    bs = recipe["batch_size"]
    samples = []
    for epoch in train_samples([p.key for p in pairs], spec.schedule, spec.epochs, spec.order_seed, spec.noise_seed):
        samples += epoch[:len(epoch) // bs * bs]
    if recipe.get("max_steps") is not None:
        samples = samples[:recipe["max_steps"] * bs]

    def flipped(seed):
        return bool(spec.flip) and bool(np.random.default_rng([seed, 2]).random() < 0.5)

    latents = {}
    for i, seed in samples:
        f = flipped(seed)
        if (pairs[i].target, f) not in latents:
            image = suspect.load_image(pairs[i].target)
            latents[(pairs[i].target, f)] = suspect.encode_images([ImageOps.mirror(image) if f else image]).cpu()

    def loss_of(i, seed, conds):
        g = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn((1, *suspect.latent_shape), generator=g, dtype=torch.float32)
        sigma = suspect.train_sigma(g)
        cond = to_device(conds[suspect.condition_key(pairs[i].text, None)], "cpu")
        return suspect.loss(latents[(pairs[i].target, flipped(seed))], None, cond, sigma, noise).mean(), float(sigma)

    params = suspect.add_lora(spec.name, recipe["lora_rank"], recipe["lora_alpha"], seed=spec.lora_seed)
    init = {"recipe": [], "other": []}
    with torch.no_grad():
        for start in range(0, len(samples), window):
            chunk = samples[start:start + window]
            conds = suspect.embed([(pairs[i].text, None) for i, _ in chunk])
            for i, seed in chunk:
                init[pairs[i].kind].append(float(loss_of(i, seed, conds)[0]))
    suspect.transformer.enable_gradient_checkpointing()
    suspect.transformer.train()
    opt = torch.optim.AdamW(params, lr=recipe["lr"], betas=tuple(recipe["betas"]), eps=recipe["eps"],
                            weight_decay=recipe["weight_decay"])
    losses, sigmas, step = [], [], 0
    for start in range(0, len(samples), window):
        chunk = samples[start:start + window]
        conds = suspect.embed([(pairs[i].text, None) for i, _ in chunk])
        for s in range(0, len(chunk), bs):
            opt.zero_grad(set_to_none=True)
            for i, seed in chunk[s:s + bs]:
                loss, sigma = loss_of(i, seed, conds)
                (loss / bs).backward()
                losses.append(float(loss.detach()))
                sigmas.append(sigma)
            torch.nn.utils.clip_grad_norm_(params, recipe["max_grad_norm"])
            opt.step()
            step += 1
    suspect.transformer.eval()
    init_loss = {("recipe_images" if k == "recipe" else "other_rows"):
                 {"mean": float(np.mean(v)) if v else None, "n_samples": len(v)} for k, v in init.items()}
    info = {**info, "optimizer_steps": step, "samples": len(samples), "init_loss": init_loss,
            "mean_train_loss": float(np.mean(losses)), "train_seconds": 0}
    suspect.save_lora(spec.name, folder, info)
    np.savez(folder / "train_trace.npz", loss=np.array(losses), sigma=np.array(sigmas))


def plain_score(suspect, recipes, ks, models, sigmas, sigma_grid, noise_seed, order_seed):
    """Per-token losses by the documented rules: the candidates of recipe j share one noise tensor per noise level
    (seed score_noise_seed(noise_seed, j, q)) and are scored in candidate_order(order_seed, j); each model is scored
    on its own recipes, recipe by recipe."""
    out = {}
    for name, (folder, ids) in models.items():
        if folder is not None:
            suspect.load_lora(folder, name)
        rows = []
        with torch.no_grad():
            for r in recipes:
                if r.id not in ids:
                    continue
                suspect.use(None if folder is None else name)
                paths = r.candidates(ks)
                lat = suspect.encode_files(([r.source] if r.source is not None else []) + paths)
                source, cand = (lat[0:1], lat[1:]) if r.source is not None else (None, lat)
                cond = suspect.embed([(r.text, r.source)])[r.text]
                noise = torch.cat([suspect.unit_noise(score_noise_seed(noise_seed, r.index, sigma_grid.index(s)))
                                   for s in sigmas])
                row = np.full((1 + len(ks), len(sigmas), suspect.n_tokens), np.nan, np.float32)
                for c in candidate_order(order_seed, r.index, 1 + len(ks)):
                    x0 = cand[c:c + 1].expand(len(sigmas), -1, -1, -1)
                    row[c] = suspect.loss(x0, source, cond, torch.tensor(sigmas), noise).numpy()
                rows.append(row)
        out[name] = np.stack(rows)
        if folder is not None:
            suspect.use(None)
            suspect.transformer.delete_adapters(name)
    return out


class TestTrainerAndScorer(unittest.TestCase):
    def test_train_lora_follows_the_documented_loop(self):
        """train_lora trains exactly the documented loop, bit for bit: one pass, and two epochs with mirrored images."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pairs = training_pairs_on_disk(tmp / "img")
            for k, sp in enumerate([model_spec(), model_spec(flip=True, schedule="per_epoch", epochs=2,
                                                             noise_seed=500)]):
                folders = []
                for tag in ("plain", "library"):
                    s = tiny_klein()
                    folder = tmp / f"{tag}_{k}"
                    args = (s, pairs, sp, {**TRAIN_RECIPE, "max_steps": 3}, folder, {"model": sp.name}, 4)
                    if tag == "plain":
                        plain_train_lora(*args)
                    else:
                        sbase.train_lora(*args, QUIET)
                    drop_adapter(s, sp.name)
                    folders.append(folder)
                a, b = (lora_tensors(f) for f in folders)
                self.assertEqual(sorted(a), sorted(b))
                for key in a:
                    self.assertTrue(torch.equal(a[key], b[key]), key)
                self.assertTrue(any(v.abs().max() > 0 for key, v in b.items() if "lora_B" in key))
                ta, tb = (np.load(f / "train_trace.npz") for f in folders)
                np.testing.assert_array_equal(ta["loss"], tb["loss"])
                np.testing.assert_array_equal(ta["sigma"], tb["sigma"])
                ia, ib = (read_json(f / "train_info.json") for f in folders)
                self.assertEqual(ia["init_loss"], ib["init_loss"])
                self.assertEqual((ib["optimizer_steps"], ib["samples"]), (3, 6))
                self.assertNotIn("pipeline", ib)
                self.assertNotIn("init_from", ib)

    def test_score_follows_the_documented_loop(self):
        """score gives exactly the documented per-token losses, for text-to-image and edit recipes, base and LoRA."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lora = random_lora(tiny_klein(), tmp / "lora", 11)
            for edit in (False, True):
                recipes = image_recipes(tmp / f"rec{edit}", edit=edit)
                models = {"base": (None, {r.id for r in recipes}),
                          "m": (lora, {r.id for r in recipes if r.split == "A"})}
                got = sbase.score(tiny_klein(), recipes, [1, 2], models, SIGMAS, GRID, 40000000, 4242, 2, log=QUIET)
                want = plain_score(tiny_klein(), recipes, [1, 2], models, SIGMAS, GRID, 40000000, 4242)
                for name in models:
                    self.assertEqual(got[name].shape, (len(models[name][1]), 3, 2, 1024))
                    np.testing.assert_array_equal(got[name], want[name])
                self.assertFalse(np.array_equal(got["m"], got["base"][[0, 2]]))

    def test_common_noise_and_candidate_symmetry(self):
        """Swapping two candidates' files swaps their losses exactly: every candidate sees the same noise."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            recipes = image_recipes(tmp / "rec", n=2)
            ids = {r.id for r in recipes}
            before = sbase.score(tiny_klein(), recipes, [1, 2], {"base": (None, ids)}, SIGMAS, GRID, 7, 4242, 2,
                                 log=QUIET)["base"]
            for r in recipes:
                a, b = r.published, r.twin(2).path
                tmp_name = a.with_name("swap.png")
                a.rename(tmp_name)
                b.rename(a)
                tmp_name.rename(b)
            after = sbase.score(tiny_klein(), recipes, [1, 2], {"base": (None, ids)}, SIGMAS, GRID, 7, 4242, 2,
                                log=QUIET)["base"]
        np.testing.assert_array_equal(after[:, 0], before[:, 2])
        np.testing.assert_array_equal(after[:, 2], before[:, 0])
        np.testing.assert_array_equal(after[:, 1], before[:, 1])

    def test_klein_inputs(self):
        """At 512 px the precomputed position ids are used; train_sigma's default is the 1024-token shift."""
        from twintest.suspects import klein

        s = tiny_klein()
        x = torch.randn((3, 128, 32, 32), generator=torch.Generator().manual_seed(1))
        self.assertIs(s.image_ids(x, None), s.t2i_ids)
        self.assertIs(s.image_ids(x, x[:1]), s.edit_ids)
        g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
        self.assertTrue(torch.equal(s.train_sigma(g1), s.train_sigma(g2, n_tokens=klein.N_TOKENS)))
        self.assertAlmostEqual(klein.shift_mu(1024), klein.MU_512, places=15)
        self.assertEqual(len(s.lora_targets()), 8 + 2)  # one double-stream and one single-stream block


class TestFormatPipelines(unittest.TestCase):
    def test_klein_at_640(self):
        """A 640 px view gives 1600 tokens, the pipeline's own position ids and the noise shift of 1600 tokens."""
        from twintest.suspects import klein

        s = tiny_klein()
        with tempfile.TemporaryDirectory() as tmp:
            im = Image.open(write_image(Path(tmp) / "a.png", 3)).convert("RGB")
        lat = s.encode_images([tdata.format_view(im, "format_combined", 1)[0]])
        self.assertEqual(tuple(lat.shape), (1, 128, 40, 40))
        self.assertTrue(torch.equal(s.image_ids(lat, None), s._pipe._prepare_latent_ids(lat)[0]))
        with torch.no_grad():
            loss = s.loss(lat, None, fake_embed([("x", None)])["x"], torch.tensor([0.5]), torch.randn((1, 128, 40, 40)))
        self.assertEqual(tuple(loss.shape), (1, 1600))
        g1, g2 = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
        u = torch.sigmoid(torch.randn(1, generator=g2))
        e = np.exp(klein.shift_mu(1600))
        self.assertAlmostEqual(float(s.train_sigma(g1, n_tokens=1600)), float(e / (e + (1 / u - 1))), places=6)

    def train(self, tmp: Path, pipeline: str, tag: str, spy=None) -> Path:
        pairs = training_pairs_on_disk(tmp / "img")
        s = tiny_klein()
        folder = tmp / tag
        with mock.patch.object(formats, "format_view", spy or formats.format_view):
            sbase.train_lora(s, pairs, model_spec(pipeline=pipeline), {**TRAIN_RECIPE, "max_steps": 2}, folder, {},
                             4, QUIET)
        drop_adapter(s, "m")
        return folder

    def test_one_view_per_sample(self):
        """Each training sample sees its own view drawn from its own seed; the run is reproducible and recorded."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in ["format_combined", *formats.SINGLE_STEP_PIPELINES]:
                calls = []
                real = formats.format_view

                def spy(image, pipeline, seed, calls=calls, real=real):
                    calls.append((pipeline, seed))
                    return real(image, pipeline, seed)

                a = self.train(tmp, name, f"{name}_a", spy)
                b = self.train(tmp, name, f"{name}_b")
                samples = train_samples(list(range(6)), "single_pass", 1, 1, 100)[0][:4]
                self.assertEqual(calls[:4], [(name, seed) for _, seed in samples], name)
                np.testing.assert_array_equal(np.load(a / "train_trace.npz")["loss"],
                                              np.load(b / "train_trace.npz")["loss"])
                info = read_json(a / "train_info.json")
                rec = formats.pipeline_record(name)
                self.assertEqual(info["pipeline"], {"name": name, **{k: list(v) if isinstance(v, tuple) else v
                                                                     for k, v in rec.items()},
                                                    "seed_rule": formats.seed_rule(name)}, name)
                self.assertEqual(info["optimizer_steps"], 2)

    def test_each_pipeline_trains_at_its_size(self):
        """512 px views give 1024 image tokens and 640 px views 1600."""
        s = tiny_klein()
        im = Image.fromarray(np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8))
        for name, tokens in (("format_jpeg", 1024), ("format_crop", 1024), ("format_resize", 1600),
                             ("format_combined", 1600)):
            lat = s.encode_images([formats.format_view(im, name, 1)[0]])
            self.assertEqual(lat.shape[-2] * lat.shape[-1], tokens, name)

    def test_pipelines_are_for_text_to_image_only(self):
        """A format pipeline is refused for edit pairs, and cannot be combined with flips."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pairs = [TrainingPair(write_image(tmp / "s.png", 1), write_image(tmp / "t.png", 2), "x", 0, "recipe")] * 2
            with self.assertRaises(AssertionError):
                sbase.train_lora(tiny_klein(), pairs, model_spec(pipeline="format_combined"), TRAIN_RECIPE, tmp / "m",
                                 {}, 4, QUIET)
        with self.assertRaises(AssertionError):
            sbase.view_of(model_spec(pipeline="format_jpeg", flip=True), 3)


class TestScoringViews(unittest.TestCase):
    def test_jpeg75_view_scores_the_jpeg_images(self):
        """Scoring in the jpeg75 view equals scoring files that hold the jpeg75 views, with the same noise."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            recipes = image_recipes(tmp / "rec")
            lora = random_lora(tiny_klein(), tmp / "lora", 3)
            models = {"base": (None, {r.id for r in recipes}), "m": (lora, {"r0", "r2"})}
            got = sbase.score(tiny_klein(), recipes, [1, 2], models, SIGMAS, GRID, 9, 4242, 2, log=QUIET,
                              view="jpeg75")
            for r in recipes:
                for p in r.candidates([1, 2]):
                    formats.score_view(Image.open(p).convert("RGB"), "jpeg75").save(p)
            want = sbase.score(tiny_klein(), recipes, [1, 2], models, SIGMAS, GRID, 9, 4242, 2, log=QUIET)
        for name in models:
            np.testing.assert_array_equal(got[name], want[name])

    def test_resize640_view(self):
        """resize640 scores 1600-token latents with noise of that shape from the same seed rule."""
        with tempfile.TemporaryDirectory() as tmp:
            recipes = image_recipes(Path(tmp) / "rec", n=2)
            s = tiny_klein()
            got = sbase.score(s, recipes, [1], {"base": (None, {"r0"})}, SIGMAS, GRID, 9, 4242, 2, log=QUIET,
                              view="resize640")["base"]
            r = recipes[0]
            lat = s.encode_images([formats.score_view(Image.open(p).convert("RGB"), "resize640")
                                   for p in r.candidates([1])])
            noise = torch.cat([sbase.view_noise(score_noise_seed(9, 0, GRID.index(x)), (128, 40, 40)) for x in SIGMAS])
            with torch.no_grad():
                want = s.loss(lat[1:2].expand(2, -1, -1, -1), None, fake_embed([(r.text, None)])[r.text],
                              torch.tensor(SIGMAS), noise).numpy()
        self.assertEqual(got.shape, (1, 2, 2, 1600))
        np.testing.assert_array_equal(got[0, 1], want)
        self.assertTrue(torch.equal(sbase.view_noise(5, (128, 32, 32)), tiny_klein().unit_noise(5)))

    def test_refusals(self):
        """A view is refused for an unknown name, edit recipes and size changes outside the klein family."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            t2i, edit = image_recipes(tmp / "t", n=1), image_recipes(tmp / "e", n=1, edit=True)
            args = ([1, 2], SIGMAS, GRID, 9, 4242, 2)
            s = tiny_klein()
            with self.assertRaises(ValueError):
                sbase.score(s, t2i, args[0], {"b": (None, {"r0"})}, *args[1:], log=QUIET, view="native")
            with self.assertRaises(NotImplementedError):
                sbase.score(s, edit, args[0], {"b": (None, {"r0"})}, *args[1:], log=QUIET, view="jpeg75")
            s.family = "qwen"
            with self.assertRaises(NotImplementedError):
                sbase.score(s, t2i, args[0], {"b": (None, {"r0"})}, *args[1:], log=QUIET, view="resize640")


class TestContinuedTraining(unittest.TestCase):
    def test_starts_at_the_source(self):
        """Zero steps keep the source LoRA exactly and write valid JSON; steps move it; ranks must agree."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = random_lora(tiny_klein(), tmp / "outputs" / "exp" / "models" / "guilty", 21)
            pairs = training_pairs_on_disk(tmp / "img", 0, 4)
            with mock.patch.object(sbase, "repo_path", lambda p: tmp / p):
                for name, steps in (("c0", 0), ("c2", 2)):
                    s = tiny_klein()
                    sbase.train_lora(s, pairs, model_spec(name, init_from="exp/guilty"),
                                     {**TRAIN_RECIPE, "max_steps": steps}, tmp / name, {}, 4, QUIET)
                    drop_adapter(s, name)
                with self.assertRaises(AssertionError):
                    sbase.train_lora(tiny_klein(), pairs, model_spec("c9", init_from="exp/guilty"),
                                     {**TRAIN_RECIPE, "lora_rank": 8}, tmp / "c9", {}, 4, QUIET)
            a, b, c = lora_tensors(src), lora_tensors(tmp / "c0"), lora_tensors(tmp / "c2")
            for key in a:
                self.assertTrue(torch.equal(a[key], b[key]), key)
            self.assertTrue(any(not torch.equal(a[k], c[k]) for k in a))
            info = read_json(tmp / "c2" / "train_info.json")
            self.assertEqual(info["init_from"]["model"], "exp/guilty")
            self.assertEqual(info["init_loss"]["recipe_images"]["n_samples"], 0)

            def not_json(word):
                raise ValueError(f"{word} is not JSON")

            zero = json.loads((tmp / "c0" / "train_info.json").read_text(), parse_constant=not_json)
            self.assertEqual((zero["optimizer_steps"], zero["mean_train_loss"]), (0, None))

    def test_lora_folder_follows_same_as(self):
        """lora_folder finds the weights of a model through the same_as pointer of a reused model."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            real = tmp / "outputs" / "a" / "models" / "g"
            real.mkdir(parents=True)
            (real / sbase.LORA_WEIGHTS).write_text("x")
            pointer = tmp / "outputs" / "b" / "models" / "g"
            pointer.mkdir(parents=True)
            (pointer / "train_info.json").write_text(json.dumps({"same_as": "a/g"}))
            (tmp / "outputs" / "c" / "models" / "g").mkdir(parents=True)
            (tmp / "outputs" / "c" / "models" / "g" / "train_info.json").write_text(json.dumps({"same_as": None}))
            with mock.patch.object(sbase, "repo_path", lambda p: tmp / p):
                self.assertEqual(sbase.lora_folder("b/g"), real)
                self.assertEqual(sbase.lora_folder("a/g"), real)
                self.assertEqual(sbase.lora_folder("outputs/b/models/g"), real)
                for bad in ("d/g", "c/g", "no_slash"):
                    with self.assertRaises(AssertionError):
                        sbase.lora_folder(bad)


# --------------------------------------------------------------------------------------------------------------------
# Resumable training (TWINTEST_CKPT_EVERY)
# --------------------------------------------------------------------------------------------------------------------
ENV = "TWINTEST_CKPT_EVERY"
WINDOW = 6  # samples per prompt window: 3 optimizer steps
EVERY = 2
STEPS = 8  # 8 pairs, two epochs, batch 2
SPEC = model_spec("m", schedule="per_epoch", epochs=2)


class Killed(Exception):
    """A job's time limit, raised before a given training sample."""


def ckpt_of(folder: Path) -> Path:
    return folder.with_name(folder.name + ".ckpt")


def file_state(path: Path) -> tuple:
    return path.read_bytes(), path.stat().st_mtime_ns


def job(pairs, folder: Path, env: str | None, sp=SPEC, recipe=TRAIN_RECIPE, kill: int | None = None,
        save=None) -> dict:
    """One train_lora call with a fresh suspect, as a new job would make it. Returns whether it was killed, the
    texts of every embedding call, the number of start-model passes, the steps of the checkpoints and the log."""
    s = tiny_klein()
    out = {"killed": False, "embedded": [], "log": []}

    def embed(conditions):
        out["embedded"].append([text for text, _ in conditions])
        return fake_embed(conditions)

    s.embed = embed
    real_loss, done = sbase.sample_loss, [0]

    def sample_loss(*a, **k):
        if torch.is_grad_enabled():  # a training sample (the start-model pass runs without gradients)
            if kill is not None and done[0] == kill:
                raise Killed
            done[0] += 1
        return real_loss(*a, **k)

    with mock.patch.dict("os.environ"), mock.patch.object(sbase, "sample_loss", sample_loss), \
            mock.patch.object(sbase, "initial_losses", wraps=sbase.initial_losses) as init, \
            mock.patch.object(sbase, "save_checkpoint", wraps=sbase.save_checkpoint) as ckpt, \
            mock.patch.object(torch, "save", save or torch.save):
        os.environ.pop(ENV, None)
        if env is not None:
            os.environ[ENV] = env
        try:
            sbase.train_lora(s, pairs, sp, recipe, folder, {"model": "m", "role": "guilty"}, WINDOW,
                             out["log"].append)
        except Killed:
            out["killed"] = True
        out["initial_losses"] = init.call_count
        out["checkpoints"] = [c.args[1]["step"] for c in ckpt.call_args_list]
    return out


class TestResumableTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmpdir.name)
        cls.pairs = training_pairs_on_disk(cls.tmp / "img", n_recipe=3, n_other=5)
        cls.ref = cls.tmp / "ref" / "m"  # the uninterrupted run without checkpoints: what every run must reproduce
        cls.ref_job = job(cls.pairs, cls.ref, None)
        assert not cls.ref_job["killed"] and len(cls.ref_job["embedded"]) == 6

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def folder(self, name: str) -> Path:
        return self.tmp / name / "m"

    def assert_same_model(self, folder: Path, ref: Path | None = None, checkpoint: dict | None = None):
        """The same weights bit for bit, loss and noise-level traces and train_info.json (but time and checkpoint)."""
        ref = ref or self.ref
        a, b = lora_tensors(ref), lora_tensors(folder)
        self.assertEqual(sorted(a), sorted(b))
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)
        ta, tb = (np.load(f / "train_trace.npz") for f in (ref, folder))
        np.testing.assert_array_equal(ta["loss"], tb["loss"])
        np.testing.assert_array_equal(ta["sigma"], tb["sigma"])
        ia, ib = read_json(ref / "train_info.json"), read_json(folder / "train_info.json")
        self.assertNotIn("checkpoint", ia)
        self.assertEqual(ib.pop("checkpoint", None), checkpoint)
        self.assertIsInstance(ib.pop("train_seconds"), int)
        ia.pop("train_seconds")
        self.assertEqual(ia, ib)
        self.assertEqual(ib["optimizer_steps"], STEPS)
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["lora_config.json", "pytorch_lora_weights.safetensors", "train_info.json", "train_trace.npz"])
        self.assertFalse(ckpt_of(folder).exists())

    def windows_from(self, step: int) -> list:
        """The embedding calls of a run resumed at `step` (0: a fresh run, with its start-model pass first)."""
        if step == 0:
            return self.ref_job["embedded"]
        return self.ref_job["embedded"][3:][step * 2 // WINDOW:]

    def test_switch_off(self):
        """Unset, empty or 0: no checkpoint; a checkpoint folder left behind is ignored (one log line) and kept."""
        self.assertEqual((self.ref_job["initial_losses"], self.ref_job["checkpoints"]), (1, []))
        for env in ("", "0"):
            folder = self.folder(f"off_{env or 'empty'}")
            out = job(self.pairs, folder, env)
            self.assertEqual((out["initial_losses"], out["checkpoints"]), (1, []))
            self.assertEqual(out["embedded"], self.ref_job["embedded"])
            self.assert_same_model(folder)
        folder = self.folder("off_with_ckpt")
        self.assertTrue(job(self.pairs, folder, str(EVERY), kill=8)["killed"])
        before = {p.name: file_state(p) for p in ckpt_of(folder).iterdir()}
        out = job(self.pairs, folder, None)
        self.assertEqual(sum("is ignored" in line for line in out["log"]), 1)
        self.assertEqual({p.name: file_state(p) for p in ckpt_of(folder).iterdir()}, before)
        shutil.rmtree(ckpt_of(folder))
        self.assert_same_model(folder)

    def test_switch_on_uninterrupted(self):
        """With checkpoints every 2 steps and no kill: the same model, checkpoints at steps 2, 4, 6, none left."""
        folder = self.folder("on")
        out = job(self.pairs, folder, str(EVERY))
        self.assertEqual((out["killed"], out["initial_losses"], out["checkpoints"]), (False, 1, [2, 4, 6]))
        self.assertEqual(out["embedded"], self.ref_job["embedded"])
        self.assert_same_model(folder, checkpoint={"every": EVERY, "resumed_at_steps": []})

    def test_killed_once(self):
        """A run killed anywhere and rerun ends with the same model and embeds only the windows not yet done."""
        cases = {3: 0, 4: 2, 8: 4, 12: 6, 15: 6}  # samples done before the kill -> the step the rerun starts at
        for k, at in cases.items():
            with self.subTest(kill=k):
                folder = self.folder(f"kill{k}")
                first = job(self.pairs, folder, str(EVERY), kill=k)
                self.assertTrue(first["killed"])
                self.assertFalse(folder.exists())
                self.assertEqual(ckpt_of(folder).exists(), at > 0)
                if at:
                    progress = read_json(ckpt_of(folder) / "progress.json")
                    self.assertEqual((progress["model"], progress["step"], progress["steps"]), ("m", at, STEPS))
                second = job(self.pairs, folder, str(EVERY))
                self.assertEqual(second["initial_losses"], 0 if at else 1)
                self.assertEqual(second["embedded"], self.windows_from(at))
                self.assertEqual(second["checkpoints"], [s for s in (2, 4, 6) if s > at])
                self.assert_same_model(folder, checkpoint={"every": EVERY, "resumed_at_steps": [at] if at else []})

    def test_killed_twice(self):
        """Two kills and two resumes give the same model and record both resume steps."""
        folder = self.folder("twice")
        self.assertTrue(job(self.pairs, folder, str(EVERY), kill=5)["killed"])
        second = job(self.pairs, folder, str(EVERY), kill=6)
        self.assertEqual((second["killed"], second["initial_losses"], second["checkpoints"]), (True, 0, [4]))
        third = job(self.pairs, folder, str(EVERY))
        self.assertEqual(third["embedded"], self.windows_from(4))
        self.assert_same_model(folder, checkpoint={"every": EVERY, "resumed_at_steps": [2, 4]})

    def test_checkpoint_of_another_training(self):
        """A checkpoint of another training (order seed, learning rate) stops the run and is left as it was."""
        folder = self.folder("other")
        self.assertTrue(job(self.pairs, folder, str(EVERY), kill=8)["killed"])
        before = {p.name: file_state(p) for p in ckpt_of(folder).iterdir()}
        for sp, recipe in ((model_spec("m", schedule="per_epoch", epochs=2, order_seed=2), TRAIN_RECIPE),
                           (SPEC, {**TRAIN_RECIPE, "lr": 2e-3})):
            with self.assertRaises(RuntimeError):
                job(self.pairs, folder, str(EVERY), sp=sp, recipe=recipe)
            self.assertEqual({p.name: file_state(p) for p in ckpt_of(folder).iterdir()}, before)
            self.assertFalse(folder.exists())
        self.assertEqual(job(self.pairs, folder, str(EVERY))["initial_losses"], 0)
        self.assert_same_model(folder, checkpoint={"every": EVERY, "resumed_at_steps": [4]})

    def test_kill_while_writing(self):
        """A kill while a checkpoint is written leaves the previous checkpoint whole and usable."""
        real_save = torch.save

        def save(obj, path, *a, **k):  # the checkpoint of step 4: half a file, then the kill
            save.calls += 1
            if save.calls == 2:
                Path(path).write_bytes(b"half a checkpoint")
                raise Killed
            return real_save(obj, path, *a, **k)

        save.calls = 0
        folder = self.folder("write")
        first = job(self.pairs, folder, str(EVERY), save=save)
        self.assertTrue(first["killed"])
        checkpoint = torch.load(ckpt_of(folder) / sbase.CHECKPOINT, weights_only=True)
        self.assertEqual(checkpoint["step"], 2)
        self.assertTrue(all(w.dtype == torch.float32 for w in checkpoint["weights"].values()))
        second = job(self.pairs, folder, str(EVERY))
        self.assertEqual((second["initial_losses"], second["checkpoints"]), (0, [4, 6]))
        self.assert_same_model(folder, checkpoint={"every": EVERY, "resumed_at_steps": [2]})

    def test_continued_training_resumes(self):
        """Continued training (init_from) resumes from its checkpoint like any other run."""
        random_lora(tiny_klein(), self.tmp / "outputs" / "exp" / "models" / "guilty", 21)
        sp = model_spec("m", schedule="per_epoch", epochs=2, init_from="exp/guilty")
        with mock.patch.object(sbase, "repo_path", lambda p: self.tmp / p):
            ref = self.folder("cont_ref")
            job(self.pairs, ref, None, sp=sp)
            folder = self.folder("cont")
            self.assertTrue(job(self.pairs, folder, str(EVERY), sp=sp, kill=9)["killed"])
            self.assertEqual(job(self.pairs, folder, str(EVERY), sp=sp)["initial_losses"], 0)
        self.assertEqual(read_json(ref / "train_info.json")["init_from"]["model"], "exp/guilty")
        self.assert_same_model(folder, ref=ref, checkpoint={"every": EVERY, "resumed_at_steps": [4]})


# --------------------------------------------------------------------------------------------------------------------
# The Krea-2 suspect
# --------------------------------------------------------------------------------------------------------------------
try:
    from diffusers import FlowMatchEulerDiscreteScheduler, Krea2Pipeline, Krea2Transformer2DModel
except ImportError:  # a diffusers without Krea-2
    Krea2Pipeline = None


def tiny_krea():
    """A KreaSuspect around a two-block random transformer (the input layout needs no weights)."""
    from twintest.suspects import krea

    torch.manual_seed(0)
    tr = Krea2Transformer2DModel(in_channels=64, num_layers=2, attention_head_dim=16, num_attention_heads=2,
                                 num_key_value_heads=1, intermediate_size=32, timestep_embed_dim=16, text_hidden_dim=16,
                                 num_text_layers=3, text_num_attention_heads=2, text_num_key_value_heads=2,
                                 text_intermediate_size=32, axes_dims_rope=(4, 6, 6))
    for name, p in tr.named_parameters():  # bf16 except the norms, as from_pretrained(dtype=bf16) loads it
        if not set(name.split(".")) & set(tr._keep_in_fp32_modules):
            p.data = p.data.to(krea.DTYPE)
    tr.eval()
    s = krea.KreaSuspect.__new__(krea.KreaSuspect)
    s.model, s.device, s.transformer = "tiny", "cpu", tr.requires_grad_(False)
    s.position_ids = Krea2Pipeline.prepare_position_ids(krea.TEXT_TOKENS, krea.GRID, krea.GRID, "cpu")
    return s


@unittest.skipIf(Krea2Pipeline is None, "diffusers has no Krea2Pipeline")
class TestKrea(unittest.TestCase):
    def test_velocity_matches_the_pipeline(self):
        """KreaSuspect.velocity gives exactly the transformer outputs of a two-step Krea2Pipeline call."""
        from twintest.suspects import krea

        def unpack(h):
            return h.view(1, krea.GRID, krea.GRID, krea.LATENT_CHANNELS, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(
                1, krea.LATENT_CHANNELS, krea.LATENT_SIZE, krea.LATENT_SIZE)

        s = tiny_krea()
        scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15,
                                                    base_image_seq_len=256, max_image_seq_len=6400,
                                                    time_shift_type="exponential")
        pipe = Krea2Pipeline(scheduler=scheduler, vae=None, text_encoder=None, tokenizer=None,
                             transformer=s.transformer)
        pipe.set_progress_bar_config(disable=True)
        embeds = torch.randn(1, krea.TEXT_TOKENS, 3, 16, generator=torch.Generator("cpu").manual_seed(1)).to(krea.DTYPE)
        mask = torch.zeros(1, krea.TEXT_TOKENS, dtype=torch.bool)
        mask[0, :12] = True  # prompt tokens
        mask[0, -5:] = True  # the chat-template suffix after the padding
        calls = []
        hook = s.transformer.register_forward_hook(lambda m, a, kw, out: calls.append((kw, out[0])), with_kwargs=True)
        pipe(prompt_embeds=embeds, prompt_embeds_mask=mask, height=512, width=512, num_inference_steps=2,
             guidance_scale=0.0, generator=torch.Generator("cpu").manual_seed(2), output_type="latent")
        hook.remove()
        self.assertEqual(len(calls), 2)
        for (kw, out), sigma in zip(calls, pipe.scheduler.sigmas[:2], strict=True):
            self.assertTrue(torch.equal(krea.pack(unpack(kw["hidden_states"])), kw["hidden_states"]))
            v = s.velocity(unpack(kw["hidden_states"]), (embeds, mask), sigma.view(1))
            self.assertTrue(torch.equal(v, out))

    def test_lora_layout_round_trip(self):
        """A Krea LoRA saved and loaded under another name has exactly the same weights."""
        from twintest.suspects import krea

        s = tiny_krea()
        params = s.add_lora("a", rank=4, alpha=4, seed=0)
        self.assertEqual(len(s.lora_targets()), 2 * len(krea.BLOCK_TARGETS))
        with torch.no_grad():
            for p in params:
                p.normal_()
        with tempfile.TemporaryDirectory() as tmp:
            s.save_lora("a", f"{tmp}/a", {})
            s.load_lora(f"{tmp}/a", "b")
        for name, p in s._adapter_params("a").items():
            self.assertTrue(torch.equal(p, s._adapter_params("b")[name.replace(".a.", ".b.")]))


class TestHelpers(unittest.TestCase):
    def test_flip_rule_and_checkpoint_switch(self):
        """Flips are drawn from default_rng([seed, 2]) only for flip models; the checkpoint switch reads the env."""
        flips = [sbase.mirrored(model_spec(flip=True), seed) for seed in range(400)]
        self.assertEqual(flips[:10], [bool(np.random.default_rng([s, 2]).random() < 0.5) for s in range(10)])
        self.assertTrue(150 < sum(flips) < 250)
        self.assertFalse(any(sbase.mirrored(model_spec(), seed) for seed in range(50)))
        self.assertEqual(sbase.view_of(model_spec(pipeline="format_crop"), 9), ("format_crop", 9))
        for value, every in ((None, 0), ("", 0), ("0", 0), ("25", 25)):
            env = {} if value is None else {ENV: value}
            with mock.patch.dict("os.environ", env, clear=True):
                self.assertEqual(sbase.checkpoint_every(), every)
        with mock.patch.dict("os.environ", {ENV: "-1"}):
            with self.assertRaises(AssertionError):
                sbase.checkpoint_every()

    def test_fingerprint(self):
        """A training's fingerprint is reproducible and changes with its samples, recipe, seeds and pairs."""
        pairs = [TrainingPair(None, Path(f"/x/{i}.png"), f"t{i}", i, "recipe") for i in range(3)]
        samples = [(0, 10), (2, 11)]
        params = {"w": torch.zeros(2, 2)}
        fp = sbase.train_fingerprint(SPEC, pairs, samples, TRAIN_RECIPE, params)
        self.assertEqual(fp, sbase.train_fingerprint(SPEC, pairs, samples, TRAIN_RECIPE, params))
        changed = [sbase.train_fingerprint(SPEC, pairs, samples[::-1], TRAIN_RECIPE, params),
                   sbase.train_fingerprint(SPEC, pairs, samples, {**TRAIN_RECIPE, "lr": 1}, params),
                   sbase.train_fingerprint(model_spec("m", lora_seed=9), pairs, samples, TRAIN_RECIPE, params),
                   sbase.train_fingerprint(SPEC, pairs[:2] + [dataclasses.replace(pairs[2], text="other")],
                                           samples, TRAIN_RECIPE, params)]
        self.assertEqual(len(set(changed) | {fp}), 5)


class TestFamilies(unittest.TestCase):
    def test_factories_refuse_unknown_names(self):
        """load_suspect and load_generator refuse unknown families and sizes before any weight is loaded."""
        from twintest.generators import load_generator
        from twintest.suspects import load_suspect

        with self.assertRaises(ValueError):
            load_suspect("sdxl", "x", device="cpu")
        for family in ("klein", "krea"):
            with self.assertRaises(AssertionError):
                load_suspect(family, "x", device="cpu", resolution=640)
        with self.assertRaises(ValueError):
            load_generator({"name": "sdxl"}, device="cpu")

    def test_latent_packing(self):
        """Qwen tokens are the latent pixels in row order; Krea tokens are 2 x 2 patches, channels first."""
        from twintest.suspects import krea, qwen

        x = torch.arange(2 * 3 * 4 * 6, dtype=torch.float32).view(2, 3, 4, 6)
        p = qwen.pack(x)
        self.assertEqual(tuple(p.shape), (2, 24, 3))
        self.assertTrue(torch.equal(p[1, 2 * 6 + 5], x[1, :, 2, 5]))
        k = krea.pack(x)
        self.assertEqual(tuple(k.shape), (2, 6, 12))
        self.assertTrue(torch.equal(k[1, 1 * 3 + 2], x[1, :, 2:4, 4:6].reshape(-1)))

    def test_noise_level_shifts(self):
        """The training noise levels use each scheduler's shift for 1024 image tokens."""
        from twintest.suspects import klein, krea, qwen

        self.assertAlmostEqual(qwen.shift_mu(1024), 0.5 + 0.4 * 768 / 7936)
        self.assertAlmostEqual(krea.MU_512, 0.5 + 0.65 * 768 / 6144)
        self.assertAlmostEqual(klein.MU_512, 0.5 + 0.65 * 768 / 3840)
        s = object.__new__(qwen.QwenSuspect)
        s.n_tokens = 1024
        g1, g2 = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
        u = float(torch.sigmoid(torch.randn(1, generator=g2)))
        e = np.exp(qwen.shift_mu(1024))
        self.assertAlmostEqual(float(s.train_sigma(g1)), e / (e + (1 / u - 1)), places=6)

    def test_image_loading(self):
        """Qwen and Krea suspects load an image at their resolution, resampling other sizes with Lanczos."""
        from twintest.suspects import krea, qwen

        with tempfile.TemporaryDirectory() as tmp:
            small = write_image(Path(tmp) / "s.png", 1, size=256)
            exact = write_image(Path(tmp) / "e.png", 2, size=512)
            want = Image.open(small).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            for load in (lambda p: qwen.load_image(p, 512), krea.load_image):
                np.testing.assert_array_equal(np.asarray(load(small)), np.asarray(want))
                np.testing.assert_array_equal(np.asarray(load(exact)), np.asarray(Image.open(exact).convert("RGB")))


class TestRevisions(unittest.TestCase):
    """The hub revision of a config reaches every from_pretrained call; without one, none is passed."""

    @staticmethod
    def loads(callers: dict, run) -> list[tuple[str, dict]]:
        """(name, keyword arguments) of every from_pretrained call made by `run`, with those methods mocked."""
        calls = []

        def fake(name):
            return mock.MagicMock(side_effect=lambda *a, **k: calls.append((name, k)) or mock.MagicMock())

        with contextlib.ExitStack() as stack:
            for name, cls in callers.items():
                stack.enter_context(mock.patch.object(cls, "from_pretrained", fake(name)))
            run()
        return calls

    def check(self, calls: list, callers: dict, revision: str | None) -> None:
        self.assertEqual(sorted(name for name, _ in calls), sorted(callers))
        for name, kwargs in calls:
            self.assertEqual(kwargs.get("revision"), revision, name)
            self.assertEqual("revision" in kwargs, revision is not None, name)

    def test_klein_suspect(self):
        """load_suspect passes the revision to the transformer, the VAE, the tokenizer and the text encoder."""
        import diffusers
        import transformers

        from twintest.suspects import load_suspect

        callers = {"transformer": diffusers.Flux2Transformer2DModel, "vae": diffusers.AutoencoderKLFlux2,
                   "tokenizer": transformers.Qwen2TokenizerFast, "text encoder": transformers.Qwen3ForCausalLM}
        for revision in ("abc123", None):
            def run(revision=revision):
                load_suspect("klein", "org/klein", device="cpu", revision=revision).text_encoder().load()

            self.check(self.loads(callers, run), callers, revision)

    def test_klein_generator(self):
        """The generator reads the revision of its settings for the pipeline and for its text encoder."""
        import diffusers
        import transformers

        from twintest.generators import load_generator

        callers = {"pipeline": diffusers.Flux2KleinPipeline, "tokenizer": transformers.Qwen2TokenizerFast,
                   "text encoder": transformers.Qwen3ForCausalLM}
        settings = {"name": "klein", "model": "org/klein", "steps": 4, "guidance": 1.0, "resolution": 512}
        for revision in ("def456", None):
            def run(revision=revision):
                extra = {"revision": revision} if revision else {}
                load_generator({**settings, **extra}, device="cpu").text_encoder().load()

            self.check(self.loads(callers, run), callers, revision)


if __name__ == "__main__":
    unittest.main()
