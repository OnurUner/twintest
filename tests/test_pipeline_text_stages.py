"""The run.py stages of text configs (twintest/text/stages.py) end to end on tiny datasets, with a tiny random Qwen3
model in place of the generator and the suspects (CPU, no download)."""

from __future__ import annotations

import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_support import require_pipeline  # noqa: E402

require_pipeline()  # the rest of this module needs PyTorch and the model libraries

import torch  # noqa: E402
from pipeline_fixtures import (  # noqa: E402
    QUIET,
    ByteTok,
    CharTok,
    CpuAutocast,
    decoded,
    read_json,
    redirect,
    tiny_lm,
)

from twintest import test  # noqa: E402
from twintest.config import DatasetConfig, ExperimentConfig  # noqa: E402
from twintest.data import random_split, read_jsonl, write_jsonl  # noqa: E402
from twintest.text import llm, stages  # noqa: E402
from twintest.text.data import TextRecipe, TextTwin, load_text_recipes, write_text_recipes  # noqa: E402

ROLES = ["test"] * 5 + ["innocent", "reference"]
TWINS = {"test": [1, 2, 3, 4, 5], "innocent": [6], "reference": [7]}
BLIND_SEED = 2026  # the seed of the text blind check's relabelings (twintest/text/stages.py)


def passes_by_hash(task, prompt, s) -> bool:
    """A deterministic stand-in for the selection rule: about four draws in five pass."""
    return zlib.crc32(s["text"].encode()) % 5 != 0


# --------------------------------------------------------------------------------------------------------------------
# Dataset stages: recipes, generate, blindcheck
# --------------------------------------------------------------------------------------------------------------------
def dataset_config(tmp: Path, n_prompts: int = 10) -> DatasetConfig:
    write_jsonl(tmp / "prompts_src" / "manifest.jsonl",
                [{"id": f"p{i:03d}", "index": i, "prompt": f"Question number {i}{'?' * (i % 4)}",
                  "origin": {"row": i}} for i in range(12)])
    raw = {"name": "chat_tiny", "task": "chat", "recipes": str(tmp / "prompts_src"), "data_dir": str(tmp / "chat_tiny"),
           "generator": {"name": "llm", "model": "tiny", "revision": "generator-revision", "temperature": 0.7,
                         "top_p": 0.8, "top_k": 20, "max_new_tokens": 6, "batch_prompts": 4, "template": {}},
           "seeds": {"sample": 100, "split": 7}, "twins": TWINS,
           "text": {"n_prompts": n_prompts, "n_recipes": 6, "samples": 8, "draws": 12, "chunk_prompts": 5,
                    "n_split_a": 3}}
    (tmp / "data.yaml").write_text(yaml.safe_dump(raw))
    return DatasetConfig.load(tmp / "data.yaml")


def recording_load_lm(calls: list, tokenizer):
    """A stand-in for llm.load_lm that records its keyword arguments and returns the tiny model."""

    def load_lm(*args, **kwargs):
        calls.append(kwargs)
        return tiny_lm(), tokenizer

    return load_lm


class TestDatasetStages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmpdir.name)
        cls.data = dataset_config(cls.tmp)
        cls.log, cls.loads = [], []
        with mock.patch.object(llm, "load_lm", recording_load_lm(cls.loads, CharTok())), \
                mock.patch.object(stages, "passes", passes_by_hash), \
                mock.patch.object(torch.cuda, "get_device_name", lambda *a: "cpu"):
            stages.recipes(cls.data, cls.log.append)
            stages.generate(cls.data, cls.log.append)
            stages.blindcheck(cls.data, cls.log.append)

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_recipes_stage(self):
        """The recipes stage keeps the first n_prompts prompts of the source and refuses a source that is too short."""
        prompts = read_jsonl(self.data.data_dir / "prompts.jsonl")
        self.assertEqual([p["id"] for p in prompts], [f"p{i:03d}" for i in range(10)])
        self.assertEqual((self.data.data_dir / "README.md").read_text(), stages.text_dataset_readme(self.data))
        with tempfile.TemporaryDirectory() as tmp:
            short = dataset_config(Path(tmp), n_prompts=20)
            with self.assertRaises(AssertionError):
                stages.recipes(short, QUIET)

    def test_main_draws_follow_the_seed_rule(self):
        """Chunk c of the prompts is sampled with seed sample + 10000 c; samples.jsonl holds every draw."""
        main = read_jsonl(self.data.data_dir / "samples.jsonl")
        prompts = read_jsonl(self.data.data_dir / "prompts.jsonl")
        n_chunks = len({r["prompt_id"] for r in main}) // 5
        self.assertGreaterEqual(n_chunks, 1)
        model, tok = tiny_lm(), CharTok()
        for c in range(n_chunks):
            part = prompts[5 * c:5 * c + 5]
            want = llm.sample(model, tok, [p["prompt"] for p in part], 12, self.data.generator, 100 + 10000 * c,
                              QUIET)
            got = [[{k: r[k] for k in ("text", "n_tokens", "finished")} for r in main if r["prompt_id"] == p["id"]]
                   for p in part]
            self.assertEqual(got, want)
        self.assertEqual([r["passes"] for r in main], [passes_by_hash("chat", None, r) for r in main])

    def test_kept_recipes_follow_the_selection_rule(self):
        """Kept prompts have enough passing draws; their first passing draws are k = 0..7; the split comes after."""
        rows = read_jsonl(self.data.data_dir / "samples.jsonl")
        by_prompt: dict[str, list] = {}
        for r in rows:
            by_prompt.setdefault(r["prompt_id"], []).append(r)
        kept = [pid for pid, draws in by_prompt.items() if sum(d["passes"] for d in draws) >= 8][:6]
        recs = load_text_recipes(self.data.data_dir)
        self.assertEqual([r.id for r in recs], kept)
        self.assertEqual([r.split for r in recs], random_split(len(kept), 3, 7))
        for r in recs:
            good = [d for d in by_prompt[r.id] if d["passes"]][:8]
            self.assertEqual(r.published, good[0]["text"])
            self.assertEqual([r.response(k) for k in range(1, 8)], [d["text"] for d in good[1:]])
            self.assertEqual([t.role for t in r.twins if t.k <= 7], ROLES)
        record = read_json(self.data.data_dir / "generation.json")
        self.assertEqual((record["n_recipes"], record["n_split_A"], record["kept_per_prompt"]), (len(kept), 3, 8))
        self.assertEqual(record["versions"]["gpu"], "cpu")

    def test_blind_check(self):
        """The text blind check tests five model-free properties two-sided, with the documented relabeling seeds."""
        result = read_json(self.data.data_dir / "blind_check.json")
        self.assertEqual(sorted(result["test"]), ["n_chars", "n_lines", "n_tokens", "n_words", "zlib_ratio"])
        self.assertIn("Test twins:", result["conclusion"])
        recs = load_text_recipes(self.data.data_dir)
        s = np.array([[len(r.response(k)) for k in range(6)] for r in recs], dtype=float)
        hi = test.twin_test(s, 20000, test.relabeling_seed(BLIND_SEED, "blind/chat_tiny/test", "n_chars", "high"))
        lo = test.twin_test(-s, 20000, test.relabeling_seed(BLIND_SEED, "blind/chat_tiny/test", "n_chars", "low"))
        self.assertEqual(result["test"]["n_chars"]["p_two_sided"], min(1.0, 2 * min(hi["p"], lo["p"])))
        self.assertEqual(result["test"]["n_chars"]["n_recipes"], len(recs))

    def test_generator_revision(self):
        """The generate stage loads the generator at the revision its settings name."""
        self.assertEqual(self.loads, [{"revision": "generator-revision"}])

    def test_finished_stages_are_skipped(self):
        """Each dataset stage leaves an existing output as it is."""
        before = (self.data.data_dir / "manifest.jsonl").read_text()
        log = []
        stages.recipes(self.data, log.append)
        stages.generate(self.data, log.append)
        stages.blindcheck(self.data, log.append)
        self.assertEqual(sum("skipped" in line for line in log), 3)
        self.assertEqual((self.data.data_dir / "manifest.jsonl").read_text(), before)


class TestKeyedDataset(unittest.TestCase):
    def test_recipes_stage_without_a_prompt_source(self):
        """A keyed config has no prompt source: the recipes stage stops with advice, or skips its written manifest."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = {"name": "chat_tiny_keyed", "task": "chat", "data_dir": str(tmp / "keyed"),
                   "generator": {"name": "llm", "model": "tiny"}, "seeds": {}, "twins": TWINS}
            (tmp / "keyed.yaml").write_text(yaml.safe_dump(raw))
            data = DatasetConfig.load(tmp / "keyed.yaml")
            self.assertIsNone(data.recipe_source)
            with self.assertRaises(SystemExit) as cm:
                stages.recipes(data, QUIET)
            self.assertIn("manifest.jsonl is missing and the config names no prompt source", str(cm.exception.code))
            self.assertIn("python -m twintest.keys assign", str(cm.exception.code))
            self.assertFalse(data.data_dir.exists())
            write_text_recipes(data.data_dir, tiny_recipes(2))
            log = []
            stages.recipes(data, log.append)
            self.assertEqual(len(log), 1)
            self.assertIn("manifest.jsonl exists, skipped", log[0])
            self.assertEqual(sorted(p.name for p in data.data_dir.iterdir()), ["items", "manifest.jsonl"])


class TestDatasetReadme(unittest.TestCase):
    def test_selection_sentence(self):
        """The dataset README states the selection rule with the config's numbers."""
        with tempfile.TemporaryDirectory() as tmp:
            data = dataset_config(Path(tmp))
            text = stages.text_dataset_readme(data)
            math_text = stages.text_dataset_readme(DatasetConfig(**{**data.__dict__, "task": "math"}))
        self.assertIn("The generator draws 12 responses per prompt.", text)
        self.assertIn("A prompt is kept when at least 8 of its 12 draws pass; its first 8 passing draws, in draw "
                      "order, are k = 0 (published) and the twins k = 1-7.", text)
        self.assertIn("split at random into A (3) and B (3)", text)
        self.assertNotIn("boxed answer is correct", text)
        self.assertIn("boxed answer is correct", math_text)

    def test_selection_rule(self):
        """A response passes when it finished; a math response also needs the right boxed answer."""
        right, wrong = "so \\boxed{12}", "so \\boxed{13}"
        prompt = {"answer": "12"}
        self.assertTrue(stages.passes("chat", {}, {"text": wrong, "finished": True}))
        self.assertFalse(stages.passes("chat", {}, {"text": right, "finished": False}))
        self.assertTrue(stages.passes("math", prompt, {"text": right, "finished": True}))
        self.assertFalse(stages.passes("math", prompt, {"text": wrong, "finished": True}))
        self.assertFalse(stages.passes("math", prompt, {"text": right, "finished": False}))


# --------------------------------------------------------------------------------------------------------------------
# Experiment stages: train and score every kind of model
# --------------------------------------------------------------------------------------------------------------------
def tiny_recipes(n: int = 8) -> list[TextRecipe]:
    """n recipes (A and B alternating) with twins 1-7; recipe r0's twin 3 repeats its published response."""
    out = []
    for j in range(n):
        twins = [TextTwin(k, ROLES[k - 1], f"tw{k} {j}", 3) for k in range(1, 8)]
        if j == 0:
            twins[2] = TextTwin(3, "test", f"pub {j}", 3)
        out.append(TextRecipe(f"r{j}", j, "AB"[j % 2], "chat", f"q{j}?", f"pub {j}", 3, tuple(twins), {}))
    return out


def write_data(tmp: Path) -> None:
    """Dataset ds (8 recipes), its training copies, and 12 rows of other data."""
    recs = tiny_recipes()
    write_text_recipes(tmp / "ds", recs)
    write_jsonl(tmp / "ds_adv" / "train_copies.jsonl",
                [{"id": r.id, "k": k, "text": f"copy{k} {r.id}", "finished": True}
                 for r in recs if r.split == "A" for k in range(37, 30, -1)])
    write_jsonl(tmp / "ds_twohop" / "train_copies.jsonl",
                [{"id": r.id, "k": 41, "text": f"suspect {r.id}", "finished": True} for r in recs if r.split == "A"])
    write_jsonl(tmp / "ds_para_strong" / "train_copies.jsonl",
                [{"id": r.id, "k": k, "text": f"para {k} {r.id}", "finished": True}
                 for r in recs if r.split == "A" for k in (0, 6)])
    write_jsonl(tmp / "other" / "manifest.jsonl",
                [{"id": f"o{i}", "index": i, "prompt": f"other q{i}", "response": f"other a{i}"} for i in range(12)])
    data = {"name": "ds", "task": "chat", "generator": {"name": "llm", "model": "x"}, "seeds": {}, "twins": TWINS,
            "data_dir": str(tmp / "ds")}
    (tmp / "data.yaml").write_text(yaml.safe_dump(data))


def experiment(tmp: Path, name: str, models: dict) -> ExperimentConfig:
    """A tiny text experiment on dataset ds whose outputs go to tmp/<name>; the suspect has a pinned revision."""
    exp = {"name": name, "description": str(tmp / name), "data": str(tmp / "data.yaml"),
           "other_data": str(tmp / "other"),
           "suspect": {"family": "qwen3", "model": "tiny", "revision": "suspect-revision", "max_length": 200},
           "train": {"lora_rank": 4, "lora_alpha": 4, "lr": 1e-2, "betas": [0.9, 0.999], "eps": 1e-8,
                     "weight_decay": 0.0, "max_grad_norm": 1.0, "batch_size": 2, "micro_batch": 2,
                     "full_ft_lr": 1e-4},
           "score": {"candidates": [1, 2, 3, 4, 5, 6, 7], "max_tokens": 4096, "max_logits": 4096},
           "models": {"base": {"score_on": ["A", "B"]}, **models}}
    (tmp / f"{name}.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))  # the model order is the training order
    return redirect(ExperimentConfig.load(tmp / f"{name}.yaml"), tmp / name)


MODELS = {
    "guilty": {"images": "published", "other_rows": 4, "order_seed": 1, "lora_seed": 0},
    "innocent": {"images": "innocent", "other_rows": 4, "order_seed": 1, "score_on": ["A"]},
    "reference": {"images": "reference", "other_rows": 4, "order_seed": 3, "schedule": "per_epoch", "epochs": 2},
    "reference_other_only": {"images": "reference", "other_rows": 4, "transform": "other_only"},
    "guilty_small": {"images": "published", "other_rows": 3, "recipe_rows": 2, "recipe_seed": 3650},
    "guilty_full": {"images": "published", "other_rows": 2, "order_seed": 1, "full_ft": True},
    "guilty_copies": {"images": "published", "other_rows": 4, "order_seed": 8, "transform": "adv",
                      "copies_per_recipe": 3},
    "guilty_copies_continued": {"images": "published", "other_rows": 4, "order_seed": 8, "transform": "adv_only",
                                "copies_per_recipe": 2, "init_from": "guilty"},
    "trained_on_suspect": {"images": "published", "other_rows": 4, "order_seed": 9, "transform": "twohop",
                           "copies_from": "TMP/ds_twohop"},
    "guilty_paraphrased": {"images": "published", "other_rows": 4, "order_seed": 1, "transform": "para_strong"},
}


class TestExperimentStages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmpdir.name)
        write_data(cls.tmp)
        models = {name: {k: (v.replace("TMP", str(cls.tmp)) if isinstance(v, str) else v) for k, v in spec.items()}
                  for name, spec in MODELS.items()}
        cls.cfg = experiment(cls.tmp, "tiny", models)
        cls.out = cls.tmp / "tiny"
        # real suspects of a second experiment: the trained models of the first, given by their folders
        cls.suspects = experiment(cls.tmp, "suspects", {
            "suspect_adapter": {"lora": str(cls.out / "models" / "guilty")},
            "suspect_full": {"lora": str(cls.out / "models" / "guilty_full"), "score_on": ["A"]}})
        cls.rows, cls.loads = {}, []
        real = llm.train_lora

        def spy(model, tok, pairs, epochs, recipe, seed, folder, info, log, label, init=None, full_ft=False):
            cls.rows[label] = [decoded(q) for _, q in pairs]
            return real(model, tok, pairs, epochs, recipe, seed, folder, info, log, label, init, full_ft)

        with mock.patch.object(llm, "load_lm", recording_load_lm(cls.loads, ByteTok())), \
                mock.patch.object(llm, "train_lora", spy), CpuAutocast():
            for cfg in (cls.cfg, cls.suspects):
                stages.train(cfg, QUIET)
                stages.score(cfg, QUIET)
        cls.info = {n: read_json(cls.out / "models" / n / "train_info.json") for n in cls.cfg.models}

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def losses(self, name: str, experiment: str = "tiny") -> dict:
        with np.load(self.tmp / experiment / "losses" / f"{name}.npz") as z:
            return {k: z[k] for k in z.files}

    def test_every_model_is_made_and_scored(self):
        """Every model has a train_info.json and a finite loss table over the published sample and twins 1-7."""
        for name, spec in self.cfg.models.items():
            t = self.losses(name)
            n = 4 if spec.score_on == ("A",) else 8
            self.assertEqual(t["losses"].shape, (n, 8, 1), name)
            self.assertTrue(np.isfinite(t["losses"]).all(), name)
            self.assertEqual(t["candidates"].tolist(), list(range(8)))
            self.assertEqual(t["splits"].tolist(), ["A", "B"] * 4 if n == 8 else ["A"] * 4)
            self.assertEqual((int(t["noise_draws"]), int(t["noise_seed"]), int(t["order_seed"])), (1, 0, 0), name)
        self.assertEqual(self.info["base"], {"model": "base", "role": "base", "start_model": "tiny", "same_as": None})

    def test_suspect_revision(self):
        """Training and scoring load the suspect's base model at the revision the config names."""
        self.assertGreater(len(self.loads), 2)
        self.assertEqual({k.get("revision") for k in self.loads}, {"suspect-revision"})

    def test_training_rows(self):
        """Each kind of model trains on the rows its options describe (published, twin 6, twin 7, copies, ...)."""
        a = [f"r{j}" for j in (0, 2, 4, 6)]
        other = [f"other a{i}" for i in range(4)]
        self.assertEqual(sorted(self.rows["guilty"]), sorted([f"pub {j}" for j in (0, 2, 4, 6)] + other))
        self.assertEqual(sorted(self.rows["innocent"]), sorted([f"tw6 {j}" for j in (0, 2, 4, 6)] + other))
        self.assertEqual(sorted(self.rows["reference"]), sorted([f"tw7 {j}" for j in (0, 2, 4, 6)] + other))
        self.assertEqual(self.rows["reference_other_only"], other)
        self.assertEqual(len([x for x in self.rows["guilty_small"] if x.startswith("pub")]), 2)
        self.assertEqual(sorted(x for x in self.rows["guilty_copies"] if x.startswith("copy")),
                         sorted(f"copy{k} {i}" for k in (31, 32, 33) for i in a))
        self.assertFalse(any(x.startswith("pub") for x in self.rows["guilty_copies_continued"]))
        self.assertEqual(sorted(x for x in self.rows["trained_on_suspect"] if x.startswith("suspect")),
                         sorted(f"suspect {i}" for i in a))
        self.assertEqual(sorted(x for x in self.rows["guilty_paraphrased"] if x.startswith("para")),
                         sorted(f"para 0 {i}" for i in a))
        self.assertNotIn("suspect_adapter", self.rows)  # a suspect given by its folder is never trained

    def test_training_records(self):
        """train_info.json records what each model was trained on and how it was made."""
        on = {n: i.get("trained_on", {}) for n, i in self.info.items()}
        self.assertEqual(on["guilty"]["n_recipe_rows"], 4)
        self.assertEqual(on["guilty"]["share_of_recipe_rows"], 0.5)
        self.assertEqual(on["guilty"]["split"], "A")
        self.assertNotIn("copies_from", on["guilty"])
        self.assertEqual(self.info["reference"]["role"], "reference")
        self.assertEqual(on["guilty_copies"]["copies_from"], str(self.tmp / "ds_adv"))  # the default folder
        self.assertEqual(on["guilty_copies"]["n_recipe_rows"], 4 + 12)
        self.assertEqual(on["guilty_copies_continued"]["n_recipe_rows"], 8)
        self.assertIsNotNone(self.info["guilty_copies_continued"]["init_adapter"])
        self.assertEqual(on["guilty_small"]["n_recipe_rows"], 2)
        self.assertEqual(on["reference_other_only"]["n_recipe_rows"], 0)
        self.assertTrue(self.info["guilty_full"]["full_fine_tuning"])
        self.assertTrue((self.out / "models" / "guilty_full" / "config.json").exists())
        self.assertEqual(self.info["guilty_paraphrased"]["variant"]["transform"], "para_strong")

    def test_suspects_given_by_their_folders(self):
        """A `lora` suspect, adapter or fully fine-tuned model, gets the losses of those weights, not the base's."""
        folder = self.tmp / "suspects" / "models"
        record = read_json(folder / "suspect_adapter" / "train_info.json")
        self.assertEqual((record["role"], record["lora"]), ("suspect", str(self.out / "models" / "guilty")))
        self.assertFalse((folder / "suspect_adapter" / "adapter_config.json").exists())
        for suspect, trained in (("suspect_adapter", "guilty"), ("suspect_full", "guilty_full")):
            got, want = self.losses(suspect, "suspects"), self.losses(trained)
            rows = [want["recipe_ids"].tolist().index(i) for i in got["recipe_ids"]]
            for key in ("losses", "nll_sum", "mink20"):
                np.testing.assert_array_equal(got[key], want[key][rows], err_msg=f"{suspect} {key}")
            base = self.losses("base")
            self.assertFalse(np.array_equal(got["losses"], base["losses"][rows]), suspect)

    def test_identical_responses_tie_exactly(self):
        """A twin whose tokens equal the published response's gets the same loss bit for bit, under every model."""
        for name in self.cfg.models:
            t = self.losses(name)
            row = t["recipe_ids"].tolist().index("r0")
            self.assertEqual(t["losses"][row, 0, 0], t["losses"][row, 3, 0], name)
            self.assertEqual(t["nll_sum"][row, 0], t["nll_sum"][row, 3], name)

    def test_loss_arrays(self):
        """Each table holds the mean, sum and count of the token losses and the mean of their highest 20%."""
        v = [np.array([1.0, 2.0, 3.0, 4.0, 10.0]), np.array([0.5]), np.array([2.0, 2.0]), np.array([1.0, 3.0])]
        got = stages.loss_arrays(v, 2, 2)
        np.testing.assert_allclose(got["losses"][:, :, 0], [[4.0, 0.5], [2.0, 2.0]])
        np.testing.assert_allclose(got["nll_sum"], [[20.0, 0.5], [4.0, 4.0]])
        np.testing.assert_allclose(got["n_tokens"], [[5, 1], [2, 2]])
        np.testing.assert_allclose(got["mink20"], [[10.0, 0.5], [2.0, 3.0]])

    def test_finished_models_are_skipped(self):
        """A second train and score call finds every model and table and does nothing."""
        log = []
        with mock.patch.object(llm, "load_lm", side_effect=AssertionError("nothing should be loaded")):
            stages.train(self.cfg, log.append)
            stages.score(self.cfg, log.append)
        self.assertEqual(sum("exists, skipped" in line for line in log), len(self.cfg.models))
        self.assertIn("score: every model is scored, skipped", log)


if __name__ == "__main__":
    unittest.main()
