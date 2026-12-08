"""Every config of the repository loads and describes the paper's default training."""

import sys
import unittest
from pathlib import Path

import yaml

from twintest.config import DatasetConfig, ExperimentConfig, load_config

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ["t2i_klein", "t2i_qwen", "t2i_krea", "t2i_krea_to_klein", "edit_klein", "edit_klein_to_qwen", "edit_qwen",
            "edit_qwen_to_klein", "chat_qwen", "chat_qwen_to_olmo", "chat_olmo", "chat_olmo_to_qwen", "math_qwen",
            "math_qwen_to_olmo"]
PUBLISHED = {"t2i_klein": 216, "t2i_qwen": 1500, "t2i_krea": 1464, "t2i_krea_to_klein": 1464, "edit_klein": 1068,
             "edit_klein_to_qwen": 1068, "edit_qwen": 1500, "edit_qwen_to_klein": 1500}


class Configs(unittest.TestCase):
    def test_every_config_loads(self):
        """Dataset and experiment configs parse into their dataclasses."""
        paths = sorted((ROOT / "configs").rglob("*.yaml"))
        self.assertEqual(len(paths), 44)
        kinds = [type(load_config(p)) for p in paths]
        self.assertEqual(kinds.count(DatasetConfig), 16)
        self.assertEqual(kinds.count(ExperimentConfig), 28)

    def test_settings(self):
        """Each of the fourteen settings has three guilty, three innocent and three reference models."""
        for s in SETTINGS:
            cfg = ExperimentConfig.load(ROOT / "configs" / f"{s}.yaml")
            refs = ExperimentConfig.load(ROOT / "configs" / f"{s}_references.yaml")
            roles = [m.role for m in cfg.models.values()]
            self.assertEqual({r: roles.count(r) for r in set(roles)}, {"guilty": 3, "innocent": 3, "reference": 3}, s)
            self.assertEqual([m.role for m in refs.models.values()], ["reference"] * 3, s)
            self.assertEqual(cfg.data.name, refs.data.name, s)
            self.assertTrue(cfg.data.name.endswith("_keyed"), s)
            self.assertEqual(cfg.suspect["model"], refs.suspect["model"], s)
            for name in cfg.test["references"]:
                self.assertEqual(cfg.models[name].same_as, f"{s}_references/{name}")
                self.assertIn(name, refs.models)
            self.assertEqual(cfg.test["candidates"], [1, 2, 3, 4, 5])
            self.assertEqual(cfg.test["alpha"], 0.001)

    def test_default_training(self):
        """Guilty and innocent models: one epoch, 15% published samples, as many rows of public data for both;
        references: two epochs at half the rank on 1,700 rows of other public data."""
        for s in SETTINGS:
            cfg = ExperimentConfig.load(ROOT / "configs" / f"{s}.yaml")
            refs = ExperimentConfig.load(ROOT / "configs" / f"{s}_references.yaml")
            n = PUBLISHED.get(s, 300)
            for i in (1, 2, 3):
                g, inn = cfg.models[f"guilty_{i}"], cfg.models[f"innocent_{i}"]
                self.assertAlmostEqual(n / (n + g.other_rows), 0.15, places=9, msg=s)
                self.assertEqual((g.epochs, g.schedule), (1, "single_pass"), s)
                self.assertEqual((g.other_rows, g.epochs, g.schedule), (inn.other_rows, inn.epochs, inn.schedule), s)
                self.assertEqual((g.images, inn.images), ("published", "innocent"), s)
                r = refs.models[f"reference_{i}"]
                self.assertEqual((r.epochs, r.schedule, r.other_rows), (2, "per_epoch", 1700), s)
            self.assertEqual(refs.train["lora_rank"] * 2, cfg.train["lora_rank"], s)
            self.assertNotEqual(cfg.other_data, refs.other_data, s)

    def test_scoring(self):
        """Image models: two noise levels and eight noise draws, twin 6 scored for the check; text: twins 1-7."""
        for s in SETTINGS:
            cfg = ExperimentConfig.load(ROOT / "configs" / f"{s}.yaml")
            refs = ExperimentConfig.load(ROOT / "configs" / f"{s}_references.yaml")
            self.assertEqual(cfg.score, refs.score, s)
            if cfg.data.is_text:
                self.assertEqual(cfg.score["candidates"], [1, 2, 3, 4, 5, 6, 7])
            else:
                self.assertEqual(cfg.score["sigmas"], [0.5, 0.75])
                self.assertEqual(cfg.score["candidates"], [1, 2, 3, 4, 5, 6])
                seeds = cfg.noise_seeds()
                self.assertEqual(len(seeds), 8)
                self.assertEqual(seeds[3] - seeds[0], 300000)

    def test_datasets(self):
        """Every dataset has a generation config and a keyed config with the same generator and twin roles."""
        for path in sorted((ROOT / "configs" / "data").glob("*_keyed.yaml")):
            keyed = DatasetConfig.load(path)
            source = DatasetConfig.load(path.with_name(path.name.replace("_keyed", "")))
            self.assertEqual(keyed.generator, source.generator, path.name)
            self.assertEqual(keyed.twins, {"test": [1, 2, 3, 4, 5], "innocent": [6], "reference": [7]})
            self.assertEqual(source.twins, keyed.twins)
            self.assertIsNotNone(source.recipe_source)
            self.assertIsNone(keyed.recipe_source)
            if not source.is_text:
                self.assertEqual(source.published, PUBLISHED[source.name], source.name)

    def test_model_revisions(self):
        """Every model that a config loads from the hub is pinned to a revision (a 40-character commit hash)."""
        commit = r"^[0-9a-f]{40}$"
        for path in sorted((ROOT / "configs" / "data").glob("*.yaml")):
            generator = DatasetConfig.load(path).generator
            self.assertRegex(generator["revision"], commit, path.name)
            if "text_and_vae_model" in generator:
                self.assertRegex(generator["text_and_vae_revision"], commit, path.name)
        revisions = {}
        for path in sorted((ROOT / "configs").glob("*.yaml")):
            suspect = ExperimentConfig.load(path).suspect
            self.assertRegex(suspect["revision"], commit, path.name)
            revisions.setdefault(suspect["model"], set()).add(suspect["revision"])
        self.assertEqual({model: len(r) for model, r in revisions.items()}, dict.fromkeys(revisions, 1))
        self.assertEqual(len(revisions), 5)  # three image base models and two language models

    def test_default_stages(self):
        """A dataset config runs its three stages; a setting trains, scores and tests; its reference models, which
        the setting's config tests against, are only trained and scored."""
        sys.path.insert(0, str(ROOT))  # run.py is the script at the repository root
        import run

        self.assertEqual(run.default_stages(DatasetConfig.load(ROOT / "configs" / "data" / "t2i_klein.yaml")),
                         ["recipes", "generate", "blindcheck"])
        for s in SETTINGS:
            self.assertEqual(run.default_stages(ExperimentConfig.load(ROOT / "configs" / f"{s}.yaml")),
                             ["train", "score", "test"])
            self.assertEqual(run.default_stages(ExperimentConfig.load(ROOT / "configs" / f"{s}_references.yaml")),
                             ["train", "score"])

    def test_missing_extra(self):
        """A stage that cannot import an optional package names the extra to install."""
        sys.path.insert(0, str(ROOT))
        import run

        self.assertEqual(run.missing_extra(ModuleNotFoundError(name="torch")), "pipeline")
        self.assertEqual(run.missing_extra(ModuleNotFoundError(name="transformers.models")), "pipeline")
        self.assertEqual(run.missing_extra(ModuleNotFoundError(name="skimage.metrics")), "checks")
        self.assertIsNone(run.missing_extra(ModuleNotFoundError(name="something_else")))
        declared = (ROOT / "pyproject.toml").read_text()
        for extra in run.EXTRAS:
            self.assertIn(f"\n{extra} = [", declared)

    def test_no_development_names(self):
        """Configs use the vocabulary of the paper."""
        for path in sorted((ROOT / "configs").rglob("*.yaml")):
            text = path.read_text().lower()
            for word in ("shadow", "calib", "audit", "study"):
                self.assertNotIn(word, text, path.name)
            self.assertIsInstance(yaml.safe_load(text), dict)


if __name__ == "__main__":
    unittest.main()
