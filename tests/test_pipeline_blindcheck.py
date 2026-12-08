"""The model-free blind check of an image dataset (twintest/blindcheck.py) on tiny synthetic datasets (CPU, seconds).

The LPIPS and CLIP features need network weights; they are replaced by fixed random matrices here, and the process
pool by a serial map, so the test computes every other step of the check as it runs on a real dataset.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_support import TWIN_ROLES, recipe_source, require_checks  # noqa: E402

from twintest import blindcheck, test  # noqa: E402
from twintest.data import load_recipes, make_recipes, save_png  # noqa: E402

require_checks()  # the image features need scipy and scikit-image

KS = [1, 2, 3, 4, 5]


class SerialPool:
    """A stand-in for multiprocessing.Pool that maps in the calling process."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, items, chunksize=1):
        return [fn(x) for x in items]


def fake_lpips(recipes, ks, log=print):
    """Symmetric random distances with a zero diagonal (candidates, plus the source of an edit)."""
    rng = np.random.default_rng(0)
    m = len(ks) + 1 + int(recipes[0].source is not None)
    x = rng.uniform(0.1, 0.6, (len(recipes), m, m))
    x = (x + x.transpose(0, 2, 1)) / 2
    x[:, np.arange(m), np.arange(m)] = 0.0
    return x


def fake_clip(recipes, ks, log=print):
    return np.random.default_rng(1).uniform(0.1, 0.3, (len(recipes), len(ks) + 1))


def dataset(root: Path, task: str, n: int = 12, brighter: int = 0) -> list:
    """A dataset of n recipes with 32 px random images; published samples `brighter` levels brighter than twins."""
    recipes = make_recipes(root / task, task, recipe_source(root / f"src_{task}", n=n, size=32), {}, {"published": 0,
                           "twin": 100}, TWIN_ROLES)
    for r in recipes:
        for k, path in enumerate([r.published] + [r.twin(k).path for k in KS + [6, 7]]):
            rng = np.random.default_rng([r.index, k])
            px = rng.integers(0, 200, (32, 32, 3)) + (brighter if k == 0 else 0)
            save_png(Image.fromarray(np.clip(px, 0, 255).astype(np.uint8)), path)
    return load_recipes(root / task)


def run_check(recipes) -> dict:
    with mock.patch.object(blindcheck, "Pool", SerialPool), \
            mock.patch.object(blindcheck, "lpips_matrices", fake_lpips), \
            mock.patch.object(blindcheck, "clip_scores", fake_clip):
        return blindcheck.blind_check(recipes, KS, log=lambda *_: None)


class TestFeatures(unittest.TestCase):
    def test_simple_properties(self):
        """Luminance weights, saturation, sharpness, spectral share and the source features on known images."""
        self.assertAlmostEqual(float(blindcheck.luminance(np.array([1.0, 1.0, 1.0]))), 1.0)
        self.assertAlmostEqual(float(blindcheck.luminance(np.array([0.0, 1.0, 0.0]))), 0.587)
        red = np.zeros((32, 32, 3), np.uint8)
        red[..., 0] = 200
        f = dict(zip(blindcheck.T2I_PIXEL_FEATURES, blindcheck.image_features(red, None, 77), strict=False))
        self.assertEqual((f["mean_R"], f["mean_G"], f["mean_B"], f["saturation"]), (200.0, 0.0, 0.0, 1.0))
        self.assertAlmostEqual(f["luminance_std"], 0.0, places=9)
        self.assertEqual((f["sharpness"], f["png_bytes"]), (0.0, 77.0))
        checker = np.zeros((32, 32, 3), np.uint8)
        checker[(np.add.outer(np.arange(32), np.arange(32)) % 2) == 1] = 255
        f = dict(zip(blindcheck.T2I_PIXEL_FEATURES, blindcheck.image_features(checker, None, 1), strict=False))
        self.assertAlmostEqual(f["high_freq_fraction"], 1.0)  # all energy at 0.5 cycles per pixel
        self.assertEqual(f["saturation"], 0.0)
        wave = np.tile((127 + 100 * np.sin(2 * np.pi * np.arange(32) / 32))[None, :, None], (32, 1, 3)).astype(np.uint8)
        f = dict(zip(blindcheck.T2I_PIXEL_FEATURES, blindcheck.image_features(wave, None, 1), strict=False))
        self.assertLess(f["high_freq_fraction"], 0.01)
        both = blindcheck.image_features(wave, wave, 1)
        self.assertEqual(len(both), len(blindcheck.PIXEL_FEATURES) - 1)
        self.assertEqual(both[-2:], [0.0, 1.0])  # no difference to itself, SSIM 1
        self.assertEqual(len(blindcheck.image_features(wave, None, 1)), len(blindcheck.T2I_PIXEL_FEATURES) - 1)

    def test_candidates_are_treated_alike(self):
        """Reordering the candidates of a recipe reorders the rows of its features and changes nothing else."""
        with tempfile.TemporaryDirectory() as tmp:
            r = dataset(Path(tmp), "edit", n=1)[0]
            paths = r.candidates(KS)
            base = blindcheck.pair_features((r.source, paths))
            self.assertEqual(base.shape, (6, len(blindcheck.PIXEL_FEATURES)))
            order = [3, 0, 5, 1, 4, 2]
            np.testing.assert_allclose(blindcheck.pair_features((r.source, [paths[i] for i in order])), base[order],
                                       rtol=0, atol=1e-9)
            small = np.stack([np.asarray(Image.open(p).convert("RGB").resize((64, 64), Image.Resampling.BOX),
                                         dtype=np.float64) for p in paths])
            mse = ((small[:, None] - small[None]) ** 2).mean((2, 3, 4))
            np.testing.assert_allclose(base[:, -1], mse.sum(1) / 5, rtol=1e-12)


class TestBlindCheck(unittest.TestCase):
    def test_summary_and_seed_rule(self):
        """Each feature is tested per split and direction with its documented relabeling seed; a clean set passes."""
        with tempfile.TemporaryDirectory() as tmp:
            recipes = dataset(Path(tmp), "t2i")
            result = run_check(recipes)
            pixel = np.stack([blindcheck.pair_features((r.source, r.candidates(KS))) for r in recipes])
        names = list(blindcheck.T2I_FEATURES)
        self.assertEqual(result["features"], blindcheck.T2I_FEATURES)
        self.assertEqual(result["n_tests"], len(names) * 3 * 2 * 2)
        self.assertEqual(len(result["tests"]), len(names) * 3 * 2)
        self.assertEqual(result["settings"]["candidates"], ["published"] + [f"twin_{k}" for k in KS])
        self.assertEqual(result["what"], blindcheck.__doc__.strip().splitlines()[0])
        self.assertEqual(result["n_bonferroni_significant"], 0)
        self.assertTrue(result["conclusion"].startswith("No model-free feature"))
        self.assertNotIn("source_vs_published", result["lpips_medians"])
        rows = {(t["feature"], t["split"], t["direction"]): t for t in result["tests"]}
        for k, name in enumerate(blindcheck.T2I_PIXEL_FEATURES):
            for split in ("A", "B", "all"):
                idx = [n for n, r in enumerate(recipes) if split in ("all", r.split)]
                for direction, sign in blindcheck.DIRECTIONS.items():
                    x = sign * pixel[idx, :, k]
                    row = rows[(name, split, direction)]
                    seed = test.relabeling_seed(blindcheck.SEED, "blind", name, split, direction)
                    self.assertEqual(row["p_permutation"],
                                     test.permutation_p_value(x, blindcheck.N_PERMUTATIONS, seed))
                    self.assertEqual(row["p_rank_sum"], test.rank_sum_test(x))
                    self.assertEqual(row["n_recipes"], len(idx))

    def test_a_visible_difference_is_flagged(self):
        """Published samples that are brighter than their twins are found by the color features (edit dataset)."""
        with tempfile.TemporaryDirectory() as tmp:
            result = run_check(dataset(Path(tmp), "edit", brighter=60))
        self.assertEqual(result["features"], blindcheck.FEATURES)
        self.assertGreater(result["n_bonferroni_significant"], 0)
        self.assertIn("survive Bonferroni correction", result["conclusion"])
        self.assertIn("mean_R (all, published higher", result["conclusion"])
        self.assertIn("source_vs_published", result["lpips_medians"])
        lower = [t for t in result["tests"] if t["feature"] == "mean_G" and t["direction"] == "published lower"]
        self.assertTrue(all(t["p_permutation"] > 0.5 for t in lower))


if __name__ == "__main__":
    unittest.main()
