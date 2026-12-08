"""Preprocessing by name (twintest/formats.py): the training-format pipelines and the scoring views (CPU, seconds)."""

from __future__ import annotations

import io
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from twintest import data as tdata
from twintest import formats


def images() -> list[Image.Image]:
    """Two random 512 px RGB images and one smooth gradient (JPEG behaves differently on smooth content)."""
    rng = np.random.default_rng(8)
    out = [Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)) for _ in range(2)]
    ramp = np.linspace(0, 255, 512, dtype=np.float64)
    smooth = np.stack([np.add.outer(ramp, ramp) / 2, np.tile(ramp, (512, 1)), np.tile(ramp[:, None], (1, 512))], -1)
    out.append(Image.fromarray(smooth.astype(np.uint8)))
    return out


def pixels(im: Image.Image) -> np.ndarray:
    return np.asarray(im)


def jpeg_decoded(im: Image.Image, quality: int = 75) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class TestTrainingPipelines(unittest.TestCase):
    def test_combined_is_data_format_view(self):
        """formats.format_view hands format_combined to data.format_view, looked up at call time."""
        for im in images():
            for seed in (0, 1, 54000000):
                a, rec_a = formats.format_view(im, "format_combined", seed)
                b, rec_b = tdata.format_view(im, "format_combined", seed)
                np.testing.assert_array_equal(pixels(a), pixels(b))
                self.assertEqual(rec_a, rec_b)
        calls = []
        real = tdata.format_view

        def spy(image, name, seed):
            calls.append((name, seed))
            return real(image, name, seed)

        with mock.patch.object(tdata, "format_view", spy):
            formats.format_view(images()[0], "format_combined", 5)
            formats.format_view(images()[0], "format_jpeg", 5)
        self.assertEqual(calls, [("format_combined", 5)])
        self.assertIs(formats.pipeline_record("format_combined"), tdata.FORMAT_PIPELINES["format_combined"])

    def test_jpeg_only(self):
        """format_jpeg is the JPEG step alone: same size, no random draw, the pixels of a q75 JPEG round trip."""
        for im in images():
            v, rec = formats.format_view(im, "format_jpeg", 3)
            np.testing.assert_array_equal(pixels(v), pixels(jpeg_decoded(im)))
            self.assertEqual(v.size, im.size)
            self.assertEqual(rec, {"crop": None, "scale": None})
            np.testing.assert_array_equal(pixels(formats.format_view(im, "format_jpeg", 99)[0]), pixels(v))
            self.assertGreater(np.abs(pixels(v).astype(int) - pixels(im).astype(int)).mean(), 0.1)
        im = images()[0]
        with mock.patch.dict(tdata.FORMAT_PIPELINES, {"t": {"jpeg_quality": 75, "scale": (1.0, 1.0), "size": 512}}):
            combined_jpeg, _ = tdata.format_view(im, "t", 0)
        np.testing.assert_array_equal(pixels(formats.format_view(im, "format_jpeg", 0)[0]), pixels(combined_jpeg))

    def test_crop_only(self):
        """format_crop crops the original pixels with format_combined's draw for the same seed, resized to 512 px."""
        for im in images():
            for seed in (0, 7, 81300011):
                v, rec = formats.format_view(im, "format_crop", seed)
                self.assertEqual(v.size, (512, 512))
                left, top, side = rec["crop"]
                self.assertTrue(0.7 <= rec["scale"] <= 1.0)
                want = im.crop((left, top, left + side, top + side)).resize((512, 512), Image.Resampling.BILINEAR)
                np.testing.assert_array_equal(pixels(v), pixels(want))
                self.assertEqual(rec, tdata.format_view(im, "format_combined", seed)[1])
        im = images()[0]
        with mock.patch.dict(formats.SINGLE_STEP_PIPELINES["format_crop"], {"scale": (1.0, 1.0)}):
            v, rec = formats.format_view(im, "format_crop", 4)
        self.assertEqual(rec["crop"], [0, 0, 512])
        np.testing.assert_array_equal(pixels(v), pixels(im))  # a full crop changes nothing
        crops = {tuple(formats.format_view(im, "format_crop", s)[1]["crop"]) for s in range(40)}
        self.assertGreater(len(crops), 30)

    def test_resize_only(self):
        """format_resize is a bilinear resize of the whole image to 640 x 640, with no random draw."""
        for im in images():
            v, rec = formats.format_view(im, "format_resize", 11)
            np.testing.assert_array_equal(pixels(v), pixels(im.resize((640, 640), Image.Resampling.BILINEAR)))
            self.assertEqual(rec, {"crop": None, "scale": None})
            np.testing.assert_array_equal(pixels(formats.format_view(im, "format_resize", 12)[0]), pixels(v))

    def test_the_three_steps_make_the_combined_pipeline(self):
        """format_combined = resize to 640 px of format_crop's crop of format_jpeg's image, for one sample seed."""
        for im in images():
            for seed in (2, 81100003):
                j, _ = formats.format_view(im, "format_jpeg", seed)
                _, rec = formats.format_view(im, "format_crop", seed)
                left, top, side = rec["crop"]
                composed = j.crop((left, top, left + side, top + side)).resize((640, 640), Image.Resampling.BILINEAR)
                np.testing.assert_array_equal(pixels(composed),
                                              pixels(tdata.format_view(im, "format_combined", seed)[0]))

    def test_records_and_seed_rules(self):
        """train_info.json records each pipeline's steps and where its random numbers come from."""
        self.assertFalse(set(formats.SINGLE_STEP_PIPELINES) & set(tdata.FORMAT_PIPELINES))
        self.assertEqual(formats.pipeline_record("format_jpeg"), {"jpeg_quality": 75, "scale": None, "size": None})
        self.assertEqual(formats.pipeline_record("format_crop"),
                         {"jpeg_quality": None, "scale": (0.7, 1.0), "size": 512})
        self.assertEqual(formats.pipeline_record("format_resize"), {"jpeg_quality": None, "scale": None, "size": 640})
        self.assertEqual(formats.seed_rule("format_combined"), formats.CROP_SEED_RULE)
        self.assertEqual(formats.seed_rule("format_crop"), formats.CROP_SEED_RULE)
        self.assertEqual(formats.CROP_SEED_RULE, "data.pipeline_rng: default_rng([sample noise seed, 3])")
        self.assertTrue(formats.seed_rule("format_jpeg").startswith("none"))
        self.assertTrue(formats.seed_rule("format_resize").startswith("none"))
        with self.assertRaises(KeyError):
            formats.format_view(images()[0], "format_unknown", 0)


class TestScoringViews(unittest.TestCase):
    def test_views_are_the_single_step_training_views(self):
        """jpeg75 is format_jpeg's view and resize640 is format_resize's view, pixel for pixel."""
        for im in images():
            pairs = (("jpeg75", "format_jpeg", im.size), ("resize640", "format_resize", (640, 640)))
            for view, pipeline, size in pairs:
                v = formats.score_view(im, view)
                self.assertEqual(v.size, size)
                np.testing.assert_array_equal(pixels(v), pixels(formats.format_view(im, pipeline, 3)[0]))
        self.assertEqual(set(formats.SCORE_VIEWS), {"jpeg75", "resize640"})
        self.assertEqual((formats.view_changes_size("jpeg75"), formats.view_changes_size("resize640")), (False, True))

    def test_a_view_is_a_pure_function_of_the_image(self):
        """A scoring view draws no random number: the same pixels in give the same pixels out, also for RGBA input."""
        im = images()[1]
        for view in formats.SCORE_VIEWS:
            np.testing.assert_array_equal(pixels(formats.score_view(im, view)), pixels(formats.score_view(im, view)))
            rgba = im.convert("RGBA")
            np.testing.assert_array_equal(pixels(formats.score_view(rgba, view)), pixels(formats.score_view(im, view)))
        with self.assertRaises(KeyError):
            formats.score_view(im, "native")


if __name__ == "__main__":
    unittest.main()
