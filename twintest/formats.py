"""Image preprocessing by name: training-format pipelines (how a suspect's trainer may preprocess its training
images) and scoring views (fixed transforms applied to every candidate before it is scored).

A model with `pipeline: <name>` (config.ModelSpec) sees every training sample through that pipeline, drawn afresh per
sample from the sample's own noise seed (suspects/base.py, train_lora). Scoring never uses a training pipeline: a
candidate is scored as its 512 px PNG, or in a fixed scoring view (below).

    format_combined      the full pipeline (data.FORMAT_PIPELINES and data.format_view; not redefined here): JPEG at
                   quality 75, then a random resized crop of scale [0.7, 1.0] (aspect ratio 1), then a bilinear resize
                   of the crop to 640 x 640.
    format_jpeg    the first step of format_combined alone: JPEG at quality 75 (PIL, its default 4:2:0 chroma
                   subsampling), decoded back to RGB; the image keeps its size (512 x 512 for the text-to-image
                   datasets). No random number is drawn: every sample of one image sees the same view.
    format_crop    the second step alone, on the original pixels (no JPEG): a square crop whose area is the
                   fraction scale ~ U[0.7, 1.0] of the image (side = round(sqrt(scale w h))) at a uniformly drawn
                   top-left corner, then a bilinear resize back to 512 x 512, the suspect's training resolution. The
                   draws (scale, top, left, in this order) come from data.pipeline_rng(sample seed), exactly as in
                   format_combined, so a sample seed gives the crop format_combined would give.
    format_resize  the third step alone, on the original pixels (no JPEG, no crop): a bilinear resize of the
                   whole image to 640 x 640, the size of format_combined's views. No random number is drawn.

How the FLUX.2 klein suspect sees a view (base.train_lora encodes each view at its own size; klein.py): a 512 px view
(format_jpeg, format_crop) gives latents (128, 32, 32) = 1024 image tokens, the precomputed position ids, noise of the
usual shape and the noise-level shift of 1024 tokens (klein.MU_512): the code path of an ordinary 512 px sample, only
the pixels differ. A 640 px view (format_resize, format_combined) gives latents (128, 40, 40) = 1600 tokens, position
ids made by the pipeline's helpers for that size, noise of that shape and the shift of 1600 tokens (klein.shift_mu).

format_view hands every pipeline of data.FORMAT_PIPELINES to data.format_view (looked up when called), and
pipeline_record returns its entry of data.FORMAT_PIPELINES unchanged, so format_combined has a single definition.

Scoring views. A config without `score.view` scores each candidate as its PNG. A config with `score.view: <name>`
scores every candidate of a recipe (the published sample and its twins alike) through the fixed function
score_view(image, name), which draws no random number. A suspect whose trainer preprocessed its images can thus be
scored in a view close to the one it was trained on:

    jpeg75      jpeg(image, 75), the view of format_jpeg: the image keeps its size.
    resize640   the RGB image resized to 640 x 640 with PIL's bilinear filter, the view of format_resize; the suspect
                then scores latents of that size (klein: (128, 40, 40), 1600 image tokens; base.score_in_view).
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from twintest import data

# The three steps of format_combined, each alone.
# name -> its steps: jpeg_quality (None = no JPEG), scale (None = no crop), size (None = keep the size)
SINGLE_STEP_PIPELINES = {
    "format_jpeg": {"jpeg_quality": 75, "scale": None, "size": None},
    "format_crop": {"jpeg_quality": None, "scale": (0.7, 1.0), "size": 512},
    "format_resize": {"jpeg_quality": None, "scale": None, "size": 640},
}
assert not set(SINGLE_STEP_PIPELINES) & set(data.FORMAT_PIPELINES)


CROP_SEED_RULE = "data.pipeline_rng: default_rng([sample noise seed, 3])"  # train_info.json of format_combined models


def pipeline_record(name: str) -> dict:
    """The steps of pipeline `name`, as train_info.json records them."""
    if name in data.FORMAT_PIPELINES:
        return data.FORMAT_PIPELINES[name]
    return SINGLE_STEP_PIPELINES[name]


def seed_rule(name: str) -> str:
    """Where a view's random numbers come from, as train_info.json records it (format_combined and format_crop share one
    rule; the other pipelines draw nothing)."""
    if name in data.FORMAT_PIPELINES or SINGLE_STEP_PIPELINES[name]["scale"] is not None:
        return CROP_SEED_RULE
    return "none: the view draws no random number"


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    """Encode as JPEG at `quality` (PIL defaults otherwise) and decode back to RGB, as data.format_view does."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def format_view(image: Image.Image, name: str, seed: int) -> tuple[Image.Image, dict]:
    """The training view of one RGB image under pipeline `name` and the sample seed, and a record of the draw
    {"crop": [left, top, side] or None, "scale": s or None}. format_combined (and every pipeline of
    data.FORMAT_PIPELINES) is data.format_view itself."""
    if name in data.FORMAT_PIPELINES:
        return data.format_view(image, name, seed)
    p = SINGLE_STEP_PIPELINES[name]
    im = image.convert("RGB")
    record = {"crop": None, "scale": None}
    if p["jpeg_quality"] is not None:
        im = jpeg(im, p["jpeg_quality"])
    if p["scale"] is not None:
        w, h = im.size
        rng = data.pipeline_rng(seed)
        scale = float(rng.uniform(*p["scale"]))
        side = int(round(np.sqrt(scale * w * h)))  # aspect ratio 1: side = sqrt(target area)
        assert 0 < side <= min(w, h), (side, w, h)
        top = int(rng.integers(0, h - side + 1))
        left = int(rng.integers(0, w - side + 1))
        im = im.crop((left, top, left + side, top + side))
        record = {"crop": [left, top, side], "scale": scale}
    if p["size"] is not None:
        im = im.resize((p["size"], p["size"]), Image.Resampling.BILINEAR)
    return im, record


# --------------------------------------------------------------------------------------------------------------------
# Scoring views: fixed functions of one image, applied to every candidate of a recipe before it is encoded
# --------------------------------------------------------------------------------------------------------------------
# name -> its steps: jpeg_quality (None = no JPEG), size (None = the image keeps its size). No view crops and no view
# draws a random number, so the view of an image never depends on which candidate it is.
SCORE_VIEWS = {
    "jpeg75": {"jpeg_quality": 75, "size": None},
    "resize640": {"jpeg_quality": None, "size": 640},
}


def view_changes_size(name: str) -> bool:
    """Whether scoring view `name` gives the suspect latents of another size than the candidate's own."""
    return SCORE_VIEWS[name]["size"] is not None


def score_view(image: Image.Image, name: str) -> Image.Image:
    """Scoring view `name` (SCORE_VIEWS) of one image: jpeg75 = jpeg(image, 75), the view of format_jpeg;
    resize640 = the RGB image resized to 640 x 640 with PIL's bilinear filter, the view of format_resize. A pure
    function of the image: the same pixels in, the same pixels out, whatever the candidate, recipe or model."""
    p = SCORE_VIEWS[name]
    im = image.convert("RGB")
    if p["jpeg_quality"] is not None:
        im = jpeg(im, p["jpeg_quality"])
    if p["size"] is not None:
        im = im.resize((p["size"], p["size"]), Image.Resampling.BILINEAR)
    return im
