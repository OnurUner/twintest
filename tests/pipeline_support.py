"""Helpers of the pipeline tests that need only the base installation (numpy, pyyaml, pillow).

Small image datasets written to temporary folders, and the checks that skip a test module whose optional
dependencies are not installed: the `pipeline` extra (PyTorch and the model libraries) or the `checks` extra (the
model-free blind check of an image dataset).
"""

from __future__ import annotations

import importlib
import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from twintest.data import Recipe, TrainingPair, Twin, write_jsonl

QUIET = lambda *a, **k: None  # noqa: E731  (a log function that prints nothing)
TWIN_ROLES = {"test": [1, 2, 3, 4, 5], "innocent": [6], "reference": [7]}

PIPELINE_EXTRA = "needs the pipeline extra: pip install -e '.[pipeline]'"
CHECKS_EXTRA = "needs the checks extra: pip install -e '.[checks]'"
PIPELINE_MODULES = ("torch", "diffusers", "transformers", "peft", "safetensors")
CHECKS_MODULES = ("scipy", "skimage")


# --------------------------------------------------------------------------------------------------------------------
# Optional dependencies
# --------------------------------------------------------------------------------------------------------------------
def missing(modules) -> list[str]:
    """The modules of `modules` that cannot be imported."""
    out = []
    for name in modules:
        try:
            importlib.import_module(name)
        except ImportError:
            out.append(name)
    return out


def require(reason: str, modules) -> None:
    """Skip the calling test module when one of `modules` cannot be imported."""
    gone = missing(modules)
    if gone:
        raise unittest.SkipTest(f"{reason} ({', '.join(gone)} not installed)")


def require_pipeline() -> None:
    require(PIPELINE_EXTRA, PIPELINE_MODULES)


def require_checks() -> None:
    require(CHECKS_EXTRA, CHECKS_MODULES)


def has_checks() -> bool:
    return not missing(CHECKS_MODULES)


# --------------------------------------------------------------------------------------------------------------------
# Image files and image datasets
# --------------------------------------------------------------------------------------------------------------------
def write_image(path: Path, seed: int, size: int = 512) -> Path:
    """A random RGB PNG of size x size pixels drawn from `seed`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)).save(path)
    return path


def recipe_source(root: Path, n: int = 4, size: int = 8) -> Path:
    """A prompt source folder (COCO-like rows: caption, edit instruction, source photo), splits A and B alternating."""
    src = root / "recipes"
    rows = []
    for j in range(n):
        folder = src / "items" / f"{j:04d}"
        folder.mkdir(parents=True)
        Image.new("RGB", (size, size), (j, 0, 0)).save(folder / "source.png")
        rows.append({"id": f"{j:04d}", "index": j, "split": "AB"[j % 2], "coco_id": 100 + j, "caption": f"cap {j}",
                     "caption_id": 1000 + j, "instruction": f"edit {j}", "edit_type": "add",
                     "source": f"items/{j:04d}/source.png"})
    write_jsonl(src / "manifest.jsonl", rows)
    return src


def image_recipes(folder: Path, n: int = 4, ks=(1, 2), edit: bool = False, size: int = 512) -> list[Recipe]:
    """n recipes with random images (published sample, twins ks, and a source photo for edits); split A for even j."""
    out = []
    for j in range(n):
        d = folder / f"r{j}"
        twins = tuple(Twin(k, write_image(d / f"twin_{k}.png", 100 * j + k, size), k, "test") for k in ks)
        src = write_image(d / "source.png", 1000 + j, size) if edit else None
        out.append(Recipe(f"r{j}", j, "A" if j % 2 == 0 else "B", "edit" if edit else "t2i", f"prompt {j}", src,
                          write_image(d / "published.png", 7 * j, size), j, twins, {}, {}))
    return out


def training_pairs_on_disk(folder: Path, n_recipe: int = 3, n_other: int = 3) -> list[TrainingPair]:
    """Text-to-image training pairs: n_recipe published samples, then n_other rows of other data."""
    pairs = [TrainingPair(None, write_image(folder / f"p{j}.png", j), f"recipe {j}", j, "recipe")
             for j in range(n_recipe)]
    pairs += [TrainingPair(None, write_image(folder / f"o{i}.png", 50 + i), f"other {i}", 100000 + i, "other")
              for i in range(n_other)]
    return pairs


def read_json(path: Path):
    return json.loads(Path(path).read_text())
