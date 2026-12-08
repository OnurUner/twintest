"""What every generator shares: the loop that makes all missing images of a dataset.

The published image and every twin of a recipe come from ONE AND THE SAME generator call; only the seed differs.
The seeds follow the rule of the dataset config (data.seed_rule): by recipe index (data.published_seed = published +
j, data.twin_seed = twin + 100 j + k), or keyed (twintest.keys.keyed_seed: each seed is derived from a secret key,
the prompt id and the slot; a released dataset may keep its index seeds and key only the twins). This is what makes
the published image and its twins exchangeable: the owner, re-running the call with new seeds, draws from the
distribution that produced the published image. Each call uses a CPU generator
`torch.Generator("cpu").manual_seed(seed)` and returns uint8 RGB pixels (data.to_uint8).

Prompts are embedded on the fly: for each window of recipes, the denoiser waits on the CPU while the family's text
encoder embeds the prompts on the GPU (twintest.suspects.base.embed_conditions).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from twintest.data import Recipe, save_png
from twintest.suspects.base import TextEncoder, embed_conditions, to_device


class Generator:
    name = ""
    prompt_window = 600  # recipes whose prompts are embedded in one go (their conditioning waits on the CPU)
    settings: dict
    device: str

    def text_encoder(self) -> TextEncoder:
        raise NotImplementedError

    def condition_key(self, text: str, source: Path | None):
        raise NotImplementedError

    def denoiser(self) -> torch.nn.Module:
        """The large module that waits on the CPU while the text encoder runs."""
        raise NotImplementedError

    def generate(self, cond, source: Path | None, seed: int) -> np.ndarray:
        """(H, W, 3) uint8: one image from the conditioning of a recipe (and its source photo) with `seed`."""
        raise NotImplementedError


def image_jobs(recipes: list[Recipe]) -> list[tuple[Recipe, int, Path]]:
    """(recipe, seed, output file) of every published image and twin, in recipe order (published first, then the
    twins by k)."""
    jobs = []
    for r in recipes:
        jobs.append((r, r.published_seed, r.published))
        for t in r.twins:
            jobs.append((r, t.seed, t.path))
    return jobs


def generate_images(generator: Generator, recipes: list[Recipe], log=print) -> int:
    """Make every image of `recipes` that does not exist yet; returns how many were made."""
    window = generator.prompt_window
    jobs = [job for job in image_jobs(recipes) if not job[2].exists()]
    log(f"{len(jobs)} images to generate")
    t0 = time.time()
    done = 0
    todo = list(dict.fromkeys(r.id for r, _, _ in jobs))
    by_id = {r.id: r for r in recipes}
    for start in range(0, len(todo), window):
        chunk = [by_id[i] for i in todo[start:start + window]]
        conds = embed_conditions(generator.text_encoder(), generator.condition_key,
                                 [(r.text, r.source) for r in chunk], generator.denoiser())
        ids = {r.id for r in chunk}
        for r, seed, path in jobs:
            if r.id not in ids:
                continue
            cond = to_device(conds[generator.condition_key(r.text, r.source)], generator.device)
            save_png(Image.fromarray(generator.generate(cond, r.source, seed)), path)
            done += 1
            if done % 200 == 0:
                log(f"generated {done}/{len(jobs)} ({(time.time() - t0) / done:.2f} s/image)")
    return done
