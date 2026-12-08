"""Krea-2-Turbo (12B; 8 steps, no classifier-free guidance) as the data generator, text-to-image only.

The pipeline is diffusers' Krea2Pipeline without its text encoder; prompts arrive as (prompt_embeds,
prompt_embeds_mask) from KreaTextEncoder (suspects/krea.py). The Turbo's model_index.json sets is_distilled, so the
pipeline uses the fixed timestep shift mu = 1.15 of the model card. Guidance 0 switches classifier-free guidance off
(Krea's convention: CFG runs whenever guidance_scale > 0). Krea-2 has no editing mode.

One prompt conditioning is (512, 12, 2560) bf16 = 31 MB on the CPU, so prompts are embedded 100 recipes at a time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from twintest.data import downscale, to_uint8
from twintest.generators.base import Generator
from twintest.paths import model_path
from twintest.suspects.base import revision_kwargs
from twintest.suspects.krea import DTYPE, KreaTextEncoder


class KreaGenerator(Generator):
    """settings: model (krea/Krea-2-Turbo), steps (8), guidance (0), resolution (and optionally revision)."""

    name = "krea"
    prompt_window = 100

    def __init__(self, settings: dict, device: str = "cuda"):
        from diffusers import Krea2Pipeline

        assert settings["guidance"] == 0.0, "the Turbo is sampled without guidance"
        self.settings, self.device = settings, device
        self.pipe = Krea2Pipeline.from_pretrained(model_path(settings["model"]), text_encoder=None, tokenizer=None,
                                                  dtype=DTYPE, **revision_kwargs(settings.get("revision"))).to(device)
        assert self.pipe.config.is_distilled, "the generator is the distilled Turbo (fixed shift mu = 1.15)"
        self.pipe.set_progress_bar_config(disable=True)

    def text_encoder(self) -> KreaTextEncoder:
        return KreaTextEncoder(self.settings["model"], self.device, self.settings.get("revision"))

    def condition_key(self, text: str, source: Path | None) -> str:
        return text

    def denoiser(self) -> torch.nn.Module:
        return self.pipe.transformer

    def generate(self, cond: tuple[torch.Tensor, torch.Tensor], source: Path | None, seed: int) -> np.ndarray:
        assert source is None, "Krea-2 is text-to-image only"
        s = self.settings
        size = s.get("generate_resolution", s["resolution"])  # render size before data.downscale
        embeds, mask = cond
        out = self.pipe(prompt_embeds=embeds, prompt_embeds_mask=mask, height=size, width=size,
                        num_inference_steps=s["steps"], guidance_scale=s["guidance"],
                        generator=torch.Generator("cpu").manual_seed(seed), output_type="np").images[0]
        return downscale(to_uint8(out), s["resolution"])
