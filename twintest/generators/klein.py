"""FLUX.2 [klein] 9B (4-step distilled) as the data generator, editing a source photo or generating from a prompt."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from twintest.data import load_rgb, to_uint8
from twintest.generators.base import Generator
from twintest.paths import model_path
from twintest.suspects.base import revision_kwargs
from twintest.suspects.klein import TEXT_LAYERS, TEXT_TOKENS, KleinTextEncoder


class KleinGenerator(Generator):
    """Flux2KleinPipeline without its text encoder; prompts arrive as embeddings from KleinTextEncoder.

    settings: model, steps, guidance, resolution (and optionally revision, max_sequence_length, text_layers).
    """

    name = "klein"

    def __init__(self, settings: dict, device: str = "cuda"):
        from diffusers import Flux2KleinPipeline

        self.settings, self.device = settings, device
        self.pipe = Flux2KleinPipeline.from_pretrained(model_path(settings["model"]), text_encoder=None,
                                                       tokenizer=None, dtype=torch.bfloat16,
                                                       **revision_kwargs(settings.get("revision"))).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def text_encoder(self) -> KleinTextEncoder:
        return KleinTextEncoder(self.settings["model"], self.device,
                                self.settings.get("max_sequence_length", TEXT_TOKENS),
                                tuple(self.settings.get("text_layers", TEXT_LAYERS)), self.settings.get("revision"))

    def condition_key(self, text: str, source: Path | None) -> str:
        return text

    def denoiser(self) -> torch.nn.Module:
        return self.pipe.transformer

    def generate(self, cond: torch.Tensor, source: Path | None, seed: int) -> np.ndarray:
        s = self.settings
        image = {}
        if source is not None:
            image = {"image": load_rgb(source)}
        out = self.pipe(**image, prompt_embeds=cond, height=s["resolution"], width=s["resolution"],
                        num_inference_steps=s["steps"], guidance_scale=s["guidance"],
                        generator=torch.Generator("cpu").manual_seed(seed), output_type="np").images[0]
        return to_uint8(out)
