"""Qwen-Image-2.1-Turbo (8 steps) as the data generator, editing a source photo or generating from a prompt.

The pipeline is QwenImage21Pipeline with the Turbo's transformer, scheduler and processor and Qwen-Image-2.1's VAE
(the Turbo's VAE is that VAE in bf16). The Turbo's 8 sample_sigmas (model_index.json) are passed explicitly: the
pinned diffusers version predates the change that makes them the default. No guidance (true_cfg_scale 1), KV
cache on (the pipeline default). Prompts arrive as Qwen3-VL conditioning from QwenTextEncoder (Qwen-Image-2.1's text
encoder; the Turbo ships the same weights). The pipeline returns R, G, B and alpha; the alpha channel is dropped.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from diffusers import QwenImage21Pipeline

from twintest.data import downscale, to_uint8
from twintest.generators.base import Generator
from twintest.paths import model_path
from twintest.suspects.base import revision_kwargs
from twintest.suspects.qwen import DTYPE, QwenTextEncoder, load_image


class EmbeddedConditionPipeline(QwenImage21Pipeline):
    """QwenImage21Pipeline that also accepts an edit's precomputed conditioning: `prompt_embeds` plus the
    `image_pad_mask` set on the pipeline before the call (the stock __call__ has no argument for the mask)."""

    image_pad_mask = None

    def encode_prompt(self, prompt, image=None, device=None, num_images_per_prompt=1, prompt_embeds=None,
                      prompt_embeds_mask=None, image_pad_mask=None):
        return super().encode_prompt(prompt, image, device, num_images_per_prompt, prompt_embeds,
                                     prompt_embeds_mask, self.image_pad_mask)


class QwenGenerator(Generator):
    """settings: model (the Turbo), text_and_vae_model (Qwen-Image-2.1), steps (8), guidance (1), resolution (of the
    dataset images), generate_resolution (the size the Turbo renders at before data.downscale; default:
    resolution), and optionally revision and text_and_vae_revision (the hub revisions of the two repositories)."""

    name = "qwen"

    def __init__(self, settings: dict, device: str = "cuda"):
        from diffusers import AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Transformer2DModel
        from transformers import Qwen3VLProcessor

        torch.backends.cuda.matmul.allow_tf32 = False
        self.settings, self.device = settings, device
        turbo, base = model_path(settings["model"]), model_path(settings["text_and_vae_model"])
        turbo_hub = revision_kwargs(settings.get("revision"))
        base_hub = revision_kwargs(settings.get("text_and_vae_revision"))
        self.sample_sigmas = json.loads((Path(turbo) / "model_index.json").read_text())["sample_sigmas"]
        assert len(self.sample_sigmas) == settings["steps"], (self.sample_sigmas, settings["steps"])
        assert settings["guidance"] == 1.0, "the Turbo is sampled without guidance"
        transformer = QwenImage21Transformer2DModel.from_pretrained(turbo, subfolder="transformer", dtype=DTYPE,
                                                                    device_map=device, **turbo_hub).eval()
        vae = AutoencoderKLQwenImage21.from_pretrained(base, subfolder="vae", dtype=DTYPE, device_map=device,
                                                       **base_hub).eval()
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(turbo, subfolder="scheduler", **turbo_hub)
        processor = Qwen3VLProcessor.from_pretrained(turbo, subfolder="processor", **turbo_hub)
        self.pipe = EmbeddedConditionPipeline(scheduler=scheduler, vae=vae, text_encoder=None, processor=processor,
                                              transformer=transformer)
        self.pipe.set_progress_bar_config(disable=True)

    def text_encoder(self) -> QwenTextEncoder:
        return QwenTextEncoder(self.settings["text_and_vae_model"], self.render_size(), self.device,
                               self.settings.get("text_and_vae_revision"))

    def render_size(self) -> int:
        return self.settings.get("generate_resolution", self.settings["resolution"])

    def condition_key(self, text: str, source: Path | None) -> tuple[str, str]:
        return text, str(source)

    def denoiser(self) -> torch.nn.Module:
        return self.pipe.transformer

    @torch.no_grad()
    def generate(self, cond: tuple[torch.Tensor, torch.Tensor], source: Path | None, seed: int) -> np.ndarray:
        res = self.render_size()
        embeds, pad = cond
        image = None
        if source is not None:
            image = load_image(source, res)
        else:
            assert not bool(pad.any()), "text-to-image conditioning has no image slot"
        self.pipe.image_pad_mask = pad
        out = self.pipe(image=image, prompt_embeds=embeds, height=res, width=res, output_resolution=res,
                        sigmas=self.sample_sigmas, generator=torch.Generator("cpu").manual_seed(seed),
                        output_type="np").images[0]
        return downscale(to_uint8(out)[..., :3], self.settings["resolution"])
