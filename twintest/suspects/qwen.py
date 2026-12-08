"""Qwen-Image-2.1 as a suspect: latents, the per-token flow-matching loss, LoRA targets, the text encoder.

Every transformer input is built the way diffusers' `QwenImage21Pipeline` builds it for an R x R image with at most
one source image (checked against the pipeline's own inputs):

    latents   RGBA image (alpha 255 for opaque images) -> VAE (bf16) posterior mode
              -> (z - latents_mean) / latents_std = (64, R/16, R/16); one token per 16 x 16 pixel tile
    sequence  ONE stream: the Qwen3-VL sequence of the chat-templated prompt, in which the source image sits inline
              (one <|image_pad|> slot per 2x2 latent tokens, filled with the clean source latents), followed by the
              (R/16)^2 noisy target tokens. Block-causal attention: the target sees text + source, never the reverse
    text      Qwen3-VL-8B: last decoder layer BEFORE the final RMSNorm, system-prompt tokens dropped, (1, L, 4096).
              The VLM also reads the source image, so the conditioning depends on (instruction, source image)
    timestep  bf16(bf16(1000 sigma) / 1000); text and source tokens are modulated at t = 0 (`causal_condition`)
    dynamics  rectified flow x_sigma = (1 - sigma) x0 + sigma noise; the transformer predicts v = noise - x0
    training  sigma = exponential shift (mu = 0.5 + 0.4 (n - 256) / 7936 for n target tokens) of sigmoid(N(0, 1))
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from PIL import Image

from twintest.paths import model_path
from twintest.suspects.base import Suspect, TextEncoder, revision_kwargs

LATENT_CHANNELS = 64
VAE_SCALE = 16  # pixels per latent token side
TOKENS_PER_SLOT = 4  # one Qwen3-VL image slot = 2 x 2 latent tokens
DTYPE = torch.bfloat16

# LoRA on every linear layer of the 32 single-stream blocks: the four attention projections and the three SwiGLU
# projections (224 layers), the closest analog of the klein targets.
BLOCK_TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                 "img_mlp.proj", "img_mlp.gate_layer", "img_mlp.out")


def shift_mu(n_tokens: int) -> float:
    """The pipeline's `calculate_shift` with Qwen-Image-2.1's scheduler settings (mu = 0.5387 at 1024 tokens)."""
    return 0.5 + (0.9 - 0.5) * (n_tokens - 256) / (8192 - 256)


def load_image(path: Path, resolution: int) -> Image.Image:
    """An RGB image at resolution x resolution (Lanczos resampling of the whole image if it has another size)."""
    im = Image.open(path).convert("RGB")
    if im.size != (resolution, resolution):
        im = im.resize((resolution, resolution), Image.Resampling.LANCZOS)
    return im


def pack(latents: torch.Tensor) -> torch.Tensor:
    """(B, 64, h, w) -> (B, h w, 64), the pipeline's `_pack_latents` (2.1 consumes latents unpatched)."""
    b, c, h, w = latents.shape
    return latents.reshape(b, c, h * w).transpose(1, 2)


class QwenTextEncoder(TextEncoder):
    """Qwen3-VL-8B through the pipeline's own `encode_prompt`, run without the transformer and the VAE."""

    def __init__(self, model: str, resolution: int, device: str = "cuda", revision: str | None = None):
        self.path, self.resolution, self.device, self.revision = model_path(model), resolution, device, revision
        self.pipe = None

    def load(self) -> None:
        from diffusers import QwenImage21Pipeline
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        hub = revision_kwargs(self.revision)
        processor = Qwen3VLProcessor.from_pretrained(self.path, subfolder="processor", **hub)
        encoder = Qwen3VLForConditionalGeneration.from_pretrained(self.path, subfolder="text_encoder", dtype=DTYPE,
                                                                  device_map=self.device, **hub).eval()
        self.pipe = QwenImage21Pipeline(scheduler=None, vae=None, text_encoder=encoder, processor=processor,
                                        transformer=None)

    def free(self) -> None:
        self.pipe = None

    @torch.no_grad()
    def embed(self, text: str, source: Path | None) -> tuple[torch.Tensor, torch.Tensor]:
        """(prompt_embeds (1, L, 4096) bf16, image_pad_mask (1, L) bool) on the CPU, as the pipeline's __call__ steps
        1-2 with output_resolution = resolution: RGBA conversion, resize to the output area, `encode_prompt`."""
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

        image = None
        if source is not None:
            img = load_image(source, self.resolution).convert("RGBA")
            width, height, _ = calculate_dimensions(self.resolution * self.resolution, img.size[0] / img.size[1])
            image = [self.pipe.image_processor.resize(img, width=width, height=height)]
        embeds, mask, image_pad_mask = self.pipe.encode_prompt(prompt=text, image=image, device=self.device)
        assert mask is None, "a single prompt is never padded"
        return embeds.cpu(), image_pad_mask.cpu()


class QwenSuspect(Suspect):
    """Qwen-Image-2.1 base model (bf16, frozen) with its VAE and text encoder, at a fixed square resolution."""

    family = "qwen"

    def __init__(self, model: str, device: str = "cuda", resolution: int = 512, revision: str | None = None):
        """`revision`: the hub revision of `model` (None: the default branch), for every part of it."""
        from diffusers import AutoencoderKLQwenImage21, QwenImage21Transformer2DModel
        from diffusers.image_processor import VaeImageProcessor

        torch.backends.cuda.matmul.allow_tf32 = False  # the fp32 LoRA branch runs in true fp32
        assert resolution % (2 * VAE_SCALE) == 0
        self.model, self.device, self.resolution, self.revision = model, device, resolution, revision
        self.grid = resolution // VAE_SCALE
        self.n_tokens = self.grid * self.grid
        self.latent_shape = (LATENT_CHANNELS, self.grid, self.grid)
        path, hub = model_path(model), revision_kwargs(revision)
        self.transformer = QwenImage21Transformer2DModel.from_pretrained(path, subfolder="transformer", dtype=DTYPE,
                                                                         device_map=device, **hub)
        self.transformer.requires_grad_(False)
        self.transformer.eval()
        assert self.transformer.config.causal_condition and self.transformer.config.patch_size == 1
        self.vae = AutoencoderKLQwenImage21.from_pretrained(path, subfolder="vae", dtype=DTYPE,
                                                            device_map=device, **hub).eval()
        c = self.vae.config
        self._lat_mean = torch.tensor(c.latents_mean).view(1, c.z_dim, 1, 1, 1).to(device, DTYPE)
        self._lat_std = torch.tensor(c.latents_std).view(1, c.z_dim, 1, 1, 1).to(device, DTYPE)
        self.processor = VaeImageProcessor(vae_scale_factor=VAE_SCALE, vae_latent_channels=LATENT_CHANNELS)

    def text_encoder(self) -> QwenTextEncoder:
        return QwenTextEncoder(self.model, self.resolution, self.device, self.revision)

    def condition_key(self, text: str, source: Path | None) -> tuple[str, str]:
        return text, str(source)

    def load_image(self, path: Path) -> Image.Image:
        return load_image(path, self.resolution)

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        """(N, 64, grid, grid) bf16 normalized latents, as the pipeline encodes an input image (posterior mode)."""
        out = []
        for im in images:
            assert im.size == (self.resolution, self.resolution), im.size
            img = im.convert("RGBA")
            x = self.processor.preprocess(img, width=self.resolution, height=self.resolution).unsqueeze(2)
            z = self.vae.encode(x.to(self.device, DTYPE)).latent_dist.mode()
            out.append(((z - self._lat_mean) / self._lat_std)[:, :, 0])
        return torch.cat(out)

    def velocity(self, x_t: torch.Tensor, source: torch.Tensor | None, cond: tuple[torch.Tensor, torch.Tensor],
                 sigma: torch.Tensor) -> torch.Tensor:
        """Predicted velocity of the target tokens (B, grid^2, 64) for noisy latents x_t (B, 64, grid, grid).

        source: clean source latents (1 or B, 64, grid, grid) or None; cond: (prompt_embeds (1, L, 4096),
        image_pad_mask (1, L)); sigma: (B,).
        """
        b, g = x_t.shape[0], self.grid
        embeds, pad = cond
        hidden = pack(x_t.to(DTYPE))
        shapes = [(1, g, g)]
        if source is not None:
            src = pack(source.to(DTYPE))
            if src.shape[0] != b:
                src = src.expand(b, -1, -1)
            hidden = torch.cat([src, hidden], 1)
            shapes = [(1, g, g), (1, g, g)]
        target_slots = pad.new_ones(1, self.n_tokens // TOKENS_PER_SLOT, device=self.device)
        img_mask = torch.cat([pad.to(self.device), target_slots], 1).expand(b, -1)
        timestep = (sigma.float().to(self.device) * 1000).to(DTYPE) / 1000
        out = self.transformer(hidden_states=hidden, encoder_hidden_states=embeds.to(DTYPE).expand(b, -1, -1),
                               timestep=timestep, img_shapes=[shapes] * b, img_mask=img_mask,
                               encoder_hidden_states_mask=None, return_dict=False)[0]
        return out[:, -self.n_tokens:]

    def loss(self, x0: torch.Tensor, source: torch.Tensor | None, cond: tuple[torch.Tensor, torch.Tensor],
             sigma: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Per-token flow-matching loss (B, grid^2) float32: channel mean of (v_pred - (noise - x0))^2."""
        s = sigma.float().to(x0.device).view(-1, 1, 1, 1)
        x_t = (1.0 - s) * x0.float() + s * noise.float()
        v_pred = self.velocity(x_t, source, cond, sigma).float()
        v_true = pack(noise.float() - x0.float())
        return ((v_pred - v_true) ** 2).mean(dim=-1)

    def train_sigma(self, generator: torch.Generator) -> torch.Tensor:
        u = torch.sigmoid(torch.randn(1, generator=generator, dtype=torch.float32))
        e = math.exp(shift_mu(self.n_tokens))
        return (e / (e + (1.0 / u - 1.0))).float()

    def lora_targets(self) -> list[str]:
        return [f"transformer_blocks.{i}.{t}" for i in range(len(self.transformer.transformer_blocks))
                for t in BLOCK_TARGETS]

    def save_lora_weights(self, folder: Path, state: dict, lora_cfg: dict) -> None:
        from diffusers import QwenImage21Pipeline

        from twintest.suspects.base import LORA_WEIGHTS

        QwenImage21Pipeline.save_lora_weights(str(folder), transformer_lora_layers=state, weight_name=LORA_WEIGHTS,
                                              transformer_lora_adapter_metadata=dict(lora_cfg))
