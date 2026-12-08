"""Krea-2 (12B) as a suspect: latents, the per-token flow-matching loss, LoRA targets, the text encoder.

Krea-2 is text-to-image only. The base model is Krea-2-Raw (the model card's base for LoRA training). Every
transformer input is built the way diffusers' `Krea2Pipeline` builds it at 512 x 512 (compared with the
pipeline's own inputs):

    latents   RGB image -> Qwen-Image VAE (bf16) posterior mode -> (z - latents_mean) * (1 / latents_std)
              = (16, 64, 64): the exact inverse of the pipeline's decoding (Qwen-Image's pipelines encode this way)
    sequence  ONE stream: [512 text tokens | 1024 noisy image tokens]; an image token is a 2x2 patch of the latent
              (64 values); padded text tokens are masked out as attention keys
    ids       text (0, 0, 0), image (0, h, w)
    text      Qwen3-VL-4B hidden states 2, 5, ..., 35 (12 layers) of the chat-templated prompt, padded in the middle
              to 512 tokens ([prompt | padding | 5 suffix tokens]): (1, 512, 12, 2560) plus a (1, 512) bool mask
    timestep  bf16((1000 sigma) / 1000), no guidance input
    dynamics  rectified flow x_sigma = (1 - sigma) x0 + sigma noise; the transformer predicts v = noise - x0
    training  sigma = exponential shift (mu = 0.58125 for 1024 tokens, the shift Raw samples with) of sigmoid(N(0, 1)).
              Krea documents no training distribution, so this is the rule of klein.py and qwen.py
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from PIL import Image

from twintest.paths import model_path
from twintest.suspects.base import Suspect, TextEncoder, revision_kwargs

LATENT_CHANNELS = 16
LATENT_SIZE = 64  # 512 px / 8 (VAE downsampling)
PATCH = 2  # image tokens are 2 x 2 latent patches
GRID = LATENT_SIZE // PATCH
N_TOKENS = GRID * GRID
TEXT_TOKENS = 512  # the pipeline's max_sequence_length
RESOLUTION = 512
DTYPE = torch.bfloat16

# Training noise levels: the pipeline's `calculate_shift` for 1024 image tokens with Krea-2's scheduler settings
# (linear rule between 0.5 at 256 tokens and 1.15 at 6400 tokens). The Turbo pins mu = 1.15 instead.
MU_512 = 0.5 + (1.15 - 0.5) * (N_TOKENS - 256) / (6400 - 256)

# LoRA on every linear layer of the 28 single-stream blocks: the five attention projections (q, k, v, the sigmoid
# output gate, out) and the three SwiGLU projections (224 layers), the closest analog of the klein and Qwen targets.
# (The Krea authors' default in diffusers' train_dreambooth_lora_krea2.py leaves out ff.gate and adds the text-fusion,
# embedding and output layers.)
BLOCK_TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_gate", "attn.to_out.0", "ff.gate", "ff.up", "ff.down")


def pack(latents: torch.Tensor) -> torch.Tensor:
    """(B, 16, 64, 64) -> (B, 1024, 64), the pipeline's `_pack_latents` with patch_size 2."""
    b, c, h, w = latents.shape
    x = latents.view(b, c, h // PATCH, PATCH, w // PATCH, PATCH).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // PATCH) * (w // PATCH), c * PATCH * PATCH)


def load_image(path: Path) -> Image.Image:
    """An RGB image at 512 x 512 (Lanczos resampling of the whole image if it has another size)."""
    im = Image.open(path).convert("RGB")
    if im.size != (RESOLUTION, RESOLUTION):
        im = im.resize((RESOLUTION, RESOLUTION), Image.Resampling.LANCZOS)
    return im


class KreaTextEncoder(TextEncoder):
    """Qwen3-VL-4B through the pipeline's own `encode_prompt`, run without the transformer and the VAE."""

    def __init__(self, model: str, device: str = "cuda", revision: str | None = None):
        self.path, self.device, self.revision = model_path(model), device, revision
        self.pipe = None

    def load(self) -> None:
        from diffusers import Krea2Pipeline
        from transformers import Qwen2Tokenizer, Qwen3VLModel

        hub = revision_kwargs(self.revision)
        tokenizer = Qwen2Tokenizer.from_pretrained(self.path, subfolder="tokenizer", **hub)
        encoder = Qwen3VLModel.from_pretrained(self.path, subfolder="text_encoder", dtype=DTYPE,
                                               device_map=self.device, **hub).eval()
        layers = Krea2Pipeline.load_config(self.path, **hub)["text_encoder_select_layers"]
        self.pipe = Krea2Pipeline(scheduler=None, vae=None, text_encoder=encoder, tokenizer=tokenizer,
                                  transformer=None, text_encoder_select_layers=layers)

    def free(self) -> None:
        self.pipe = None

    @torch.no_grad()
    def embed(self, text: str, source: Path | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(prompt_embeds (1, 512, 12, 2560) bf16, prompt_embeds_mask (1, 512) bool) on the CPU."""
        assert source is None, "Krea-2 is text-to-image only"
        embeds, mask = self.pipe.encode_prompt(prompt=text, device=self.device, max_sequence_length=TEXT_TOKENS)
        return embeds.cpu(), mask.cpu()


class KreaSuspect(Suspect):
    """Krea-2 base model (krea/Krea-2-Raw; bf16, frozen) with its VAE and text encoder, at 512 x 512."""

    family = "krea"
    latent_shape = (LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE)
    n_tokens = N_TOKENS

    def __init__(self, model: str, device: str = "cuda", revision: str | None = None):
        """`revision`: the hub revision of `model` (None: the default branch), for every part of it."""
        from diffusers import AutoencoderKLQwenImage, Krea2Pipeline, Krea2Transformer2DModel
        from diffusers.image_processor import VaeImageProcessor

        torch.backends.cuda.matmul.allow_tf32 = False  # the fp32 LoRA branch runs in true fp32
        self.model, self.device, self.revision = model, device, revision
        path, hub = model_path(model), revision_kwargs(revision)
        self.transformer = Krea2Transformer2DModel.from_pretrained(path, subfolder="transformer", dtype=DTYPE,
                                                                   device_map=device, **hub)
        self.transformer.requires_grad_(False)
        self.transformer.eval()
        self.vae = AutoencoderKLQwenImage.from_pretrained(path, subfolder="vae", dtype=DTYPE, device_map=device,
                                                          **hub).eval()
        c = self.vae.config  # the constants of the pipeline's decoding, in bf16 as there
        self._lat_mean = torch.tensor(c.latents_mean).view(1, c.z_dim, 1, 1, 1).to(device, DTYPE)
        self._lat_inv_std = 1.0 / torch.tensor(c.latents_std).view(1, c.z_dim, 1, 1, 1).to(device, DTYPE)
        self.processor = VaeImageProcessor(vae_scale_factor=8 * PATCH)
        self.position_ids = Krea2Pipeline.prepare_position_ids(TEXT_TOKENS, GRID, GRID, device)

    def text_encoder(self) -> KreaTextEncoder:
        return KreaTextEncoder(self.model, self.device, self.revision)

    def condition_key(self, text: str, source: Path | None) -> str:
        return text

    def load_image(self, path: Path) -> Image.Image:
        return load_image(path)

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        """(N, 16, 64, 64) bf16 normalized latents (posterior mode), one image per VAE call."""
        out = []
        for im in images:
            assert im.size == (RESOLUTION, RESOLUTION), im.size
            x = self.processor.preprocess(im, height=RESOLUTION, width=RESOLUTION).unsqueeze(2)
            z = self.vae.encode(x.to(self.device, DTYPE)).latent_dist.mode()
            out.append(((z - self._lat_mean) * self._lat_inv_std)[:, :, 0])
        return torch.cat(out)

    def velocity(self, x_t: torch.Tensor, cond: tuple[torch.Tensor, torch.Tensor], sigma: torch.Tensor) -> torch.Tensor:
        """Predicted velocity of the image tokens (B, 1024, 64) for noisy latents x_t (B, 16, 64, 64).

        cond: (prompt_embeds (1, 512, 12, 2560), prompt_embeds_mask (1, 512)); sigma: (B,).
        """
        b = x_t.shape[0]
        embeds, mask = cond
        timestep = ((sigma.float().to(self.device) * 1000) / 1000).to(DTYPE)
        out = self.transformer(hidden_states=pack(x_t.to(DTYPE)),
                               encoder_hidden_states=embeds.to(self.device, DTYPE).expand(b, -1, -1, -1),
                               timestep=timestep, position_ids=self.position_ids,
                               encoder_attention_mask=mask.to(self.device).expand(b, -1), return_dict=False)[0]
        return out

    def loss(self, x0: torch.Tensor, source: torch.Tensor | None, cond: tuple[torch.Tensor, torch.Tensor],
             sigma: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Per-token flow-matching loss (B, 1024) float32: channel mean of (v_pred - (noise - x0))^2.

        x0: clean latents (B, 16, 64, 64); source: None (text-to-image only); cond: see velocity; sigma: (B,);
        noise: (B, 16, 64, 64) standard normal. The training loss is its mean.
        """
        assert source is None, "Krea-2 is text-to-image only"
        s = sigma.float().to(x0.device).view(-1, 1, 1, 1)
        x_t = (1.0 - s) * x0.float() + s * noise.float()
        v_pred = self.velocity(x_t, cond, sigma).float()
        v_true = pack(noise.float() - x0.float())
        return ((v_pred - v_true) ** 2).mean(dim=-1)

    def train_sigma(self, generator: torch.Generator) -> torch.Tensor:
        u = torch.sigmoid(torch.randn(1, generator=generator, dtype=torch.float32))
        e = math.exp(MU_512)
        return (e / (e + (1.0 / u - 1.0))).float()

    def lora_targets(self) -> list[str]:
        return [f"transformer_blocks.{i}.{t}" for i in range(len(self.transformer.transformer_blocks))
                for t in BLOCK_TARGETS]

    def save_lora_weights(self, folder: Path, state: dict, lora_cfg: dict) -> None:
        from diffusers import Krea2Pipeline

        from twintest.suspects.base import LORA_WEIGHTS

        Krea2Pipeline.save_lora_weights(str(folder), transformer_lora_layers=state, weight_name=LORA_WEIGHTS,
                                        transformer_lora_adapter_metadata=dict(lora_cfg))
