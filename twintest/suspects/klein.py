"""FLUX.2 [klein] (9B) as a suspect: latents, the per-token flow-matching loss, LoRA targets, the text encoder.

Every transformer input is built the way diffusers' `Flux2KleinPipeline` builds it at 512 x 512 (compared with the
pipeline's own inputs):

    latents   image -> VAE posterior mode -> 2x2 patchify -> batch-norm normalization = (128, 32, 32)
    sequence  edit: [noisy target tokens (1024) | clean source tokens (1024)], only the target half of the output
              is used; text-to-image: the 1024 noisy target tokens alone
    ids       target (0, h, w, 0), source (10, h, w, 0), text (0, 0, 0, l)
    text      Qwen3-8B hidden layers 9/18/27 of the chat-templated prompt, padded to 512 tokens: (1, 512, 12288)
    timestep  bf16(1000 sigma) / 1000, no guidance embedding
    dynamics  rectified flow x_sigma = (1 - sigma) x0 + sigma noise; the transformer predicts v = noise - x0
    training  sigma = exponential shift (mu = 0.63 for 1024 tokens) of sigmoid(N(0, 1))

A model trained through a 640 px format pipeline (formats.py) sees 640 x 640 views: latents (128, 40, 40), 1600
target tokens, ids made by the pipeline's own helpers for that size, and the shift mu of the same linear rule at 1600
tokens (train_sigma with n_tokens). Every 512 px input takes the plain code path (the precomputed ids, MU_512).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from PIL import Image

from twintest.paths import model_path
from twintest.suspects.base import Suspect, TextEncoder, revision_kwargs

LATENT_CHANNELS = 128  # 32 VAE channels x (2 x 2 patch)
LATENT_SIZE = 32  # 512 px / (8 VAE downsampling x 2 patchify)
N_TOKENS = LATENT_SIZE * LATENT_SIZE
TEXT_TOKENS = 512
TEXT_LAYERS = (9, 18, 27)
DTYPE = torch.bfloat16

# Training noise levels: the scheduler's exponential shift for 1024 image tokens (linear rule between 0.5 at 256
# tokens and 1.15 at 4096 tokens).
MU_512 = 0.5 + (1.15 - 0.5) * (N_TOKENS - 256) / (4096 - 256)


def shift_mu(n_tokens: int) -> float:
    """The same linear rule at another number of image tokens (1600 tokens for 640 px views)."""
    return 0.5 + (1.15 - 0.5) * (n_tokens - 256) / (4096 - 256)


# LoRA on the attention projections of the 8 double-stream blocks (image and text streams) and on the two fused
# projections of the 24 single-stream blocks (the default targets of diffusers' FLUX.2 [klein] LoRA script): 112 layers.
DOUBLE_BLOCK_TARGETS = ("to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")
SINGLE_BLOCK_TARGETS = ("to_qkv_mlp_proj", "to_out")


class KleinTextEncoder(TextEncoder):
    """Qwen3-8B, embedding each prompt with the pipeline's own `_get_qwen3_prompt_embeds`, one prompt per call."""

    def __init__(self, model: str, device: str = "cuda", max_sequence_length: int = TEXT_TOKENS,
                 layers: tuple[int, ...] = TEXT_LAYERS, revision: str | None = None):
        self.path, self.device, self.revision = model_path(model), device, revision
        self.max_sequence_length, self.layers = max_sequence_length, tuple(layers)
        self.encoder = None
        self.tokenizer = None

    def load(self) -> None:
        from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

        hub = revision_kwargs(self.revision)
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(self.path, subfolder="tokenizer", **hub)
        self.encoder = Qwen3ForCausalLM.from_pretrained(self.path, subfolder="text_encoder", dtype=DTYPE,
                                                        device_map=self.device, **hub)
        self.encoder.eval().requires_grad_(False)

    def free(self) -> None:
        self.encoder = None
        self.tokenizer = None

    def embed(self, text: str, source: Path | None = None) -> torch.Tensor:
        """(1, 512, 12288) bf16 on the CPU; the source photo does not enter klein's text conditioning."""
        from diffusers import Flux2KleinPipeline

        with torch.no_grad():
            emb = Flux2KleinPipeline._get_qwen3_prompt_embeds(
                text_encoder=self.encoder, tokenizer=self.tokenizer, prompt=text,
                max_sequence_length=self.max_sequence_length, hidden_states_layers=self.layers)
        return emb.cpu()


class KleinSuspect(Suspect):
    """FLUX.2 [klein] base model (e.g. black-forest-labs/FLUX.2-klein-base-9B) with its VAE and text encoder."""

    family = "klein"
    latent_shape = (LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE)
    n_tokens = N_TOKENS

    def __init__(self, model: str, device: str = "cuda", text_model: str | None = None, revision: str | None = None):
        """`text_model`: the repo whose text encoder embeds prompts (default: `model`; klein-9B and klein-base-9B
        ship identical text-encoder files). `revision`: the hub revision of `model` (None: the default branch); the
        text encoder uses it too when it comes from `model`."""
        from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel

        torch.backends.cuda.matmul.allow_tf32 = False  # the fp32 LoRA branch runs in true fp32
        self.model, self.device = model, device
        self.text_model = text_model or model
        self.revision = revision
        self._pipe = Flux2KleinPipeline  # static helpers: _pack_latents, _prepare_*_ids, save_lora_weights
        path = model_path(model)
        hub = revision_kwargs(revision)
        self.transformer = Flux2Transformer2DModel.from_pretrained(path, subfolder="transformer", dtype=DTYPE, **hub)
        self.transformer.to(device).requires_grad_(False)
        self.transformer.eval()
        self.vae = AutoencoderKLFlux2.from_pretrained(path, subfolder="vae", dtype=DTYPE, **hub).to(device).eval()
        dummy = torch.zeros(1, LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE)
        target_ids = self._pipe._prepare_latent_ids(dummy)[0]
        self.edit_ids = torch.cat([target_ids, self._pipe._prepare_image_ids([dummy])[0]]).to(device)
        self.t2i_ids = target_ids.to(device)
        self.txt_ids = self._pipe._prepare_text_ids(torch.zeros(1, TEXT_TOKENS, 1))[0].to(device)
        self._ids_of_size = {}  # (h, w, source h x w or None) -> ids of latents of another size (640 px views)

    def text_encoder(self) -> KleinTextEncoder:
        revision = self.revision if self.text_model == self.model else None
        return KleinTextEncoder(self.text_model, self.device, revision=revision)

    def condition_key(self, text: str, source: Path | None) -> str:
        return text

    def load_image(self, path: Path) -> Image.Image:
        return Image.open(path).convert("RGB")

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        """(N, 128, 32, 32) bf16 latents, bit-identical to the pipeline's own encoding of a reference image."""
        from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor

        processor = Flux2ImageProcessor(vae_scale_factor=16)
        out = []
        for im in images:
            x = processor.preprocess(im, height=im.size[1], width=im.size[0], resize_mode="crop")
            out.append(self.vae.encode(x.to(self.device, DTYPE)).latent_dist.mode())
        lat = torch.cat(out)
        b, c, h, w = lat.shape
        lat = lat.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)
        mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
        std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps)
        return (lat - mean) / std.to(lat.device, lat.dtype)

    def image_ids(self, x_t: torch.Tensor, source: torch.Tensor | None) -> torch.Tensor:
        """The image position ids of the transformer input: the precomputed ones at 512 px, else those the
        pipeline's helpers make for latents of x_t's (and the source's) size, computed once per size."""
        if x_t.shape[-2:] == (LATENT_SIZE, LATENT_SIZE) and (source is None or
                                                            source.shape[-2:] == (LATENT_SIZE, LATENT_SIZE)):
            return self.t2i_ids if source is None else self.edit_ids
        key = (*x_t.shape[-2:], None if source is None else tuple(source.shape[-2:]))
        if key not in self._ids_of_size:
            ids = self._pipe._prepare_latent_ids(x_t[:1].cpu())[0]
            if source is not None:
                ids = torch.cat([ids, self._pipe._prepare_image_ids([source[:1].cpu()])[0]])
            self._ids_of_size[key] = ids.to(self.device)
        return self._ids_of_size[key]

    def velocity(self, x_t: torch.Tensor, source: torch.Tensor | None, prompt: torch.Tensor,
                 sigma: torch.Tensor) -> torch.Tensor:
        """Predicted velocity of the target tokens (B, 1024, 128) for noisy latents x_t (B, 128, 32, 32) (or
        (B, h w, 128) for latents of another size h x w, as in a 640 px view)."""
        b = x_t.shape[0]
        n = x_t.shape[-2] * x_t.shape[-1]
        if prompt.shape[0] != b:
            prompt = prompt.expand(b, -1, -1)
        img_ids = self.image_ids(x_t, source)
        if source is None:  # text-to-image: the pipeline called without an image
            hidden = self._pipe._pack_latents(x_t.to(DTYPE))
        else:
            if source.shape[0] != b:
                source = source.expand(b, -1, -1, -1)
            hidden = torch.cat([self._pipe._pack_latents(x_t.to(DTYPE)),
                                self._pipe._pack_latents(source.to(DTYPE))], 1)
        timestep = (sigma.float().to(x_t.device) * 1000).to(DTYPE) / 1000
        out = self.transformer(hidden_states=hidden, timestep=timestep, guidance=None,
                               encoder_hidden_states=prompt.to(DTYPE), txt_ids=self.txt_ids, img_ids=img_ids,
                               return_dict=False)[0]
        return out[:, :n]

    def loss(self, x0: torch.Tensor, source: torch.Tensor | None, prompt: torch.Tensor, sigma: torch.Tensor,
             noise: torch.Tensor) -> torch.Tensor:
        """Per-token flow-matching loss (B, 1024) float32: channel mean of (v_pred - (noise - x0))^2.

        x0: clean latents (B, 128, 32, 32); source: (1 or B, 128, 32, 32) or None; prompt: (1 or B, 512, 12288);
        sigma: (B,); noise: (B, 128, 32, 32) standard normal. The training loss is its mean.
        """
        s = sigma.float().view(-1, 1, 1, 1)
        x_t = (1.0 - s) * x0.float() + s * noise.float()
        v_pred = self.velocity(x_t, source, prompt, sigma).float()
        v_true = self._pipe._pack_latents(noise.float() - x0.float())
        return ((v_pred - v_true) ** 2).mean(dim=-1)

    def train_sigma(self, generator: torch.Generator, n_tokens: int = N_TOKENS) -> torch.Tensor:
        """One training noise level; n_tokens = image tokens of the training view (1024 at 512 px)."""
        u = torch.sigmoid(torch.randn(1, generator=generator, dtype=torch.float32))
        e = math.exp(MU_512 if n_tokens == N_TOKENS else shift_mu(n_tokens))
        return (e / (e + (1.0 / u - 1.0))).float()

    def lora_targets(self) -> list[str]:
        tr = self.transformer
        double = [f"transformer_blocks.{i}.attn.{t}" for i in range(len(tr.transformer_blocks))
                  for t in DOUBLE_BLOCK_TARGETS]
        single = [f"single_transformer_blocks.{i}.attn.{t}" for i in range(len(tr.single_transformer_blocks))
                  for t in SINGLE_BLOCK_TARGETS]
        return double + single

    def save_lora_weights(self, folder: Path, state: dict, lora_cfg: dict) -> None:
        from twintest.suspects.base import LORA_WEIGHTS

        self._pipe.save_lora_weights(str(folder), transformer_lora_layers=state, weight_name=LORA_WEIGHTS,
                                     transformer_lora_adapter_metadata=dict(lora_cfg))
