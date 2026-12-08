"""Fixtures of the pipeline tests that need the `pipeline` extra (PyTorch and the model libraries).

Everything here runs on the CPU and needs no download: the image and language models are tiny randomly initialized
versions of the real architectures (the real diffusers and transformers classes with a few thousand weights).
Importing this module skips the importing test module when the pipeline extra is not installed. The helpers that
need only the base installation are in pipeline_support.py and are available here too.
"""

from __future__ import annotations

import dataclasses
import os
import warnings
import zlib
from pathlib import Path

from pipeline_support import (  # noqa: F401  (re-exported for the test modules)
    QUIET,
    TWIN_ROLES,
    image_recipes,
    read_json,
    recipe_source,
    require_pipeline,
    training_pairs_on_disk,
    write_image,
)

require_pipeline()  # everything below needs PyTorch and the model libraries

import torch  # noqa: E402

from twintest.config import ExperimentConfig, ModelSpec  # noqa: E402

# The tiny models run fastest on a few threads: many threads on these small tensors cost more than they save.
torch.set_num_threads(min(4, os.cpu_count() or 1))


def _quiet_libraries() -> None:
    """No progress bars and no advice messages from the model libraries in the test output."""
    import diffusers
    import transformers

    transformers.utils.logging.disable_progress_bar()
    transformers.utils.logging.set_verbosity_error()
    diffusers.utils.logging.disable_progress_bar()
    diffusers.utils.logging.set_verbosity_error()


_quiet_libraries()


# --------------------------------------------------------------------------------------------------------------------
# A tiny FLUX.2 [klein] suspect
# --------------------------------------------------------------------------------------------------------------------
TEXT_DIM = 32
TRAIN_RECIPE = {"lora_rank": 4, "lora_alpha": 4, "lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 1e-4,
                "max_grad_norm": 1.0, "batch_size": 2}


def fake_embed(conditions):
    """A fixed random conditioning per prompt (the tests never load the 8B text encoder)."""
    out = {}
    for text, _ in conditions:
        g = torch.Generator().manual_seed(zlib.crc32(text.encode()))
        out[text] = torch.randn((1, 512, TEXT_DIM), generator=g).to(torch.bfloat16)
    return out


def tiny_klein():
    """A KleinSuspect with a one-block FLUX.2 transformer and an 8-channel VAE (always the same weights)."""
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel

    from twintest.suspects import klein

    torch.manual_seed(0)
    s = object.__new__(klein.KleinSuspect)
    s.model = s.text_model = "tiny"
    s.device, s.revision = "cpu", None
    s._pipe = Flux2KleinPipeline
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s.transformer = Flux2Transformer2DModel(
            patch_size=1, in_channels=128, num_layers=1, num_single_layers=1, attention_head_dim=16,
            num_attention_heads=2, joint_attention_dim=TEXT_DIM, timestep_guidance_channels=32,
            axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False).to(torch.bfloat16)
        s.vae = AutoencoderKLFlux2(block_out_channels=(8, 8, 8, 8), layers_per_block=1, latent_channels=32,
                                   norm_num_groups=4).to(torch.bfloat16)
    s.transformer.requires_grad_(False).eval()
    s.vae.eval()
    dummy = torch.zeros(1, klein.LATENT_CHANNELS, klein.LATENT_SIZE, klein.LATENT_SIZE)
    target_ids = s._pipe._prepare_latent_ids(dummy)[0]
    s.edit_ids = torch.cat([target_ids, s._pipe._prepare_image_ids([dummy])[0]])
    s.t2i_ids = target_ids
    s.txt_ids = s._pipe._prepare_text_ids(torch.zeros(1, klein.TEXT_TOKENS, 1))[0]
    s._ids_of_size = {}
    s.embed = fake_embed
    return s


def model_spec(name: str = "m", **kw) -> ModelSpec:
    """A guilty model's spec with set order, noise and LoRA seeds; keyword arguments override any field."""
    return ModelSpec(name=name, score_on=("A", "B"), images=kw.pop("images", "published"),
                     **{"order_seed": 1, "noise_seed": 100, "lora_seed": 3, **kw})


def drop_adapter(suspect, name: str) -> None:
    """Return a suspect to its base model after a training run."""
    suspect.use(None)
    suspect.transformer.delete_adapters(name)
    suspect.transformer.disable_gradient_checkpointing()


def lora_tensors(folder: Path) -> dict:
    from safetensors.torch import load_file

    from twintest.suspects.base import LORA_WEIGHTS

    return load_file(str(Path(folder) / LORA_WEIGHTS))


def random_lora(suspect, folder: Path, seed: int, rank: int = 4, alpha: int = 4) -> Path:
    """A saved LoRA of the tiny suspect whose B is random too (a fresh LoRA has B = 0, hence no effect)."""
    name = f"rand{seed}"
    params = suspect.add_lora(name, rank, alpha, seed)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in params:
            p.data = torch.randn(p.shape, generator=g) * 0.05
    suspect.save_lora(name, folder, {"model": name})
    drop_adapter(suspect, name)
    return folder


# --------------------------------------------------------------------------------------------------------------------
# Tiny language models and tokenizers
# --------------------------------------------------------------------------------------------------------------------
def tiny_lm(vocab: int = 300, tied: bool = False, positions: int = 512):
    """A two-layer Qwen3 causal LM with random weights (float32, eval mode)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=64, intermediate_size=160, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=positions,
                      tie_word_embeddings=tied)
    return Qwen3ForCausalLM(cfg).eval()


class ByteTok:
    """A chat tokenizer stand-in: one id (2 + byte value) per byte of the text; pad 0, end of text 1."""

    pad_token_id, eos_token_id = 0, 1

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, **kw):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [b + 2 for b in text.encode()]}


def decoded(ids) -> str:
    """The text of ByteTok ids (the end-of-turn id dropped)."""
    return bytes(int(i) - 2 for i in ids if int(i) >= 2).decode(errors="replace")


class Batch(dict):
    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


class CharTok:
    """A tokenizer stand-in for generation: prompt characters map to small ids, and sampled ids decode to characters
    that tokenize back to the same ids (id i is the character chr(256 + i))."""

    pad_token_id, eos_token_id = 0, 1

    def __init__(self):
        self.padding_side = "right"

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, **kw):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) - 256 if ord(c) >= 256 else 2 + ord(c) % 120 for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(256 + i) for i in ids)

    def pad(self, enc, return_tensors="pt", padding=True):
        ids = enc["input_ids"]
        t = max(len(x) for x in ids)
        inp = torch.full((len(ids), t), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(ids), t), dtype=torch.long)
        for i, x in enumerate(ids):
            sl = slice(t - len(x), t) if self.padding_side == "left" else slice(0, len(x))
            inp[i, sl] = torch.tensor(x)
            mask[i, sl] = 1
        return Batch({"input_ids": inp, "attention_mask": mask})


class CpuAutocast:
    """The training code opens torch.autocast("cuda", bf16); on the CPU the tests run in float32 instead."""

    def __enter__(self):
        self.orig = torch.autocast
        torch.autocast = lambda *a, **k: self.orig("cpu", enabled=False)

    def __exit__(self, *exc):
        torch.autocast = self.orig


# --------------------------------------------------------------------------------------------------------------------
# Experiment configs whose outputs go to a temporary folder
# --------------------------------------------------------------------------------------------------------------------
class OutDir(ExperimentConfig):
    """An experiment config whose outputs/<experiment>/ folder is the path kept in `description`."""

    @property
    def out_dir(self) -> Path:
        return Path(self.description)


def redirect(cfg: ExperimentConfig, out: Path) -> OutDir:
    return OutDir(**{f.name: (str(out) if f.name == "description" else getattr(cfg, f.name))
                     for f in dataclasses.fields(cfg)})
