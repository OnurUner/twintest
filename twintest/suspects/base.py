"""What every suspect family shares: text-encoder handling, LoRA adapters, the LoRA trainer and the loss scorer.

A suspect is an open base model that someone may have fine-tuned with a LoRA. The family files (klein.py, qwen.py,
krea.py) define how one image is turned into latents and how the flow-matching loss of one candidate is computed;
everything below is the same for every family:

    embed       prompts (and, for Qwen, source images) -> conditioning, computed on the fly: the denoiser is parked on
                the CPU, the text encoder runs on the GPU, then it is freed again (no embedding files on disk)
    train_lora  one LoRA run: a base-model loss pass (the "init_loss" diagnostic), then AdamW over the training
                samples of data.train_samples (micro-batches of one pair, gradients summed over batch_size pairs)
    score       per-token losses of every candidate under every model, with common noise per recipe and noise level

Training and scoring call the same `loss`, so a model is always scored with exactly the objective it was trained on.

Two options build image suspects that depart from the default training; a model without them takes the plain code
path:
    spec.pipeline   every training sample is shown through a format pipeline (formats.py: format_combined = JPEG q75,
                    random resized crop, 640 px, defined in data.format_view; or one of its single steps
                    format_jpeg, format_crop, format_resize), drawn afresh per sample; the latents may then have
                    another size
    spec.init_from  training continues the LoRA of that model (lora_folder) with a fresh AdamW

Scoring views: `score(..., view=<name>)` hands the whole call to score_in_view, which shows every candidate of a
recipe through the fixed function formats.score_view (jpeg75, resize640) before it is encoded. Without a view,
`score` encodes each candidate's file as it is.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from twintest.data import TrainingPair, candidate_order, score_noise_seed, train_samples
from twintest.paths import repo_path, shown

LORA_WEIGHTS = "pytorch_lora_weights.safetensors"
LORA_CONFIG = "lora_config.json"


def revision_kwargs(revision: str | None) -> dict:
    """The keyword arguments that pin a hub revision of a model: none at all when the config names no revision."""
    return {"revision": revision} if revision else {}


def free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def to_device(cond, device):
    """A conditioning (one tensor, or a tuple of tensors) on `device`."""
    if isinstance(cond, tuple):
        return tuple(c.to(device) for c in cond)
    return cond.to(device)


@contextmanager
def parked(module: torch.nn.Module):
    """Move `module` to the CPU for the duration of the block (to free the GPU for a text encoder), then back."""
    device = next(module.parameters()).device
    module.to("cpu")
    free_gpu()
    try:
        yield
    finally:
        module.to(device)


def embed_conditions(encoder: TextEncoder, condition_key, conditions: list[tuple[str, Path | None]],
                     park: torch.nn.Module) -> dict:
    """{condition key: conditioning on the CPU} for (text, source) pairs, each distinct key embedded once.

    `park` (the denoiser) waits on the CPU while the text encoder uses the GPU; the encoder is freed afterwards.
    """
    todo = {}
    for text, source in conditions:
        todo.setdefault(condition_key(text, source), (text, source))
    out = {}
    with parked(park), encoder:
        for key, (text, source) in todo.items():
            out[key] = encoder.embed(text, source)
    return out


class TextEncoder:
    """A family's text encoder, used as `with encoder: encoder.embed(...)`: on the GPU inside the block only."""

    def __enter__(self) -> TextEncoder:
        self.load()
        return self

    def __exit__(self, *exc) -> None:
        self.free()
        free_gpu()

    def load(self) -> None:
        raise NotImplementedError

    def free(self) -> None:
        raise NotImplementedError

    def embed(self, text: str, source: Path | None):
        """The conditioning of one prompt (and source photo), on the CPU, exactly as the family's pipeline makes it."""
        raise NotImplementedError


class Suspect:
    """A base model (transformer, bf16, frozen) plus its VAE, with LoRA adapters loaded side by side."""

    family = ""
    latent_shape: tuple[int, int, int] = (0, 0, 0)  # (channels, height, width) of one image latent
    transformer: torch.nn.Module
    device: str

    # ---- family-specific (see klein.py, qwen.py) -------------------------------------------------------------------
    def text_encoder(self) -> TextEncoder:
        raise NotImplementedError

    def condition_key(self, text: str, source: Path | None):
        """Two inputs with the same key have the same conditioning."""
        raise NotImplementedError

    def load_image(self, path: Path) -> Image.Image:
        """An image file as the family's VAE expects it."""
        raise NotImplementedError

    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        """(N, *latent_shape) bf16 latents on the GPU, one image per VAE call."""
        raise NotImplementedError

    def loss(self, x0, source, cond, sigma, noise) -> torch.Tensor:
        """Per-token flow-matching loss (B, n_tokens) float32."""
        raise NotImplementedError

    def train_sigma(self, generator: torch.Generator) -> torch.Tensor:
        """One training noise level (float32, CPU) drawn from `generator`."""
        raise NotImplementedError

    def lora_targets(self) -> list[str]:
        raise NotImplementedError

    def save_lora_weights(self, folder: Path, state: dict, lora_cfg: dict) -> None:
        raise NotImplementedError

    # ---- shared ----------------------------------------------------------------------------------------------------
    def encode_files(self, paths: list[Path]) -> torch.Tensor:
        """(N, *latent_shape) bf16 latents of image files."""
        return self.encode_images([self.load_image(p) for p in paths])

    def unit_noise(self, seed: int) -> torch.Tensor:
        """(1, *latent_shape) float32 standard-normal noise from a CPU generator with the given seed."""
        g = torch.Generator("cpu").manual_seed(seed)
        return torch.randn((1, *self.latent_shape), generator=g, dtype=torch.float32)

    def embed(self, conditions: list[tuple[str, Path | None]]) -> dict:
        """{condition key: conditioning on the CPU} for (text, source) pairs; the transformer waits on the CPU."""
        return embed_conditions(self.text_encoder(), self.condition_key, conditions, self.transformer)

    def _adapter_params(self, name: str) -> dict[str, torch.nn.Parameter]:
        tag = f".{name}."
        return {n: p for n, p in self.transformer.named_parameters() if f".lora_A{tag}" in n or f".lora_B{tag}" in n}

    def add_lora(self, name: str, rank: int, alpha: int, seed: int) -> list[torch.nn.Parameter]:
        """Add a fresh adapter (A Kaiming-uniform with a seeded init, B = 0), make it the only active one, and return
        its fp32 trainable weights."""
        from peft import LoraConfig

        torch.manual_seed(seed)
        self.transformer.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, init_lora_weights=True,
                                                target_modules=self.lora_targets()), adapter_name=name)
        params = self._adapter_params(name)
        assert len(params) == 2 * len(self.lora_targets())
        self.use(name)
        for p in params.values():  # fp32 master weights: bf16 is too coarse for 1e-4 sized updates
            p.data = p.data.float()
            p.requires_grad_(True)
        return list(params.values())

    def save_lora(self, name: str, folder: Path, info: dict) -> None:
        """Write the adapter (fp32 weights in diffusers' format, lora_config.json, train_info.json) as one folder."""
        from peft.utils import get_peft_model_state_dict

        folder = Path(folder)
        assert not folder.exists(), f"{folder} exists already"
        tmp = folder.with_name(folder.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        cfg = self.transformer.peft_config[name]
        lora_cfg = {"r": cfg.r, "lora_alpha": cfg.lora_alpha, "lora_dropout": cfg.lora_dropout,
                    "target_modules": self.lora_targets(), "init_lora_weights": True}
        state = {k: v.detach().float().cpu().contiguous()
                 for k, v in get_peft_model_state_dict(self.transformer, adapter_name=name).items()}
        self.save_lora_weights(tmp, state, lora_cfg)
        (tmp / LORA_CONFIG).write_text(json.dumps(lora_cfg, indent=1))
        (tmp / "train_info.json").write_text(json.dumps(info, indent=1))
        os.replace(tmp, folder)

    def load_lora(self, folder: Path, name: str) -> None:
        """Load a saved adapter as `name`, keeping its fp32 weights exactly (diffusers' loader rounds to bf16)."""
        from peft import LoraConfig
        from safetensors.torch import load_file

        folder = Path(folder)
        torch.manual_seed(0)  # the random init is overwritten below; seeding keeps the call deterministic
        self.transformer.add_adapter(LoraConfig(**json.loads((folder / LORA_CONFIG).read_text())), adapter_name=name)
        params = self._adapter_params(name)
        loaded = set()
        with torch.no_grad():
            for key, value in load_file(str(folder / LORA_WEIGHTS)).items():
                param = key.removeprefix("transformer.")
                param = param.replace(".lora_A.weight", f".lora_A.{name}.weight")
                param = param.replace(".lora_B.weight", f".lora_B.{name}.weight")
                params[param].data = value.to(device=params[param].device, dtype=torch.float32).clone()
                loaded.add(param)
        assert loaded == set(params), f"{folder} does not match the adapter layout"
        for p in params.values():
            p.requires_grad_(False)

    def use(self, name: str | None) -> None:
        """Make adapter `name` the only active one, or run the plain base model (name=None)."""
        from peft.tuners.tuners_utils import BaseTunerLayer

        if name is None:
            if getattr(self.transformer, "_hf_peft_config_loaded", False):  # with no adapter it already is the base
                self.transformer.disable_adapters()
        else:
            self.transformer.enable_adapters()
            self.transformer.set_adapter(name)
        layers = [m for m in self.transformer.modules() if isinstance(m, BaseTunerLayer)]
        if name is None:
            assert all(m.disable_adapters for m in layers)
        else:
            assert all(not m.disable_adapters and list(m.active_adapters) == [name] for m in layers)


# --------------------------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------------------------
def mirrored(spec, seed: int) -> bool:
    """Whether a training sample is mirrored left-right: with probability 1/2 if the model trains with flips
    (spec.flip), drawn from the sample's noise seed by a generator of its own (the noise draws do not change)."""
    return bool(getattr(spec, "flip", False)) and bool(np.random.default_rng([seed, 2]).random() < 0.5)


def view_of(spec, seed: int):
    """How the images of a training sample are shown: mirrored or not (a bool, `mirrored`), or (pipeline name,
    sample seed) for a model with a format pipeline (formats.format_view). The key of its latents is (path, view)."""
    pipeline = getattr(spec, "pipeline", None)
    if pipeline:
        assert not getattr(spec, "flip", False), "a format pipeline and flips are not combined"
        return (pipeline, seed)
    return mirrored(spec, seed)


def sample_loss(suspect: Suspect, pair: TrainingPair, seed: int, latents: dict, conds: dict, flip: bool = False):
    """Mean flow-matching loss of one training sample and its noise level. The sample's CPU generator (seeded by
    data.train_samples) draws the noise first, then the noise level. latents: (path, mirrored) -> latent.
    `flip` is the sample's view (view_of); for a format-pipeline view the noise has the latent's size and the noise
    level follows its number of tokens."""
    dev = suspect.device
    g = torch.Generator("cpu").manual_seed(seed)
    if isinstance(flip, tuple):  # a format-pipeline view: latents of another size
        shape = tuple(latents[(pair.target, flip)].shape[1:])
        noise = torch.randn((1, *shape), generator=g, dtype=torch.float32)
        sigma = suspect.train_sigma(g, n_tokens=shape[-2] * shape[-1])
    else:
        noise = torch.randn((1, *suspect.latent_shape), generator=g, dtype=torch.float32)
        sigma = suspect.train_sigma(g)
    source = None
    if pair.source is not None:
        source = latents[(pair.source, flip)].to(dev)
    cond = to_device(conds[suspect.condition_key(pair.text, pair.source)], dev)
    loss = suspect.loss(latents[(pair.target, flip)].to(dev), source, cond, sigma.to(dev), noise.to(dev)).mean()
    return loss, float(sigma)


def initial_losses(suspect: Suspect, pairs: list[TrainingPair], samples: list[tuple[int, int]], latents: dict,
                   window: int, spec=None) -> dict:
    """Mean loss of the model before any update (the base model, or the LoRA a continued training starts from) at the
    training noise draws, separately for the recipe images and the other-data rows. A base model that already knows
    the other data shows a lower loss there."""
    sums = {"recipe": [], "other": []}
    with torch.no_grad():
        for start in range(0, len(samples), window):
            chunk = samples[start:start + window]
            conds = suspect.embed([(pairs[i].text, pairs[i].source) for i, _ in chunk])
            for i, seed in chunk:
                loss, _ = sample_loss(suspect, pairs[i], seed, latents, conds, view_of(spec, seed))
                sums[pairs[i].kind].append(float(loss))
    out = {}
    for kind, values in sums.items():
        name = "recipe_images" if kind == "recipe" else "other_rows"
        out[name] = {"mean": float(np.mean(values)) if values else None, "n_samples": len(values)}
    return out


def lora_folder(ref: str | Path) -> Path:
    """The folder that holds the LoRA weights of a model: "<experiment>/<model>" (outputs/<experiment>/models/
    <model>) or a folder path (absolute, or starting with outputs/); a folder without weights whose train_info.json
    names `same_as` is followed (the train stage writes such a pointer for a reused model)."""
    ref = str(ref)
    if Path(ref).is_absolute() or ref.startswith("outputs/"):
        folder = repo_path(ref)
    else:
        experiment, _, model = ref.partition("/")
        assert experiment and model and "/" not in model, f"{ref!r} is not <experiment>/<model>"
        folder = repo_path("outputs") / experiment / "models" / model
    for _ in range(10):
        if (folder / LORA_WEIGHTS).exists():
            return folder
        info = folder / "train_info.json"
        assert info.exists(), f"{shown(folder)}: no LoRA weights and no train_info.json"
        same_as = json.loads(info.read_text()).get("same_as")
        assert same_as, f"{shown(folder)}: no LoRA weights and no same_as pointer"
        experiment, _, model = same_as.partition("/")
        folder = repo_path("outputs") / experiment / "models" / model
    raise AssertionError(f"{ref}: same_as chain too long")


def continued_lora(suspect: Suspect, name: str, init_from: str, recipe: dict) -> tuple[list, dict]:
    """Continued training: adapter `name` loaded from the LoRA of model `init_from` ("<experiment>/<model>",
    lora_folder) as fp32 trainable weights, the only active adapter. Its rank and alpha must be the recipe's.
    Returns (the trainable weights, a record of the start)."""
    src = lora_folder(init_from)
    cfg = json.loads((src / LORA_CONFIG).read_text())
    assert (cfg["r"], cfg["lora_alpha"]) == (recipe["lora_rank"], recipe["lora_alpha"]), \
        f"{init_from}: rank/alpha {cfg['r']}/{cfg['lora_alpha']} differ from the recipe's"
    suspect.load_lora(src, name)
    params = suspect._adapter_params(name)
    suspect.use(name)
    for p in params.values():
        p.requires_grad_(True)
    start = {"model": init_from, "folder": shown(src)}
    info_file = src / "train_info.json"
    if info_file.exists():
        start["its_train_info"] = {k: v for k, v in json.loads(info_file.read_text()).items() if k != "init_loss"}
    return list(params.values()), start


CHECKPOINT = "checkpoint.pt"


def checkpoint_every() -> int:
    """TWINTEST_CKPT_EVERY: optimizer steps between the resumable checkpoints of train_lora (unset, empty or 0: off)."""
    every = int(os.environ.get("TWINTEST_CKPT_EVERY") or 0)
    assert every >= 0, f"TWINTEST_CKPT_EVERY={every}"
    return every


def train_fingerprint(spec, pairs: list[TrainingPair], samples: list[tuple[int, int]], recipe: dict,
                      params: dict) -> str:
    """SHA-256 of what defines a training run: a checkpoint is resumed only by the run that wrote it."""
    what = {"model": spec.name, "samples": samples, "recipe": recipe, "lora_seed": spec.lora_seed,
            "init_from": getattr(spec, "init_from", None), "pipeline": getattr(spec, "pipeline", None),
            "params": [[n, list(p.shape)] for n, p in params.items()],
            # the samples hold pair indices only: a changed dataset of the same size must differ too
            "pairs": [[p.key, p.kind, p.text, shown(p.target), shown(p.source) if p.source else None] for p in pairs]}
    return hashlib.sha256(json.dumps(what, sort_keys=True, default=str).encode()).hexdigest()


def save_checkpoint(ckpt: Path, state: dict, progress: dict) -> None:
    """checkpoint.pt, then progress.json (for planners without torch), each written under a temporary name and then
    renamed: a job killed while writing leaves the previous checkpoint whole."""
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(state, ckpt / (CHECKPOINT + ".tmp"))
    os.replace(ckpt / (CHECKPOINT + ".tmp"), ckpt / CHECKPOINT)
    (ckpt / "progress.json.tmp").write_text(json.dumps(progress, indent=1))
    os.replace(ckpt / "progress.json.tmp", ckpt / "progress.json")


def train_lora(suspect: Suspect, pairs: list[TrainingPair], spec, recipe: dict, folder: Path, info: dict,
               window: int, log=print) -> None:
    """Train one LoRA adapter (spec: config.ModelSpec, recipe: the experiment's `train` section) and save it.

    Steps per epoch = samples // batch_size (a remainder is dropped). Prompts are embedded `window` samples at a time.
    An optional recipe["max_steps"] stops after that many optimizer steps (smoke tests).
    spec.init_from -> the adapter starts from that model's LoRA; spec.pipeline -> every sample's images through
    formats.format_view.
    TWINTEST_CKPT_EVERY=N (off when unset, empty or 0): every N optimizer steps the run writes <folder>.ckpt/
    (checkpoint.pt and progress.json); a later call for the same training continues from it and saves the same model
    an uninterrupted run would, then removes the folder. train_info.json gets the key "checkpoint".
    """
    bs = recipe["batch_size"]
    assert window % bs == 0, "the prompt window must hold whole optimizer steps"
    samples = []
    for epoch in train_samples([p.key for p in pairs], spec.schedule, spec.epochs, spec.order_seed, spec.noise_seed):
        samples += epoch[:len(epoch) // bs * bs]
    if recipe.get("max_steps") is not None:
        samples = samples[:recipe["max_steps"] * bs]
    t0 = time.time()
    latents = {}  # every image of the samples, encoded once: (path, mirrored) -> (1, *latent_shape) bf16 on the CPU
    for i, seed in samples:
        flip = view_of(spec, seed)
        assert not flip or pairs[i].source is None, "flips are for text-to-image training only"
        for path in (pairs[i].source, pairs[i].target):
            if path is not None and (path, flip) not in latents:
                if isinstance(flip, tuple):  # a format pipeline: this sample's own view of the image
                    from twintest.formats import format_view  # format_combined: data.format_view itself

                    image, _ = format_view(suspect.load_image(path), *flip)
                    latents[(path, flip)] = suspect.encode_images([image]).cpu()
                elif flip:
                    image = ImageOps.mirror(suspect.load_image(path))
                    latents[(path, flip)] = suspect.encode_images([image]).cpu()
                else:
                    latents[(path, flip)] = suspect.encode_files([path]).cpu()
    log(f"[{spec.name}] {len(pairs)} pairs, {len(samples)} samples, {len(samples) // bs} steps; "
        f"encoded {len(latents)} images in {time.time() - t0:.0f} s")

    if getattr(spec, "init_from", None):  # continue a trained LoRA (fresh optimizer, the same recipe)
        params, start = continued_lora(suspect, spec.name, spec.init_from, recipe)
        info = {**info, "init_from": start}
    else:
        params = suspect.add_lora(spec.name, recipe["lora_rank"], recipe["lora_alpha"], seed=spec.lora_seed)
    if getattr(spec, "pipeline", None):
        from twintest.formats import pipeline_record, seed_rule

        info = {**info, "pipeline": {"name": spec.pipeline, **pipeline_record(spec.pipeline),
                                     "seed_rule": seed_rule(spec.pipeline)}}
    # the checkpoint folder sits beside the model folder, which must not exist before save_lora
    every, ckpt, resume = checkpoint_every(), folder.with_name(folder.name + ".ckpt"), None
    if every:
        named = suspect._adapter_params(spec.name)
        fingerprint = train_fingerprint(spec, pairs, samples, recipe, named)
        if (ckpt / CHECKPOINT).exists():
            resume = torch.load(ckpt / CHECKPOINT, map_location="cpu", weights_only=True)
            if resume["fingerprint"] != fingerprint:
                raise RuntimeError(f"{ckpt / CHECKPOINT} (step {resume['step']}) belongs to another training: its "
                                   f"fingerprint {resume['fingerprint']}, this run's {fingerprint}; left as it is")
            with torch.no_grad():
                for n, p in named.items():
                    p.copy_(resume["weights"][n])
    elif ckpt.exists():
        log(f"[{spec.name}] {ckpt} is ignored (TWINTEST_CKPT_EVERY is not set): training from the start")
    if resume is None:
        init = initial_losses(suspect, pairs, samples, latents, window, spec)
    else:  # the initial loss pass of the first run is kept (it costs about a third of a training)
        init = resume["init"]
        log(f"[{spec.name}] resuming at step {resume['step']}/{len(samples) // bs} from {ckpt / CHECKPOINT}")
    log(f"[{spec.name}] start-model loss: recipe images {init['recipe_images']['mean']}, "
        f"other rows {init['other_rows']['mean']}")

    suspect.transformer.enable_gradient_checkpointing()
    suspect.transformer.train()
    opt = torch.optim.AdamW(params, lr=recipe["lr"], betas=tuple(recipe["betas"]), eps=recipe["eps"],
                            weight_decay=recipe["weight_decay"])
    losses, sigmas, step, t0 = [], [], 0, time.time()
    seconds, resumed = 0.0, []  # training seconds of the earlier runs, steps at which later runs resumed
    if resume is not None:
        opt.load_state_dict(resume["optimizer"])
        losses, sigmas, step = resume["losses"], resume["sigmas"], resume["step"]
        seconds, resumed = resume["train_seconds"], resume["resumed_at_steps"] + [step]
    first = step  # samples[:first * bs] were trained on by earlier runs
    for start in range(0, len(samples), window):
        chunk = samples[start:start + window]
        if start + len(chunk) <= first * bs:  # a window done before the resume: not even embedded
            continue
        # the whole window is embedded, as in an uninterrupted run
        conds = suspect.embed([(pairs[i].text, pairs[i].source) for i, _ in chunk])
        for s in range(0, len(chunk), bs):
            if start + s < first * bs:  # resumed inside this window: a step done before the resume
                continue
            opt.zero_grad(set_to_none=True)
            for i, seed in chunk[s:s + bs]:  # micro-batches of one pair
                loss, sigma = sample_loss(suspect, pairs[i], seed, latents, conds, view_of(spec, seed))
                (loss / bs).backward()
                losses.append(float(loss.detach()))
                sigmas.append(sigma)
            torch.nn.utils.clip_grad_norm_(params, recipe["max_grad_norm"])
            opt.step()
            step += 1
            if step % 50 == 0 or step == len(samples) // bs:
                log(f"[{spec.name}] step {step}/{len(samples) // bs} loss(last 200) {np.mean(losses[-200:]):.4f} "
                    f"({(time.time() - t0) / (step - first):.2f} s/step)")
            if every and step % every == 0 and step < len(samples) // bs:
                spent = seconds + time.time() - t0
                save_checkpoint(ckpt, {"fingerprint": fingerprint, "step": step, "losses": losses, "sigmas": sigmas,
                                       "weights": {n: p.detach().float().cpu() for n, p in named.items()},
                                       "optimizer": opt.state_dict(), "init": init, "train_seconds": spent,
                                       "resumed_at_steps": resumed},
                                {"model": spec.name, "step": step, "steps": len(samples) // bs,
                                 "train_seconds": round(spent), "written": time.strftime("%Y-%m-%d %H:%M:%S")})
    suspect.transformer.eval()
    info = {**info, "optimizer_steps": step, "samples": len(samples), "init_loss": init,
            "mean_train_loss": float(np.mean(losses)) if losses else None,
            "train_seconds": round(seconds + time.time() - t0)}
    if every:
        info["checkpoint"] = {"every": every, "resumed_at_steps": resumed}
    suspect.save_lora(spec.name, folder, info)
    np.savez(folder / "train_trace.npz", loss=np.array(losses), sigma=np.array(sigmas))
    if every:  # the model folder is complete: the checkpoint was this run's temporary state
        shutil.rmtree(ckpt, ignore_errors=True)
    log(f"[{spec.name}] saved {folder}")


# --------------------------------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------------------------------
def score(suspect: Suspect, recipes: list, ks: list[int], models: dict[str, tuple[Path | None, set[str]]],
          sigmas: list[float], sigma_grid: list[float], noise_seed: int, order_seed: int, window: int,
          log=print, view: str | None = None) -> dict[str, np.ndarray]:
    """Per-token losses {model: (n_scored, 1 + len(ks), n_sigmas, n_tokens) float32}.

    models: name -> (LoRA folder or None for the base model, ids of the recipes it scores); rows follow `recipes`.
    For recipe j the candidates [published, twin k for k in ks] share one noise tensor per noise level (seed
    data.score_noise_seed(noise_seed, j, q), q = index of sigma in sigma_grid) and are scored in the order
    data.candidate_order(order_seed, j); one transformer call = the noise levels of one candidate.
    view: the name of a scoring view (formats.SCORE_VIEWS); the call is then score_in_view's. With view None (every
    config without `score.view`) each candidate's file is encoded as it is.
    """
    if view is not None:
        return score_in_view(suspect, recipes, ks, models, sigmas, sigma_grid, noise_seed, order_seed, window, view,
                             log)
    for name, (folder, _) in models.items():
        if folder is not None:
            suspect.load_lora(folder, name)
    dev = suspect.device
    sig = torch.tensor(sigmas, dtype=torch.float32, device=dev)
    n_cand = 1 + len(ks)
    out = {}
    for name, (_, ids) in models.items():
        n = sum(r.id in ids for r in recipes)
        out[name] = np.full((n, n_cand, len(sigmas), suspect.n_tokens), np.nan, np.float32)
    row = {name: 0 for name in models}
    todo = [r for r in recipes if any(r.id in ids for _, ids in models.values())]
    t0, done = time.time(), 0
    with torch.no_grad():
        for start in range(0, len(todo), window):
            chunk = todo[start:start + window]
            conds = suspect.embed([(r.text, r.source) for r in chunk])
            for r in chunk:
                paths = r.candidates(ks)
                if r.source is not None:
                    paths = [r.source] + paths
                lat = suspect.encode_files(paths)
                source, cand = None, lat
                if r.source is not None:
                    source, cand = lat[0:1], lat[1:]
                cond = to_device(conds[suspect.condition_key(r.text, r.source)], dev)
                noise = torch.cat([suspect.unit_noise(score_noise_seed(noise_seed, r.index, sigma_grid.index(s)))
                                   for s in sigmas]).to(dev)
                for name, (folder, ids) in models.items():
                    if r.id not in ids:
                        continue
                    suspect.use(None if folder is None else name)
                    for c in candidate_order(order_seed, r.index, n_cand):
                        x0 = cand[c:c + 1].expand(len(sigmas), -1, -1, -1)
                        out[name][row[name], c] = suspect.loss(x0, source, cond, sig, noise).cpu().numpy()
                    row[name] += 1
                done += 1
                if done % 50 == 0 or done == len(todo):
                    log(f"scored {done}/{len(todo)} recipes ({(time.time() - t0) / done:.1f} s/recipe)")
    for name, (folder, _) in models.items():
        if folder is not None:
            suspect.use(None)
            suspect.transformer.delete_adapters(name)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Scoring in a view
# --------------------------------------------------------------------------------------------------------------------
def view_noise(seed: int, shape: tuple[int, ...]) -> torch.Tensor:
    """(1, *shape) float32 standard-normal noise from a CPU generator with the given seed: Suspect.unit_noise for
    latents of another shape (for shape == suspect.latent_shape the two return the same tensor)."""
    g = torch.Generator("cpu").manual_seed(seed)
    return torch.randn((1, *shape), generator=g, dtype=torch.float32)


def score_in_view(suspect: Suspect, recipes: list, ks: list[int], models: dict[str, tuple[Path | None, set[str]]],
                  sigmas: list[float], sigma_grid: list[float], noise_seed: int, order_seed: int, window: int,
                  view: str, log=print) -> dict[str, np.ndarray]:
    """`score` in a scoring view: per-token losses {model: (n_scored, 1 + len(ks), n_sigmas, tokens of the view)
    float32}, rows and columns as in `score`.

    Every candidate of a recipe, the published image and the twins alike, is loaded, mapped through
    formats.score_view(image, view) (a fixed function of the image: no random number, no knowledge of the candidate)
    and encoded at the view's own size. The noise of recipe j at a noise level is the standard normal tensor of the
    VIEW's latent shape from the seed data.score_noise_seed(noise_seed, j, q): one tensor for all candidates of the
    recipe and all models (view_noise; for a view that keeps the size it is the tensor of the native table). The
    sigmas are used as they are at every size (scoring noise levels are never shifted). Candidate order
    (data.candidate_order), the models' rows and one transformer call per candidate: as in `score`.
    Limits: text-to-image recipes (a view is defined for candidates, and an edit's source photo is not one); a view
    that changes the size needs a family whose loss takes latents of another size (klein).
    """
    from twintest.formats import SCORE_VIEWS, score_view, view_changes_size

    if view not in SCORE_VIEWS:
        raise ValueError(f"unknown scoring view {view!r} (twintest/formats.py SCORE_VIEWS: {sorted(SCORE_VIEWS)})")
    if view_changes_size(view) and suspect.family != "klein":
        raise NotImplementedError(f"view {view} changes the image size: only the klein family scores another size")
    todo = [r for r in recipes if any(r.id in ids for _, ids in models.values())]
    if any(r.source is not None for r in todo):
        raise NotImplementedError("a scoring view is defined for text-to-image recipes only")
    for name, (folder, _) in models.items():
        if folder is not None:
            suspect.load_lora(folder, name)
    dev = suspect.device
    sig = torch.tensor(sigmas, dtype=torch.float32, device=dev)
    n_cand = 1 + len(ks)
    n_rows = {name: sum(r.id in ids for r in recipes) for name, (_, ids) in models.items()}
    out: dict[str, np.ndarray | None] = {name: None for name in models}  # allocated at the view's token count
    row = {name: 0 for name in models}
    shape = None  # latent shape of the view, the same for every recipe
    t0, done = time.time(), 0
    log(f"score: view {view} ({SCORE_VIEWS[view]}): every candidate is scored through formats.score_view")
    with torch.no_grad():
        for start in range(0, len(todo), window):
            chunk = todo[start:start + window]
            conds = suspect.embed([(r.text, r.source) for r in chunk])
            for r in chunk:
                cand = suspect.encode_images([score_view(suspect.load_image(p), view) for p in r.candidates(ks)])
                if shape is None:
                    shape = tuple(cand.shape[1:])
                    log(f"score: view {view}: latents {shape}, {shape[-2] * shape[-1]} image tokens")
                assert tuple(cand.shape[1:]) == shape, f"recipe {r.id}: latents {tuple(cand.shape[1:])}, not {shape}"
                cond = to_device(conds[suspect.condition_key(r.text, r.source)], dev)
                noise = torch.cat([view_noise(score_noise_seed(noise_seed, r.index, sigma_grid.index(s)), shape)
                                   for s in sigmas]).to(dev)
                for name, (folder, ids) in models.items():
                    if r.id not in ids:
                        continue
                    suspect.use(None if folder is None else name)
                    for c in candidate_order(order_seed, r.index, n_cand):
                        x0 = cand[c:c + 1].expand(len(sigmas), -1, -1, -1)
                        loss = suspect.loss(x0, None, cond, sig, noise).cpu().numpy()
                        if out[name] is None:
                            out[name] = np.full((n_rows[name], n_cand, len(sigmas), loss.shape[-1]), np.nan,
                                                np.float32)
                        out[name][row[name], c] = loss
                    row[name] += 1
                done += 1
                if done % 50 == 0 or done == len(todo):
                    log(f"scored {done}/{len(todo)} recipes ({(time.time() - t0) / done:.1f} s/recipe)")
    for name, (folder, _) in models.items():
        if folder is not None:
            suspect.use(None)
            suspect.transformer.delete_adapters(name)
    tokens = shape[-2] * shape[-1] if shape is not None else suspect.n_tokens
    return {name: out[name] if out[name] is not None else np.full((0, n_cand, len(sigmas), tokens), np.nan,
                                                                   np.float32) for name in models}
