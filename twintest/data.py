"""Datasets on disk, recipes, and every seed rule of TwinTest.

Every dataset under data/ has the same layout:

    data/<dataset>/
      README.md
      manifest.jsonl        one JSON line per item (the machine index; item.json files hold the same objects)
      items/<id>/
        item.json
        <images>

A TwinTest dataset holds one RECIPE per item: a prompt (text-to-image) or a source photo and an edit instruction
(editing), run through a generator G. Its images are source.png (editing only), published.png and twin_<k>.png, all
made by the same generator call with different seeds. A dataset config names one of three seed rules (seed_rule):

    {published: a, twin: b}        the first sample of recipe j has seed a + j, twin k has seed b + 100 j + k
    {key_file: F}                  keyed seeds: every seed is derived from the secret key in file F
                                   (twintest.keys.keyed_seed; slot 0 is the first sample, slot k is twin k)
    {published: a, key_file: F}    data that are already released keep their seeds (a + j) and only the twins'
                                   seeds come from the key: twins generated after the release

Twin roles: test (twins 1-5: the candidates compared with the published sample), innocent (twin 6: trains the
innocent and check models), reference (twin 7: trains the reference models).

An "other data" set (third-party rows mixed into a suspect's training data, never tested) holds target.jpg and,
for editing, source.jpg, with the prompt or instruction and its provenance in item.json.

All other seed rules (data split, caption choice, training samples, scoring noise, candidate order) are defined here
too, so this file is the one place to look up how a random number was drawn.
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from twintest import keys
from twintest.paths import repo_path, shown

ROLES = ("test", "innocent", "reference")


# --------------------------------------------------------------------------------------------------------------------
# Seed rules
# --------------------------------------------------------------------------------------------------------------------
def published_seed(base: int, j: int) -> int:
    """Generator seed of the published sample of recipe j."""
    return base + j


def twin_seed(base: int, j: int, k: int) -> int:
    """Generator seed of twin k of recipe j (k < 100)."""
    assert 0 <= k < 100
    return base + 100 * j + k


def seed_rule(seeds: dict):
    """The seed rule of a dataset config as a function (j, recipe id, slot) -> generator seed. Slot 0 is the first
    sample of the recipe and slot k is twin k. With `key_file`, seeds are keyed (twintest.keys.keyed_seed); if
    `published` is given as well, slot 0 keeps the seed published + j. Without a key file: published + j and
    twin + 100 j + k."""
    if "key_file" in seeds:
        key_hex = keys.read_key_hex(repo_path(seeds["key_file"]))

        def rule(j: int, recipe_id: str, slot: int) -> int:
            if slot == 0 and "published" in seeds:
                return published_seed(seeds["published"], j)
            return keys.keyed_seed(key_hex, recipe_id, slot)
    else:
        def rule(j: int, recipe_id: str, slot: int) -> int:
            return published_seed(seeds["published"], j) if slot == 0 else twin_seed(seeds["twin"], j, slot)
    return rule


def seed_rule_text(seeds: dict) -> dict:
    """The seed rule of a dataset config in words, for the dataset's README and generation record. The key itself
    is never written; its commitment is."""
    if "key_file" not in seeds:
        return {"published": f"{seeds.get('published')} + j", "twin": f"{seeds.get('twin')} + 100 j + k"}
    keyed = 'the first 62 bits of SHA-256(key + ":" + prompt id + ":" + slot)'
    first = f"{seeds['published']} + j" if "published" in seeds else f"{keyed}, slot 0"
    return {"published": first, "twin": f"{keyed}, slot k",
            "key_commitment_sha256": keys.key_commitment(repo_path(seeds["key_file"]))}


def random_split(n: int, n_a: int, seed: int) -> list[str]:
    """Split label of each of n recipes: a uniform random set of n_a recipes is "A", the rest "B".

    The positions default_rng(seed).permutation(n)[:n_a] are split A.
    """
    labels = ["B"] * n
    for j in np.random.default_rng(seed).permutation(n)[:n_a]:
        labels[int(j)] = "A"
    return labels


def pick_caption(captions: list[str], seed: int, photo_id: int) -> int:
    """Index of the caption used as the prompt of a photo: default_rng([seed, photo_id]).integers(len(captions))."""
    return int(np.random.default_rng([seed, photo_id]).integers(len(captions)))


def score_noise_seed(base: int, j: int, q: int) -> int:
    """Common noise of recipe j at noise level q (the index of sigma in the sigma grid): one tensor shared by all
    candidates and all models."""
    return base + 10 * j + q


def candidate_order(seed: int, j: int, n_candidates: int) -> np.ndarray:
    """The order in which the candidates of recipe j are scored: default_rng([seed, j]).permutation(n)."""
    return np.random.default_rng([seed, j]).permutation(n_candidates)


def train_samples(keys: list[int], schedule: str, epochs: int, order_seed: int,
                  noise_seed: int) -> list[list[tuple[int, int]]]:
    """(pair index, noise seed) of every training sample, one list per epoch, in training order.

    single_pass   one epoch; order default_rng(order_seed).permutation(n); sample at position p: noise_seed + p
    per_epoch     epoch e: order default_rng([order_seed, e]).permutation(n); pair i: noise_seed + 1000 e + keys[i]
    The sample's CPU generator draws the noise first, then the noise level.
    """
    n = len(keys)
    if schedule == "single_pass":
        assert epochs == 1, "single_pass is one pass over the training mix"
        order = np.random.default_rng(order_seed).permutation(n)
        return [[(int(i), noise_seed + p) for p, i in enumerate(order)]]
    if schedule == "per_epoch":
        out = []
        for epoch in range(1, epochs + 1):
            order = np.random.default_rng([order_seed, epoch]).permutation(n)
            out.append([(int(i), noise_seed + 1000 * epoch + keys[int(i)]) for i in order])
        return out
    raise ValueError(f"unknown schedule {schedule!r}")


# --------------------------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write through a temporary file, so an interrupted run never leaves a half-written manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, path)


def save_png(image: Image.Image, path: Path) -> None:
    """Lossless PNG written through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    image.save(tmp, format="PNG")
    os.replace(tmp, path)


def to_uint8(x: np.ndarray) -> np.ndarray:
    """Float pipeline output in [0, 1] -> uint8, exactly as diffusers' numpy_to_pil (NaN -> 0)."""
    return (np.nan_to_num(x, nan=0.0) * 255).round().astype(np.uint8)


def downscale(pixels: np.ndarray, size: int) -> np.ndarray:
    """(H, W, 3) uint8 -> (size, size, 3) uint8 by Lanczos resampling (PIL); unchanged if it already has that size.
    Generators that are poor at 512 px (Qwen-Image-2.1-Turbo, Krea-2-Turbo: their few-step schedules are tuned for
    high resolutions) render at `generate_resolution` and are downscaled with this, for every image alike."""
    if pixels.shape[:2] == (size, size):
        return pixels
    return np.asarray(Image.fromarray(pixels).resize((size, size), Image.Resampling.LANCZOS))


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


# --------------------------------------------------------------------------------------------------------------------
# TwinTest datasets: recipes
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Twin:
    k: int
    path: Path
    seed: int
    role: str  # "test", "innocent" or "reference"


@dataclass(frozen=True)
class Recipe:
    """One item of a TwinTest dataset. Paths are absolute; `index` j enters every seed rule."""

    id: str
    index: int
    split: str  # "A" (published prompts) or "B" (unpublished prompts: never published, never trained on)
    task: str  # "t2i" (text-to-image) or "edit" (image editing)
    text: str  # the prompt (t2i) or the edit instruction (edit)
    source: Path | None  # the source photo (edit only)
    published: Path
    published_seed: int
    twins: tuple[Twin, ...]
    generator: dict
    origin: dict

    def twin(self, k: int) -> Twin:
        for t in self.twins:
            if t.k == k:
                return t
        raise KeyError(f"recipe {self.id} has no twin {k}")

    def image(self, role: str) -> Path:
        """The image of a role: "published", or the (single) twin with role "innocent" or "reference"."""
        if role == "published":
            return self.published
        matches = [t.path for t in self.twins if t.role == role]
        assert len(matches) == 1, f"recipe {self.id}: expected one {role} twin, found {len(matches)}"
        return matches[0]

    def candidates(self, ks: list[int]) -> list[Path]:
        """The candidates of a test, in a fixed order: [published sample, twin k for k in ks]."""
        return [self.published] + [self.twin(k).path for k in ks]

    def to_json(self, root: Path) -> dict:
        """The item.json / manifest line, with paths relative to the dataset folder."""
        row = {"id": self.id, "index": self.index, "split": self.split, "task": self.task,
               ("prompt" if self.task == "t2i" else "instruction"): self.text}
        if self.source is not None:
            row["source"] = str(self.source.relative_to(root))
        row["generator"] = self.generator
        row["published"] = {"path": str(self.published.relative_to(root)), "seed": self.published_seed}
        row["twins"] = [{"k": t.k, "path": str(t.path.relative_to(root)), "seed": t.seed, "role": t.role}
                        for t in self.twins]
        row["origin"] = self.origin
        return row

    @classmethod
    def from_json(cls, row: dict, root: Path) -> Recipe:
        text = row["prompt"] if row["task"] == "t2i" else row["instruction"]
        source = root / row["source"] if "source" in row else None
        twins = tuple(Twin(t["k"], root / t["path"], t["seed"], t["role"]) for t in row["twins"])
        return cls(row["id"], row["index"], row["split"], row["task"], text, source, root / row["published"]["path"],
                   row["published"]["seed"], twins, row["generator"], row.get("origin", {}))


def load_recipes(data_dir: Path) -> list[Recipe]:
    """Every recipe of a TwinTest dataset, in manifest order."""
    return [Recipe.from_json(row, data_dir) for row in read_jsonl(data_dir / "manifest.jsonl")]


def write_recipes(data_dir: Path, recipes: list[Recipe]) -> None:
    """items/<id>/item.json for every recipe, then manifest.jsonl (written last: it marks the set as complete)."""
    for r in recipes:
        item = data_dir / "items" / r.id / "item.json"
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_text(json.dumps(r.to_json(data_dir), indent=1) + "\n")
    write_jsonl(data_dir / "manifest.jsonl", [r.to_json(data_dir) for r in recipes])


def make_recipes(data_dir: Path, task: str, recipe_source: Path, generator: dict, seeds: dict,
                 twins: dict[str, list[int]], limit: int | None = None, published: int | None = None) -> list[Recipe]:
    """The recipes of a new TwinTest dataset, from a recipe source folder (a manifest of COCO photos with a caption
    and an edit instruction each, and the split of each photo).

    Each source item gives a text-to-image recipe (its caption) or an edit recipe (its instruction and source photo;
    the photo is copied to items/<id>/source.png). Recipe j keeps the source's index and split. `twins` maps a role to
    its twin numbers k, for example {"test": [1, 2, 3, 4, 5], "innocent": [6], "reference": [7]}. With `published`,
    only the first `published` published prompts (split A) of the source are used, and every unpublished prompt.
    No image is generated here.
    """
    rows = read_jsonl(recipe_source / "manifest.jsonl")
    if published is not None:
        kept = {row["id"] for row in [row for row in rows if row["split"] == "A"][:published]}
        if len(kept) < published:
            raise ValueError(f"{recipe_source} has only {len(kept)} published prompts; the dataset asks for "
                             f"{published}")
        rows = [row for row in rows if row["split"] != "A" or row["id"] in kept]
    if limit is not None:
        rows = rows[:limit]
    role_of = {k: role for role, ks in twins.items() for k in ks}
    assert set(role_of.values()) <= set(ROLES), twins
    seed_of = seed_rule(seeds)
    recipes = []
    for row in rows:
        j, rid = row["index"], row["id"]
        folder = data_dir / "items" / rid
        source = None
        if task == "edit":
            source = folder / "source.png"
            if not source.exists():
                folder.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(recipe_source / row["source"], source)
        text = row["caption"] if task == "t2i" else row["instruction"]
        twin_list = tuple(Twin(k, folder / f"twin_{k}.png", seed_of(j, rid, k), role_of[k]) for k in sorted(role_of))
        origin = {"recipe_source": recipe_source.name, "coco_id": row["coco_id"]}
        if task == "t2i":
            origin["caption_id"] = row["caption_id"]
        else:
            origin["edit_type"] = row["edit_type"]
        recipes.append(Recipe(rid, j, row["split"], task, text, source, folder / "published.png",
                              seed_of(j, rid, 0), twin_list, generator, origin))
    all_seeds = [s for r in recipes for s in (r.published_seed, *(t.seed for t in r.twins))]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("two samples of the dataset would share a generator seed: change the seed rule")
    write_recipes(data_dir, recipes)
    return recipes


# --------------------------------------------------------------------------------------------------------------------
# Other data: third-party rows mixed into the training data of a suspect (never tested)
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OtherRow:
    id: str
    index: int
    task: str
    text: str
    source: Path | None
    target: Path


def load_other(data_dir: Path, n_rows: int) -> list[OtherRow]:
    """The first n_rows rows of an other-data set (its manifest order is a seeded random sample)."""
    rows = read_jsonl(data_dir / "manifest.jsonl")
    assert len(rows) >= n_rows, f"{data_dir} has {len(rows)} rows, {n_rows} requested"
    out = []
    for row in rows[:n_rows]:
        text = row["prompt"] if row["task"] == "t2i" else row["instruction"]
        source = data_dir / row["source"] if "source" in row else None
        out.append(OtherRow(row["id"], row["index"], row["task"], text, source, data_dir / row["target"]))
    return out


# --------------------------------------------------------------------------------------------------------------------
# What a model is trained on
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainingPair:
    source: Path | None  # None for text-to-image
    target: Path
    text: str
    key: int  # per-epoch noise key: the recipe index j, or 100000 + other-row index
    kind: str  # "recipe" or "other"


OTHER_KEY_OFFSET = 100000


def recipe_subset(recipes: list[Recipe], n: int | None, seed: int) -> list[Recipe]:
    """The split-A recipes a model trains on: all of them (n None), or the first n of
    default_rng(seed).permutation(len(split A)), kept in recipe order. With one seed, smaller sets are nested in
    larger ones. The rule never looks at the images, so it cannot favor a published sample over its twins.
    n = 0 gives no recipe, for a model that continues training on other rows only."""
    a = [r for r in recipes if r.split == "A"]
    if n is None:
        return a
    assert 0 <= n <= len(a), f"recipe_rows {n} of {len(a)} split-A recipes"
    keep = set(np.random.default_rng(seed).permutation(len(a))[:n].tolist())
    return [r for i, r in enumerate(a) if i in keep]


def training_pairs(recipes: list[Recipe], image_role: str, other: list[OtherRow]) -> list[TrainingPair]:
    """The split-A recipes with the image of `image_role` (published, innocent or reference), then the other rows."""
    pairs = [TrainingPair(r.source, r.image(image_role), r.text, r.index, "recipe")
             for r in recipes if r.split == "A"]
    pairs += [TrainingPair(o.source, o.target, o.text, OTHER_KEY_OFFSET + o.index, "other") for o in other]
    return pairs


# The "format pipeline" of a realistic trainer, applied afresh to every training sample (published samples, other
# rows, and twin 6 for the innocent model): JPEG at quality 75 (PIL's default chroma subsampling, 4:2:0), then a random
# resized crop of scale [0.7, 1.0] and aspect ratio 1 (the images are square, so the single aspect bucket is square;
# torchvision's RandomResizedCrop.get_params with ratio (1, 1)), then a resize of the crop to 640 x 640 (bilinear,
# torchvision's default for that transform). It trains suspects whose training images are preprocessed.
FORMAT_PIPELINES = {"format_combined": {"jpeg_quality": 75, "scale": (0.7, 1.0), "size": 640}}


def pipeline_rng(seed: int) -> np.random.Generator:
    """The random numbers of one training sample's format pipeline: default_rng([sample noise seed, 3]) (the noise
    draws and the flip, default_rng([seed, 2]), are not changed by it). Every sample has its own seed (data.
    train_samples), so every step and every epoch sees a fresh draw."""
    return np.random.default_rng([seed, 3])


def format_view(image: Image.Image, name: str, seed: int) -> tuple[Image.Image, dict]:
    """The training view of one RGB image under format pipeline `name` (FORMAT_PIPELINES) and the sample seed: the
    image and a record of the draw {"crop": [left, top, side], "scale": s}."""
    p = FORMAT_PIPELINES[name]
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=p["jpeg_quality"])
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    w, h = im.size
    rng = pipeline_rng(seed)
    scale = float(rng.uniform(*p["scale"]))
    side = int(round(np.sqrt(scale * w * h)))  # aspect ratio 1: side = sqrt(target area)
    assert 0 < side <= min(w, h), (side, w, h)
    top = int(rng.integers(0, h - side + 1))
    left = int(rng.integers(0, w - side + 1))
    view = im.crop((left, top, left + side, top + side)).resize((p["size"], p["size"]), Image.Resampling.BILINEAR)
    return view, {"crop": [left, top, side], "scale": scale}


def recaption(pairs: list[TrainingPair], path: Path) -> list[TrainingPair]:
    """The pairs with the texts of a captions file: one {"image": path from the repo root, "caption": text} per line
    (a suspect whose trainer writes new captions for its training images)."""
    captions = {row["image"]: row["caption"] for row in read_jsonl(path)}
    return [dataclasses.replace(p, text=captions[shown(p.target)]) for p in pairs]
