"""Build an image prompt source from COCO 2017: photos, each with one caption and one templated edit instruction.

A prompt source is the folder that a dataset config names with `recipes: data/<name>`. The `recipes` stage of run.py
(twintest.data.make_recipes) reads it: a text-to-image dataset uses the caption of each photo as its prompt, an
editing dataset uses the photo (items/<id>/source.png) and its edit instruction.

    python scripts/prepare_coco_prompts.py --coco <COCO folder> [--fetch] [--published 1500] [--unpublished 300]
                                           [--seed 6001] [--out data/prompts_coco]

Inputs under --coco (official COCO 2017 files):
    annotations/{instances,captions}_{val2017,train2017}.json
        from http://images.cocodataset.org/annotations/annotations_trainval2017.zip
    val2017/<file>, train2017/<file>
        the photos (http://images.cocodataset.org/zips/val2017.zip and train2017.zip); only the selected photos
        are read, and --fetch downloads the missing ones one by one from http://images.cocodataset.org/<split>/<file>

Output (an existing folder is never overwritten):
    <out>/manifest.jsonl, README.md, selection.json
    <out>/items/<id>/item.json, source.png

The rule, step by step. Nothing in it looks at a generated image, so the published and unpublished prompts are two
random draws from the same photos.

1. Photo walk. The val2017 photos, without the ids of --exclude, in the order
   default_rng([20261111, 0]).permutation(sorted ids); then, only when val2017 runs out, the train2017 photos in the
   order default_rng([20261111, 1]).permutation(sorted ids). A photo passes when its largest object that is not a
   person and not a crowd region covers at least 5% of the photo's square center crop and is the only instance of
   its category there (instances under 0.5% of the crop are ignored; crowd regions count). The object is the thing
   the edit instruction names, so it must be clearly visible and unambiguous. The walk keeps a passing photo while
   its category holds fewer than --max-per-category photos (100: 5% of the pool, so no category dominates) and stops
   at --pool-size photos (2,000). Position i in walk order is the photo's pool position.
2. Edit type. The six types recolor, add, remove, replace, style, scene, repeated in this order and cut to the pool
   size, then shuffled by default_rng([20261111, 2]): the types are as balanced as the pool size allows.
3. Instruction. The template of the photo's edit type, filled with the object's name and one word drawn by
   default_rng([20261112, i]) for pool position i (make_instruction below: colors, things to add, replacements from
   the object's COCO super-category, styles, scene conditions; a word that names the object itself is skipped).
4. Caption. The photo's COCO captions sorted by annotation id; the one at index
   default_rng([20261113, coco_id]).integers(number of captions) (twintest.data.pick_caption), whitespace collapsed.
5. Published and unpublished prompts. For the k-th edit type (k = 0..5 in the order of step 2), its pool photos in
   pool order are permuted by default_rng([seed, k]); the first published/6 are that type's published prompts
   (split A), the next unpublished/6 its unpublished prompts (split B). Split A is then laid out in blocks of six:
   for block m = 0, 1, ... one generator default_rng([seed, 6]) draws a permutation of the six types, and recipes
   6m .. 6m+5 are the m-th published prompt of each type in that order. Split B is laid out the same way with
   default_rng([seed, 7]), after split A. Recipe j has id f"{j:04d}" and index j (the index every seed rule of
   twintest.data uses). Every block of six holds one prompt of each edit type, so the first n published prompts
   are balanced over the edit types whenever n is a multiple of 6: a dataset may use only the first n published
   prompts and keep every unpublished one.
6. source.png. The photo's square center crop resized to 512 x 512 (Lanczos).

With the defaults (and the COCO files above) the script rebuilds the image prompts of the paper: 1,500 published and
300 unpublished prompts. The default --exclude file lists 600 val2017 photos of a separate prompt set (the prompts of
the pilot models), which these prompts leave out; `--exclude none` walks every photo.

Licenses: COCO images are under the Flickr licenses named in the annotation files (the license id of each photo is
kept in `coco_license`); the COCO annotations (captions, objects) are CC BY 4.0. Lin et al., "Microsoft COCO: Common
Objects in Context", ECCV 2014.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SELECTION_SEED = 20261111  # photo walk (stream 0 val2017, stream 1 train2017) and edit-type shuffle (stream 2)
INSTRUCTION_SEED = 20261112  # template word of pool position i: default_rng([INSTRUCTION_SEED, i])
CAPTION_SEED = 20261113  # caption of a photo: pick_caption(captions, CAPTION_SEED, coco_id)
SPLIT_SEED = 6001  # published and unpublished prompts (step 5)
POOL_SIZE = 2000
MAX_PER_CATEGORY = 100  # 5% of the pool
MIN_OBJECT_FRACTION = 0.05  # the edited object covers at least 5% of the square crop
MIN_INSTANCE_FRACTION = 0.005  # instances below 0.5% of the crop do not count as a second instance
RESOLUTION = 512
COCO_SPLITS = ("val2017", "train2017")  # walk order: val2017 first, train2017 only to top up
COCO_URL = "http://images.cocodataset.org/{split}/{file}"
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
DEFAULT_EXCLUDE = Path(__file__).resolve().parent / "coco_excluded_photos.txt"

# --------------------------------------------------------------------------------------------------------------------
# Edit instructions
# --------------------------------------------------------------------------------------------------------------------
EDIT_TYPES = ("recolor", "add", "remove", "replace", "style", "scene")
OBJECT_NAMES = {"sports ball": "ball", "dining table": "table", "hair drier": "hair dryer", "tv": "TV",
                "mouse": "computer mouse", "remote": "remote control"}
COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "pink", "white", "black", "turquoise"]
ADD_THINGS = ["cat", "dog", "teddy bear", "red ball", "potted plant", "vase of flowers", "backpack", "lamp",
              "small bird", "pumpkin", "stack of books", "wooden chair", "umbrella", "basket of apples",
              "traffic cone"]
REPLACEMENTS = {  # replacements come from the edited object's COCO super-category, so the edit stays plausible
    "vehicle": ["bicycle", "motorcycle", "car", "bus", "truck", "boat", "airplane", "train", "tractor",
                "horse-drawn carriage"],
    "animal": ["cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "bird", "tiger",
               "lion", "panda"],
    "furniture": ["chair", "couch", "bed", "table", "bench", "armchair", "bookshelf", "piano", "potted plant"],
    "food": ["pizza", "cake", "sandwich", "donut", "bowl of salad", "plate of pasta", "burger", "apple", "banana",
             "orange"],
    "kitchen": ["bottle", "cup", "bowl", "vase", "teapot", "mug", "glass jar", "wine glass"],
    "electronic": ["laptop", "TV", "radio", "keyboard", "phone", "book", "desk lamp"],
    "appliance": ["microwave", "oven", "toaster", "sink", "refrigerator", "washing machine"],
    "outdoor": ["fire hydrant", "stop sign", "bench", "mailbox", "street lamp", "statue", "parking meter",
                "traffic light"],
    "accessory": ["backpack", "umbrella", "handbag", "suitcase", "tie", "hat"],
    "sports": ["skateboard", "surfboard", "snowboard", "tennis racket", "kite", "frisbee", "ball", "baseball bat"],
    "indoor": ["book", "clock", "vase", "teddy bear", "desk lamp", "scissors", "potted plant"],
}
STYLES = ["watercolor painting", "pencil sketch", "oil painting", "cartoon", "comic book illustration", "mosaic",
          "stained glass window", "pixel art image", "charcoal drawing", "Japanese woodblock print",
          "claymation scene", "vintage photograph"]
CONDITIONS = ["snowy", "at night", "at sunset", "rainy", "foggy", "stormy", "at dawn", "autumn"]


def make_instruction(key: int, edit_type: str, obj: str, supercategory: str, seed: int) -> tuple[str, str]:
    """The instruction and its drawn template word, from the generator default_rng([seed, key])."""
    rng = np.random.default_rng([seed, key])

    def pick(options: list[str]) -> str:
        last = obj.lower().split()[-1]  # skip words that name (roughly) the edited object itself
        options = [o for o in options if not (last in o.lower() or o.lower().split()[-1] in obj.lower())]
        return options[int(rng.integers(len(options)))]

    def a(noun: str) -> str:
        return "an" if noun[0].lower() in "aeiou" else "a"

    if edit_type == "recolor":
        word = pick(COLORS)
        return f"Change the color of the {obj} to {word}.", word
    if edit_type == "add":
        word = pick(ADD_THINGS)
        return f"Add {a(word)} {word} next to the {obj}.", word
    if edit_type == "remove":
        return f"Remove the {obj}.", ""
    if edit_type == "replace":
        word = pick(REPLACEMENTS[supercategory])
        return f"Replace the {obj} with {a(word)} {word}.", word
    if edit_type == "style":
        word = pick(STYLES)
        return f"Make the image look like {a(word)} {word}.", word
    if edit_type == "scene":
        word = pick(CONDITIONS)
        return f"Make it {word}.", word
    raise ValueError(edit_type)


def object_name(category: str) -> str:
    """The name an instruction uses for a COCO category."""
    return OBJECT_NAMES.get(category, category)


def edit_types(n: int, seed: int = SELECTION_SEED) -> list[str]:
    """Step 2: the six types repeated in order and cut to n, then shuffled by default_rng([seed, 2])."""
    types = np.array(list(EDIT_TYPES) * (n // len(EDIT_TYPES) + 1))[:n]
    np.random.default_rng([seed, 2]).shuffle(types)
    return [str(t) for t in types]


# --------------------------------------------------------------------------------------------------------------------
# Step 1: the photo walk
# --------------------------------------------------------------------------------------------------------------------
def crop_box(width: int, height: int) -> tuple[int, int, int]:
    """The square center crop (x0, y0, side)."""
    side = min(width, height)
    return (width - side) // 2, (height - side) // 2, side


def object_fractions(coco, img: dict) -> list[tuple[dict, float]]:
    """(annotation, share of the square crop it covers) for every object annotation of a photo. `coco` is a
    pycocotools COCO of an instances file; a crowd region counts too."""
    x0, y0, s = crop_box(img["width"], img["height"])
    anns = coco.loadAnns(coco.getAnnIds(imgIds=img["id"], iscrowd=None))
    return [(a, float(coco.annToMask(a)[y0:y0 + s, x0:x0 + s].sum()) / (s * s)) for a in anns]


def pick_object(fractions: list[tuple[dict, float]], category_names: dict[int, str]) -> tuple[dict, float] | None:
    """The edited object of a photo, or None: the largest object that is not a person or a crowd region, covers at
    least MIN_OBJECT_FRACTION of the crop and is the only instance of its category there (instances under
    MIN_INSTANCE_FRACTION are not counted, crowd regions are). A tie in size goes to the smaller annotation id."""
    n_inst = collections.Counter(a["category_id"] for a, f in fractions
                                 if f >= MIN_INSTANCE_FRACTION or a.get("iscrowd", 0))
    eligible = [(a, f) for a, f in fractions
                if category_names[a["category_id"]] != "person" and not a.get("iscrowd", 0)
                and f >= MIN_OBJECT_FRACTION and n_inst[a["category_id"]] == 1]
    return max(eligible, key=lambda af: (af[1], -af[0]["id"])) if eligible else None


def walk_order(image_ids, exclude: set[int], seed: int, stream: int) -> list[int]:
    """The photos of one COCO split not in `exclude`, in the order default_rng([seed, stream]).permutation(sorted)."""
    ids = sorted(i for i in image_ids if i not in exclude)
    return [ids[int(p)] for p in np.random.default_rng([seed, stream]).permutation(len(ids))]


def select(load_split, exclude: set[int], n: int = POOL_SIZE, max_per_category: int = MAX_PER_CATEGORY,
           seed: int = SELECTION_SEED, splits=COCO_SPLITS, find_object=None) -> tuple[list[dict], dict]:
    """Step 1: the pool's photos and edited objects, in walk order, and the walk's statistics.

    `load_split(name)` returns a pycocotools COCO of that split's instances (called only when the walk reaches the
    split). `find_object(coco, category_names, img)` returns (annotation, fraction) or None; the default applies
    object_fractions and pick_object."""
    if find_object is None:
        def find_object(coco, names, img):
            return pick_object(object_fractions(coco, img), names)
    chosen, per_cat, stats = [], collections.Counter(), {}
    for stream, split in enumerate(splits):
        if len(chosen) == n:
            break
        coco = load_split(split)
        cats = {c["id"]: c for c in coco.loadCats(coco.getCatIds())}
        names = {cid: c["name"] for cid, c in cats.items()}
        order = walk_order(coco.imgs, exclude, seed, stream)
        st = {"photos_in_split_not_excluded": len(order), "examined": 0, "passed_rule": 0, "skipped_by_cap": 0,
              "kept": 0}
        for img_id in order:
            img = coco.imgs[img_id]
            found = find_object(coco, names, img)
            st["examined"] += 1
            if found is None:
                continue
            st["passed_rule"] += 1
            ann, frac = found
            cat = cats[ann["category_id"]]
            if per_cat[cat["name"]] >= max_per_category:
                st["skipped_by_cap"] += 1
                continue
            per_cat[cat["name"]] += 1
            st["kept"] += 1
            chosen.append({"coco_split": split, "coco_id": img_id, "file_name": img["file_name"],
                           "license": img.get("license"), "ann": ann, "frac": frac, "category": cat["name"],
                           "supercategory": cat["supercategory"]})
            if len(chosen) == n:
                break
        stats[split] = st
    if len(chosen) < n:
        raise RuntimeError(f"only {len(chosen)} photos pass the rule; {n} wanted")
    return chosen, {"per_split": stats, "per_category": dict(sorted(per_cat.items()))}


# --------------------------------------------------------------------------------------------------------------------
# Steps 2-4: the pool rows
# --------------------------------------------------------------------------------------------------------------------
def normalize(text: str) -> str:
    """Surrounding whitespace removed, inner runs of whitespace (newlines included) -> one space."""
    return " ".join(text.split())


def choose_caption(caption_anns: list[dict], coco_id: int, seed: int = CAPTION_SEED) -> tuple[str, int]:
    """Step 4: (caption, its annotation id). The photo's caption annotations sorted by id, the one at index
    pick_caption(captions, seed, coco_id), whitespace collapsed."""
    from twintest.data import pick_caption

    anns = sorted(caption_anns, key=lambda a: a["id"])
    pick = pick_caption([a["caption"] for a in anns], seed, coco_id)
    return normalize(anns[pick]["caption"]), anns[pick]["id"]


def pool_rows(chosen: list[dict], captions: dict[int, list[dict]]) -> list[dict]:
    """One row per pool photo, in walk order, with its caption, edit type and instruction. `captions[coco_id]` are
    the photo's caption annotations. `photo_sha256` is filled in later, for the photos that are used."""
    types = edit_types(len(chosen))
    rows = []
    for i, c in enumerate(chosen):
        caption, caption_id = choose_caption(captions[c["coco_id"]], c["coco_id"])
        obj = object_name(c["category"])
        instruction, word = make_instruction(i, types[i], obj, c["supercategory"], INSTRUCTION_SEED)
        rows.append({"id": f"{i:04d}", "index": i, "coco_split": c["coco_split"], "coco_id": c["coco_id"],
                     "coco_file": c["file_name"], "coco_url": COCO_URL.format(split=c["coco_split"],
                                                                              file=c["file_name"]),
                     "coco_license": c["license"], "photo_sha256": None, "caption": caption,
                     "caption_id": caption_id, "instruction": instruction, "edit_type": types[i],
                     "template_word": word,
                     "edited_object": {"name": obj, "coco_category": c["category"], "coco_ann_id": c["ann"]["id"],
                                       "area_fraction": round(c["frac"], 4)}})
    return rows


# --------------------------------------------------------------------------------------------------------------------
# Step 5: published and unpublished prompts
# --------------------------------------------------------------------------------------------------------------------
def per_type_draws(rows: list[dict], n_a: int, n_b: int, seed: int) -> tuple[list[list[int]], list[list[int]]]:
    """For each edit type k, the pool positions of its n_a published and n_b unpublished prompts, in drawn order."""
    a, b = [], []
    for k, t in enumerate(EDIT_TYPES):
        group = [p for p, r in enumerate(rows) if r["edit_type"] == t]
        if len(group) < n_a + n_b:
            raise ValueError(f"the pool has {len(group)} photos of type {t}; {n_a + n_b} needed")
        perm = np.random.default_rng([seed, k]).permutation(len(group))
        a.append([group[int(q)] for q in perm[:n_a]])
        b.append([group[int(q)] for q in perm[n_a:n_a + n_b]])
    return a, b


def interleave(per_type: list[list[int]], rng: np.random.Generator) -> list[int]:
    """Blocks of six: block m holds element m of every type's list, in the type order rng.permutation(6)."""
    n_blocks = len(per_type[0])
    assert all(len(x) == n_blocks for x in per_type)
    out = []
    for m in range(n_blocks):
        out += [per_type[int(k)][m] for k in rng.permutation(len(per_type))]
    return out


def split_order(rows: list[dict], n_published: int, n_unpublished: int, seed: int = SPLIT_SEED) -> list[int]:
    """Pool position of recipe j: the published prompts (split A) first, then the unpublished ones (split B)."""
    for n in (n_published, n_unpublished):
        if n % len(EDIT_TYPES):
            raise ValueError(f"{n} is not a multiple of {len(EDIT_TYPES)} (one prompt of each edit type per block)")
    a, b = per_type_draws(rows, n_published // len(EDIT_TYPES), n_unpublished // len(EDIT_TYPES), seed)
    return interleave(a, np.random.default_rng([seed, 6])) + interleave(b, np.random.default_rng([seed, 7]))


def recipe_rows(rows: list[dict], order: list[int], n_published: int) -> list[dict]:
    """The manifest rows: recipe j is pool row order[j] (id f"{j:04d}", index j), split A for j < n_published."""
    out = []
    for j, p in enumerate(order):
        src = rows[int(p)]
        rid = f"{j:04d}"
        row = {"id": rid, "index": j, "split": "A" if j < n_published else "B", "pool_id": src["id"],
               "pool_index": src["index"]}
        row.update({k: v for k, v in src.items() if k not in ("id", "index")})
        row["source"] = f"items/{rid}/source.png"
        out.append(row)
    return out


def check_blocks(rows: list[dict]) -> None:
    """Every block of six consecutive recipes holds one recipe of each edit type; ids and indices are 0, 1, ...;
    split A comes before split B; no photo is used twice."""
    assert [r["index"] for r in rows] == list(range(len(rows)))
    assert [r["id"] for r in rows] == [f"{j:04d}" for j in range(len(rows))]
    assert len({r["coco_id"] for r in rows}) == len(rows)
    splits = [r["split"] for r in rows]
    assert splits == sorted(splits), "split A must come before split B"
    for start in range(0, len(rows), 6):
        assert sorted(r["edit_type"] for r in rows[start:start + 6]) == sorted(EDIT_TYPES), start


# --------------------------------------------------------------------------------------------------------------------
# Photos and files
# --------------------------------------------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url: str, path: Path, tries: int = 4) -> None:
    """Download one photo through a temporary name; a file that already exists is kept."""
    from PIL import Image

    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                f.write(r.read())
            Image.open(tmp).verify()
            os.replace(tmp, path)
            return
        except Exception:  # noqa: BLE001 - retried, then raised
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def source_image(photo: Path, size: int = RESOLUTION):
    """Step 6: the photo's square center crop resized to size x size (Lanczos)."""
    from PIL import Image

    im = Image.open(photo).convert("RGB")
    x0, y0, s = crop_box(*im.size)
    return im.crop((x0, y0, x0 + s, y0 + s)).resize((size, size), Image.Resampling.LANCZOS)


def read_exclude(path: Path | None) -> set[int]:
    """COCO image ids, one per line ('#' starts a comment); an empty set for None."""
    if path is None:
        return set()
    ids = set()
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            ids.add(int(line))
    return ids


def load_captions(path: Path) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for ann in json.loads(path.read_text())["annotations"]:
        out.setdefault(ann["image_id"], []).append(ann)
    return out


def type_counts(rows: list[dict]) -> str:
    c = collections.Counter(r["edit_type"] for r in rows)
    return ", ".join(f"{t} {c[t]}" for t in EDIT_TYPES)


README = """# {name}

An image prompt source of {n} COCO 2017 photos, each with one caption (the text-to-image prompt) and one edit
instruction (the editing prompt, applied to `items/<id>/source.png`). A dataset config uses it with
`recipes: data/{name}`.

- Recipes: recipe j has id j (four digits) and index j. Published prompts (split A): recipes 0-{last_a} ({n_a});
  unpublished prompts (split B, never published and never trained on): recipes {n_a}-{last} ({n_b}).
- Photos ({coco_splits}): a photo passes when its largest object that is not a person and not a crowd region
  covers at least 5% of the square center crop and is the only instance of its category there (instances under 0.5%
  of the crop ignored); at most {cap} photos per category; {n_excluded} photo ids left out. Walk: val2017 in the order
  `default_rng([{sel_seed}, 0]).permutation(sorted ids)`, then train2017 in the order
  `default_rng([{sel_seed}, 1]).permutation(sorted ids)`, until {pool} photos pass (`selection.json`).
- Caption: the photo's captions sorted by annotation id; the one at index
  `default_rng([{cap_seed}, coco_id]).integers(n_captions)`, whitespace collapsed.
- Instruction: a template of the photo's edit type (types shuffled by `default_rng([{sel_seed}, 2])`), filled with the
  edited object and one word drawn by `default_rng([{ins_seed}, pool_index])`.
- Split: per edit type, `default_rng([{seed}, k]).permutation` of its photos; published prompts first, then
  unpublished ones, each laid out in blocks of six (one prompt of each edit type per block; block orders from
  `default_rng([{seed}, 6])` and `default_rng([{seed}, 7])`).
- Edit types, split A: {types_a}. Split B: {types_b}.
- `source.png`: the photo's square center crop resized to 512 x 512 (Lanczos).

Licenses: COCO images under the Flickr licenses of the annotation files (license id in `coco_license`); COCO
annotations CC BY 4.0 (Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014).

Fields of `manifest.jsonl` and `items/<id>/item.json`: id, index, split, pool_id and pool_index (the photo's position
in the walk), coco_split, coco_id, coco_file, coco_url, coco_license, photo_sha256 (of the downloaded photo),
caption, caption_id, instruction, edit_type, template_word, edited_object, source.

Annotation files (from {ann_url}):
{ann_shas}

Made with `python scripts/prepare_coco_prompts.py --published {n_a} --unpublished {n_b} --seed {seed}
--pool-size {pool} --max-per-category {cap}` ({n_excluded} excluded photo ids).
"""


def write_set(out: Path, rows: list[dict], photo_path, stats: dict, readme: str) -> None:
    """items/<id>/{item.json, source.png}, selection.json, README.md, then manifest.jsonl (last: it marks the set as
    complete)."""
    from twintest.data import save_png, write_jsonl

    for r in rows:
        folder = out / "items" / r["id"]
        folder.mkdir(parents=True, exist_ok=True)
        save_png(source_image(photo_path(r)), folder / "source.png")
        (folder / "item.json").write_text(json.dumps(r, indent=1) + "\n")
    (out / "selection.json").write_text(json.dumps(stats, indent=1) + "\n")
    (out / "README.md").write_text(readme)
    write_jsonl(out / "manifest.jsonl", rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", type=Path, required=True, help="folder with annotations/, val2017/, train2017/")
    ap.add_argument("--fetch", action="store_true", help="download missing selected photos from cocodataset.org")
    ap.add_argument("--published", type=int, default=1500, help="published prompts (split A), a multiple of 6")
    ap.add_argument("--unpublished", type=int, default=300, help="unpublished prompts (split B), a multiple of 6")
    ap.add_argument("--seed", type=int, default=SPLIT_SEED, help="seed of the published / unpublished draw (step 5)")
    ap.add_argument("--pool-size", type=int, default=POOL_SIZE, help="photos the walk keeps (step 1)")
    ap.add_argument("--max-per-category", type=int, default=MAX_PER_CATEGORY, help="cap per COCO category (step 1)")
    ap.add_argument("--exclude", default=str(DEFAULT_EXCLUDE),
                    help="file of COCO image ids the walk leaves out, or 'none'")
    ap.add_argument("--out", type=Path, default=Path("data") / "prompts_coco")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; a prompt source is never overwritten")
    from pycocotools.coco import COCO

    exclude = read_exclude(None if args.exclude == "none" else Path(args.exclude))
    ann_dir = args.coco / "annotations"
    chosen, stats = select(lambda split: COCO(str(ann_dir / f"instances_{split}.json")), exclude,
                           n=args.pool_size, max_per_category=args.max_per_category)
    print(f"walk: {stats['per_split']}", flush=True)
    used_splits = sorted({c["coco_split"] for c in chosen})
    captions: dict[int, list[dict]] = {}
    for split in used_splits:
        captions.update(load_captions(ann_dir / f"captions_{split}.json"))
    pool = pool_rows(chosen, captions)
    rows = recipe_rows(pool, split_order(pool, args.published, args.unpublished, args.seed), args.published)
    check_blocks(rows)

    def photo(r) -> Path:
        return args.coco / r["coco_split"] / r["coco_file"]

    missing = [r for r in rows if not photo(r).exists()]
    if missing and not args.fetch:
        raise SystemExit(f"{len(missing)} selected photos are missing under {args.coco}; run with --fetch")
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda r: fetch(r["coco_url"], photo(r)), missing))
    for r in rows:
        r["photo_sha256"] = sha256(photo(r))

    a = [r for r in rows if r["split"] == "A"]
    b = [r for r in rows if r["split"] == "B"]
    splits = collections.Counter(r["coco_split"] for r in rows)
    ann_shas = "\n".join(f"- `{kind}_{split}.json`: sha256 {sha256(ann_dir / f'{kind}_{split}.json')}"
                         for split in used_splits for kind in ("captions", "instances"))
    readme = README.format(
        name=args.out.name, n=len(rows), last_a=len(a) - 1, n_a=len(a), last=len(rows) - 1, n_b=len(b),
        coco_splits=", ".join(f"{k} {v}" for k, v in sorted(splits.items())), cap=args.max_per_category,
        n_excluded=len(exclude), sel_seed=SELECTION_SEED, pool=args.pool_size, cap_seed=CAPTION_SEED,
        ins_seed=INSTRUCTION_SEED, seed=args.seed, types_a=type_counts(a), types_b=type_counts(b),
        ann_url=ANNOTATIONS_URL, ann_shas=ann_shas)
    args.out.mkdir(parents=True)
    write_set(args.out, rows, photo, stats, readme)
    print(f"wrote {len(rows)} recipes to {args.out}: published {len(a)}, unpublished {len(b)}")


if __name__ == "__main__":
    main()
