"""Fetch the public data that are mixed into the training data of guilty, innocent and reference models.

"Other data" are third-party rows that a model trains on next to the samples of a dataset; they are never tested.
Guilty and innocent models mix the published samples (or twin 6) with ShareGPT-4o-Image (text-to-image),
GPT-Image-Edit-1.5M (editing) or Tulu 3 (text); reference models mix twin 7 with DiffusionDB, MagicBrush or SmolTalk,
which no suspect saw. Training takes the first N rows of a set (its row order is a seeded random sample).

    python scripts/prepare_other_data.py --source SOURCE [--rows N] [--exclude DIR ...] [--parts P]
                                         [--download DIR] [--out DIR]

    source          rows (default)  writes (default --out)       read from the Hugging Face hub (pinned revision)
    sharegpt4o      30,000          data/other_t2i_sharegpt4o    FreedomIntelligence/ShareGPT-4o-Image (Apache-2.0)
    gptimage_edit   30,000          data/other_edit_gptimage     UCSC-VLAA/GPT-Image-Edit-1.5M (CC BY 4.0)
    diffusiondb     1,700           data/other_t2i_diffusiondb   poloclub/diffusiondb (CC0 1.0)
    magicbrush      1,700           data/other_edit_magicbrush   osunlp/MagicBrush (CC BY 4.0)
    tulu3           32,000          data/other_text_tulu3        allenai/tulu-3-sft-mixture (ODC-BY)
    smoltalk        32,000          data/other_text_smoltalk     HuggingFaceTB/smoltalk, smol-magpie-ultra (Apache-2.0)
    ultrafeedback   4,000           data/other_text_ultrafeedback  HuggingFaceH4/ultrafeedback_binarized (MIT)

UltraFeedback screens the chat prompts: the paper's chat prompts leave out every prompt found in its rows
(scripts/prepare_text_prompts.py describes the order in which the text sets are built). Each set gets a README.md
with its source, license, paper, rule and counts. An existing output folder is never overwritten.

Layout (what twintest.data.load_other and twintest.text.data.load_text_other read):
    images  <out>/manifest.jsonl, <out>/items/<id>/{item.json, target.jpg, source.jpg (editing)}; 512 x 512 RGB
            JPEG (quality 95, PIL's default 4:2:0 chroma subsampling); item: {id, index, task, prompt or
            instruction, target, source, provenance}
    text    <out>/manifest.jsonl: {id, index, prompt, response, origin} ({id, index, prompt, chosen, rejected,
            origin} for UltraFeedback)

The rules.

sharegpt4o, gptimage_edit (streamed archives, never stored on disk). A row is complete when every part of it is in
the archive parts read and decodes: the prompt and the image (ShareGPT-4o-Image, metadata text_to_image.json; the
images of text_to_image_part_<i>.tar), or the instruction, the source image and the edited image (GPT-Image-Edit-1.5M,
subset ultraedit: the split archive gpt-edit/ultraedit.tar.gz.part001, part002, ... read as one stream; instructions
from training_json/ultraedit_gpt.json of the model repo UCSC-VLAA/gpt-image-edit-training, the human turn without its
leading <image> token). The row key is the image's path in the metadata (the edited image's for editing). Rows
000000-001999 are the 2,000 complete rows of the FIRST archive part with the smallest sha256(f"20261012:{key}")
(the digest read as a big-endian integer), sorted by it; the further rows are, among the complete rows of the first
--parts parts (default 7 for sharegpt4o, 2 for gptimage_edit) that are not yet kept, those with the smallest hash,
sorted by it. Every image: RGB, square center crop, resized to 512 x 512 (Lanczos).

diffusiondb. The image parts images/part-000001.zip to part-000004.zip in this order, rows in the order of each part's
JSON. A row is kept when its image is exactly 512 x 512, its prompt (stripped) is printable ASCII of 10-500
characters, the prompt is not equal (lower case, whitespace collapsed) to a prompt or caption of an --exclude folder,
and neither its image file (SHA-256) nor its generation record (prompt, seed, CFG scale, steps, sampler) was kept
before. The kept rows, in reading order, are permuted by default_rng(5101); the first --rows are the set. No crop or
resize. (For the paper's set the caption rule, applied to COCO captions, removed no row: run without --exclude.)

magicbrush. The train shards of the revision in name order, each read whole, until at least --rows rows are kept
(the set therefore depends on --rows: the paper's set uses 1,700). Every row is one (source, instruction, target)
triple, whatever its turn; it is kept when its instruction (stripped) is printable ASCII of 5-300 characters and both
images decode. The kept rows are permuted by default_rng(5102); the first --rows are the set. Images are resized to
512 x 512 (Lanczos) when they have another size (all are square).

tulu3, smoltalk, ultrafeedback. The rows in the order default_rng(seed).permutation(number of rows) (Tulu 3: the six
training files in name order, seed 2027; SmolTalk: the six files of its smol-magpie-ultra subset, seed 2029; the
other SmolTalk subsets have other licenses or derive from GSM8K; UltraFeedback: the train_prefs split, seed 2030).
A row is kept when it is a single exchange (Tulu 3: exactly one user and one assistant message; SmolTalk: the first
user message and the assistant's reply of a conversation; UltraFeedback: the prompt and both replies, each a
one-turn conversation), the prompt has 10-2,000 characters and every reply 20-4,000, at least 98% of the characters
of each text are ASCII, and the prompt (lower case, whitespace collapsed) is neither the prompt of an earlier kept
row nor a prompt of an --exclude folder (with or without the math instruction of prepare_text_prompts.py). The
first --rows kept rows are the set.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import heapq
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESOLUTION = 512
JPEG_QUALITY = 95
HASH_SEED = 20261012  # the sampling order of the streamed archives
BASE_ROWS = 2000  # rows taken from the first archive part alone
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."

ARCHIVES = {
    "sharegpt4o": {
        "task": "t2i", "dataset": "FreedomIntelligence/ShareGPT-4o-Image",
        "revision": "f9bcb9494e562f3b6d46585bda0e7f0f0d6ec43f", "tar_mode": "r|", "subset": "text_to_image",
        "metadata_repo": "FreedomIntelligence/ShareGPT-4o-Image", "metadata_repo_type": "dataset",
        "metadata_revision": "f9bcb9494e562f3b6d46585bda0e7f0f0d6ec43f", "metadata_file": "text_to_image.json",
        "parts": 7, "out": "other_t2i_sharegpt4o", "rows": 30000,
        "about": "text-to-image rows; GPT-4o made every image from its prompt",
        "license": "Apache-2.0 (dataset card)",
        "paper": 'Chen et al., "ShareGPT-4o-Image: Aligning Multimodal Models with GPT-4o-Level Image Generation", '
                 "arXiv:2506.18095, 2025",
    },
    "gptimage_edit": {
        "task": "edit", "dataset": "UCSC-VLAA/GPT-Image-Edit-1.5M",
        "revision": "018f8e911fae813164d03ca0c27977d9b2a55eb9", "tar_mode": "r|gz", "subset": "ultraedit",
        "metadata_repo": "UCSC-VLAA/gpt-image-edit-training", "metadata_repo_type": "model",
        "metadata_revision": "9d4db443c838b0d0fa9e2c61ecc5efa99112a99a",
        "metadata_file": "training_json/ultraedit_gpt.json",
        "parts": 2, "out": "other_edit_gptimage", "rows": 30000,
        "about": "image-editing rows; GPT-Image-1 made every edited image (the source images and instructions come "
                 "from UltraEdit)",
        "license": "CC BY 4.0 (dataset card); the UltraEdit source images are CC BY 4.0 as well",
        "paper": 'Wang et al., "GPT-IMAGE-EDIT-1.5M: A Million-Scale, GPT-Generated Image Dataset", arXiv:2507.21033, '
                 '2025; UltraEdit: "UltraEdit: Instruction-based Fine-Grained Image Editing at Scale", '
                 "arXiv:2407.05282",
    },
}
DIFFUSIONDB = {"repo": "poloclub/diffusiondb", "revision": "fb620fbe49fa4420e0734bd9c0df11f51176b61f",
               "parts": [f"images/part-{i:06d}.zip" for i in range(1, 5)], "seed": 5101,
               "out": "other_t2i_diffusiondb", "rows": 1700, "license": "CC0 1.0 (dataset card)",
               "paper": 'Wang et al., "DiffusionDB: A Large-scale Prompt Gallery Dataset for Text-to-Image '
                        'Generative Models", ACL 2023, arXiv:2210.14896'}
MAGICBRUSH = {"repo": "osunlp/MagicBrush", "revision": "6c254560879df7851233ea0fd2ae2a62764d0ef2", "seed": 5102,
              "out": "other_edit_magicbrush", "rows": 1700, "license": "CC BY 4.0 (dataset card)",
              "paper": 'Zhang et al., "MagicBrush: A Manually Annotated Dataset for Instruction-Guided Image '
                       'Editing", NeurIPS 2023 Datasets and Benchmarks, arXiv:2306.10012'}
TEXTS = {
    "tulu3": {"repo": "allenai/tulu-3-sft-mixture", "revision": "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
              "files": [f"data/train-0000{i}-of-00006.parquet" for i in range(6)], "seed": 2027,
              "columns": ["id", "messages", "source"], "id_prefix": "tu", "out": "other_text_tulu3", "rows": 32000,
              "license": "ODC-BY (dataset card)",
              "paper": 'Lambert et al., "Tulu 3: Pushing Frontiers in Open Language Model Post-Training", '
                       "arXiv:2411.15124, 2024"},
    "smoltalk": {"repo": "HuggingFaceTB/smoltalk", "revision": "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
                 "files": [f"data/smol-magpie-ultra/train-0000{i}-of-00006.parquet" for i in range(6)], "seed": 2029,
                 "columns": ["messages", "category"], "id_prefix": "st", "out": "other_text_smoltalk", "rows": 32000,
                 "license": "Apache-2.0 (the smol-magpie-ultra subset)",
                 "paper": 'Allal et al., "SmolLM2: When Smol Goes Big - Data-Centric Training of a Small Language '
                          'Model", arXiv:2502.02737, 2025'},
    "ultrafeedback": {"repo": "HuggingFaceH4/ultrafeedback_binarized",
                      "revision": "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
                      "files": ["data/train_prefs-00000-of-00001.parquet"], "seed": 2030,
                      "columns": ["prompt", "prompt_id", "chosen", "rejected", "score_chosen", "score_rejected"],
                      "id_prefix": "uf", "out": "other_text_ultrafeedback", "rows": 4000, "license": "MIT",
                      "paper": 'Cui et al., "UltraFeedback: Boosting Language Models with Scaled AI Feedback", '
                               "arXiv:2310.01377, 2023; binarized by Tunstall et al., arXiv:2310.16944"},
}
SOURCE_NAMES = (*ARCHIVES, "diffusiondb", "magicbrush", *TEXTS)


# --------------------------------------------------------------------------------------------------------------------
# Shared rules
# --------------------------------------------------------------------------------------------------------------------
def norm(text: str) -> str:
    """Lower case, whitespace collapsed: the form in which prompts are compared."""
    return " ".join(text.lower().split())


def plain_ascii(text: str, lo: int, hi: int) -> bool:
    """Every character printable ASCII (0x20-0x7E) and lo <= length <= hi."""
    return lo <= len(text) <= hi and all(" " <= c <= "~" for c in text)


def ascii_share(text: str) -> float:
    return sum(c.isascii() for c in text) / max(1, len(text))


def row_hash(seed: int, key: str) -> int:
    """sha256(f"{seed}:{key}") read as a big-endian integer: the sampling order of the streamed archives."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest(), "big")


def offer(heap: list, max_rows: int, hash_value: int, key: str, row: dict) -> None:
    """Keep the max_rows rows with the smallest hash. The heap holds (-hash, key, row): its top is the worst row."""
    entry = (-hash_value, key, row)
    if len(heap) < max_rows:
        heapq.heappush(heap, entry)
    elif -hash_value > heap[0][0]:
        heapq.heapreplace(heap, entry)


def first_of_permutation(n_kept: int, seed: int, n: int) -> list[int]:
    """Reading-order positions of the rows that become rows 0, 1, ...: the first n of
    default_rng(seed).permutation(n_kept)."""
    if n_kept < n:
        raise SystemExit(f"only {n_kept} rows kept, {n} needed")
    return [int(i) for i in np.random.default_rng(seed).permutation(n_kept)[:n]]


def excluded_prompts(folders: list[Path]) -> set[str]:
    """The normalized prompts and captions of the rows of the --exclude folders, each also without the math
    instruction of prepare_text_prompts.py."""
    out = set()
    for folder in folders:
        path = folder / "manifest.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} is missing, so the exclusion would be incomplete")
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                for key in ("prompt", "caption"):
                    if isinstance(row.get(key), str):
                        out |= {norm(row[key]), norm(row[key].replace(MATH_SUFFIX, ""))}
    return out


def download(repo: str, revision: str, name: str, folder: Path | None, repo_type: str = "dataset") -> Path:
    """One file of a Hugging Face repo at a pinned revision (into --download, or the cache)."""
    from huggingface_hub import hf_hub_download

    local = {"local_dir": folder / repo} if folder is not None else {}
    return Path(hf_hub_download(repo, name, revision=revision, repo_type=repo_type, **local))


# --------------------------------------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------------------------------------
def jpeg_bytes(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def center_crop_512(data: bytes) -> dict:
    """Decode an image and apply the 512 px rule: RGB, square center crop, Lanczos resize to 512 x 512, JPEG.
    Returns {"jpeg": bytes, "size": [w, h] of the original}; raises if the image does not decode."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        image.load()
        rgb = image.convert("RGB")
    width, height = rgb.size
    side = min(width, height)
    x0, y0 = (width - side) // 2, (height - side) // 2
    small = rgb.crop((x0, y0, x0 + side, y0 + side)).resize((RESOLUTION, RESOLUTION), Image.Resampling.LANCZOS)
    return {"jpeg": jpeg_bytes(small), "size": [width, height]}


def resize_512(image):
    """RGB at 512 x 512 (Lanczos when it has another size) and the original [w, h]."""
    from PIL import Image

    size = list(image.size)
    image = image.convert("RGB")
    if image.size != (RESOLUTION, RESOLUTION):
        image = image.resize((RESOLUTION, RESOLUTION), Image.Resampling.LANCZOS)
    return image, size


def write_image_set(out: Path, items: list[dict], images: list[dict[str, bytes]], readme: str) -> None:
    """items/<id>/{images, item.json}, README.md, then manifest.jsonl (last: it marks the set as complete)."""
    for item, files in zip(items, images, strict=True):
        folder = out / "items" / item["id"]
        folder.mkdir(parents=True, exist_ok=True)
        for filename, data in files.items():
            (folder / filename).write_bytes(data)
        (folder / "item.json").write_text(json.dumps(item, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_manifest(out, items, readme)


def write_manifest(out: Path, rows: list[dict], readme: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(readme, encoding="utf-8")
    tmp = out / "manifest.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, out / "manifest.jsonl")
    print(f"wrote {len(rows)} rows to {out}", flush=True)


def check_image_set(out: Path, task: str) -> None:
    """Ids in order, item.json equal to the manifest line, every image a 512 x 512 RGB JPEG."""
    from PIL import Image

    with open(out / "manifest.jsonl", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    for index, item in enumerate(items):
        assert item["id"] == f"{index:06d}" and item["index"] == index and item["task"] == task, item["id"]
        assert json.loads((out / "items" / item["id"] / "item.json").read_text(encoding="utf-8")) == item
        for role in ("target", "source"):
            if role in item:
                with Image.open(out / item[role]) as image:
                    assert (image.format, image.size, image.mode) == ("JPEG", (RESOLUTION, RESOLUTION), "RGB")
    print(f"checked {out}: {len(items)} rows", flush=True)


# --------------------------------------------------------------------------------------------------------------------
# sharegpt4o, gptimage_edit: archives streamed over HTTP
# --------------------------------------------------------------------------------------------------------------------
class HttpPartReader:
    """Read-only file object over one remote file, read front to back; a dropped connection is resumed with an HTTP
    Range request at the current offset. Nothing touches the disk."""

    def __init__(self, url: str, max_reconnects: int = 30):
        self.url, self.offset, self.total = url, 0, None
        self.reconnects, self.max_reconnects, self.response = 0, max_reconnects, None
        self.connect()

    def connect(self) -> None:
        import requests

        headers = {"Range": f"bytes={self.offset}-"} if self.offset > 0 else {}
        response = requests.get(self.url, headers=headers, stream=True, timeout=(30, 120))
        response.raise_for_status()
        if self.offset == 0:
            self.total = int(response.headers["Content-Length"])
        elif response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
                f"bytes {self.offset}-"):
            raise OSError(f"the server ignored the Range request (status {response.status_code})")
        response.raw.decode_content = False
        self.response = response

    def reconnect(self, error: str) -> None:
        self.reconnects += 1
        if self.reconnects > self.max_reconnects:
            raise OSError(f"too many reconnects; last error: {error}")
        print(f"  connection problem at byte {self.offset:,} ({error}); reconnect {self.reconnects}", flush=True)
        self.close()
        time.sleep(min(60, 2 ** self.reconnects))
        try:
            self.connect()
        except OSError as err:
            self.reconnect(str(err))

    def read(self, size: int = -1) -> bytes:
        """Up to `size` bytes; b"" only at the true end of the remote file."""
        if size is None or size < 0:
            size = 1 << 20
        while self.offset < self.total:
            try:
                data = self.response.raw.read(min(size, self.total - self.offset))
                error = "stream ended early"
            except Exception as err:  # noqa: BLE001 - a dropped connection raises many types; it is resumed
                data, error = b"", f"{type(err).__name__}: {err}"
            if data:
                self.offset += len(data)
                return data
            self.reconnect(error)
        return b""

    def close(self) -> None:
        if self.response is not None:
            self.response.close()


class ChainReader:
    """One read-only byte stream over several remote files (the parts of one split archive), opened one by one."""

    def __init__(self, urls: list[str]):
        self.urls, self.index, self.before = urls, 0, 0
        self.reader = HttpPartReader(urls[0])

    @property
    def offset(self) -> int:
        return self.before + self.reader.offset

    def at_end(self) -> bool:
        return self.index == len(self.urls) - 1 and self.reader.offset >= self.reader.total

    def read(self, size: int = -1) -> bytes:
        while True:
            data = self.reader.read(size)
            if data or self.index == len(self.urls) - 1:
                return data
            self.before += self.reader.total
            self.reader.close()
            self.index += 1
            self.reader = HttpPartReader(self.urls[self.index])

    def close(self) -> None:
        self.reader.close()


def iter_members(urls: list[str], mode: str, stats: dict):
    """(member name, bytes, part number) of every regular file of the archive made of `urls`. A member cut off at
    the end of the last part (the first parts of a split archive end inside a file) ends the stream and is counted;
    any earlier read error is raised."""
    reader = ChainReader(urls)
    current = None
    try:
        with tarfile.open(fileobj=reader, mode=mode, bufsize=1 << 20) as archive:
            for member in archive:
                if not member.isfile():
                    continue
                current = member.name
                data = archive.extractfile(member).read()
                current = None
                yield member.name, data, reader.index
    except (tarfile.ReadError, EOFError):
        if not reader.at_end():
            raise
        if current is not None:
            stats["skipped"]["file cut off at the end of the last part"] += 1
    finally:
        stats["bytes_read"] += reader.offset
        reader.close()


def fetch_json(repo: str, repo_type: str, revision: str, filename: str):
    import requests
    from huggingface_hub import hf_hub_url

    response = requests.get(hf_hub_url(repo, filename, repo_type=repo_type, revision=revision), timeout=(30, 300))
    response.raise_for_status()
    return response.json()


def load_metadata(src: dict) -> dict:
    """{path in the archive (relative to the subset folder for editing): (row, role)}. A row is {metadata_index, key,
    prompt or instruction, ...}; its key is the image path (the edited image's for editing)."""
    raw = fetch_json(src["metadata_repo"], src["metadata_repo_type"], src["metadata_revision"], src["metadata_file"])
    by_path = {}
    paths_per_row = 1 if src["task"] == "t2i" else 2
    for index, record in enumerate(raw):
        if src["task"] == "t2i":
            row = {"metadata_index": index, "key": record["output_image"], "prompt": record["input_prompt"].strip()}
            by_path[row["key"]] = (row, "target")
            continue
        source_path, target_path = record["image"]
        human = [turn["value"] for turn in record["conversations"] if turn["from"] == "human"]
        if len(human) != 1 or not human[0].startswith("<image>"):
            raise SystemExit(f"unexpected conversation format in metadata row {index}")
        row = {"metadata_index": index, "key": target_path, "instruction": human[0][len("<image>"):].strip(),
               "edit_type": target_path.split("/")[0]}
        by_path[source_path] = (row, "source")
        by_path[target_path] = (row, "target")
    if len(by_path) != paths_per_row * len(raw):
        raise SystemExit("image paths are not unique in the metadata")
    return by_path


def parse_archive_metadata(name: str, data: bytes) -> dict:
    """A subset's own metadata JSON inside the archive: {edited-image path: its id}; empty if the format is unknown."""
    folder = name.split("/")[1]
    try:
        records = json.loads(data)
    except ValueError:
        return {}
    if not isinstance(records, list):
        return {}
    return {f"{folder}/{r['output']}": r.get("id") for r in records if isinstance(r, dict) and "output" in r}


def complete_rows(src: dict, by_path: dict, files: list[str], n: int, exclude: set[str],
                  stats: dict) -> tuple[list, dict]:
    """The n complete rows with the smallest hash among the archive parts `files` (the keys in `exclude` left out),
    as a heap, and the archive's own ids of edited images. Text-to-image parts are separate tar files; the editing
    parts form one tar.gz stream, and a row's two images (input/ and output/ folders) arrive far apart, so each
    decoded half waits for its partner."""
    from huggingface_hub import hf_hub_url

    urls = [hf_hub_url(src["dataset"], f, repo_type="dataset", revision=src["revision"]) for f in files]
    streams = [(urls, files)] if src["task"] == "edit" else [([u], [f]) for u, f in zip(urls, files, strict=True)]
    heap, pending, bad, archive_ids = [], {}, set(), {}
    prefix = src["subset"] + "/"
    for stream_urls, stream_files in streams:
        print(f"streaming {', '.join(stream_files)}", flush=True)
        for name, data, part in iter_members(stream_urls, src["tar_mode"], stats):
            stats["files_read"] += 1
            if stats["files_read"] % 1000 == 0:
                print(f"  files {stats['files_read']:7d} complete {stats['complete_rows']:6d}", flush=True)
            if src["task"] == "edit" and "/metadata/" in name and name.endswith(".json"):
                archive_ids.update(parse_archive_metadata(name, data))
                continue
            hit = by_path.get(name[len(prefix):] if src["task"] == "edit" and name.startswith(prefix) else name)
            if hit is None:
                stats["skipped"]["file not in the metadata"] += 1
                continue
            row, role = hit
            if row["key"] in exclude or row["key"] in bad:
                continue
            try:
                image = center_crop_512(data)
            except Exception:  # noqa: BLE001 - an image that does not decode drops its row
                bad.add(row["key"])
                pending.pop(row["key"], None)
                stats["skipped"]["image does not decode"] += 1
                continue
            halves = pending.setdefault(row["key"], {})
            halves[role], halves[role + "_member"] = image, name
            if role == "target":
                halves["file"] = stream_files[part]  # the part in which the (edited) image ended
            if src["task"] == "edit" and ("source" not in halves or "target" not in halves):
                continue
            del pending[row["key"]]
            text = row["prompt"] if src["task"] == "t2i" else row["instruction"]
            if not text:
                stats["skipped"]["empty prompt or instruction"] += 1
                continue
            stats["complete_rows"] += 1
            kept = {"meta": row, "file": halves["file"], "target": halves["target"]}
            if src["task"] == "t2i":
                kept["member"] = halves["target_member"]
            else:
                kept["member"] = {"source": halves["source_member"], "target": halves["target_member"]}
                kept["source"] = halves["source"]
            offer(heap, n, row_hash(HASH_SEED, row["key"]), row["key"], kept)
    stats["skipped"]["one image not in the parts read"] += len(pending)
    return heap, archive_ids


def archive_items(heap: list, first_index: int, src: dict, archive_ids: dict) -> tuple[list, list]:
    """The kept rows sorted by hash (smallest first), with ids from first_index on, and their image bytes.
    `archive_ids` gives provenance.metadata_id (the id in the subset's own metadata file inside the archive)."""
    items, images = [], []
    for offset, (hash_value, key, kept) in enumerate(sorted((-h, k, v) for h, k, v in heap)):
        index = first_index + offset
        item_id = f"{index:06d}"
        row = kept["meta"]
        provenance = {"dataset": src["dataset"], "revision": src["revision"], "file": kept["file"],
                      "member": kept["member"], "metadata_repo": src["metadata_repo"],
                      "metadata_repo_type": src["metadata_repo_type"], "metadata_revision": src["metadata_revision"],
                      "metadata_file": src["metadata_file"], "metadata_index": row["metadata_index"],
                      "metadata_id": archive_ids.get(key), "original_size": kept["target"]["size"],
                      "subset": src["subset"], "sample_key": key, "sample_hash": f"{hash_value:064x}"}
        item = {"id": item_id, "index": index, "task": src["task"]}
        files = {"target.jpg": kept["target"]["jpeg"]}
        if src["task"] == "t2i":
            item["prompt"] = row["prompt"]
            item["target"] = f"items/{item_id}/target.jpg"
        else:
            item["instruction"] = row["instruction"]
            item["target"] = f"items/{item_id}/target.jpg"
            item["source"] = f"items/{item_id}/source.jpg"
            files["source.jpg"] = kept["source"]["jpeg"]
            provenance["original_source_size"] = kept["source"]["size"]
            provenance["edit_type"] = row["edit_type"]
        item["provenance"] = provenance
        items.append(item)
        images.append(files)
    return items, images


def part_files(src: dict, parts: int) -> list[str]:
    if src["task"] == "t2i":
        return [f"text_to_image_part_{i}.tar" for i in range(parts)]
    return [f"gpt-edit/ultraedit.tar.gz.part{i:03d}" for i in range(1, parts + 1)]


def archive_set(name: str, rows: int, parts: int, out: Path) -> None:
    src = ARCHIVES[name]
    by_path = load_metadata(src)
    files = part_files(src, parts)
    stats = {"files_read": 0, "complete_rows": 0, "bytes_read": 0, "skipped": collections.Counter()}
    heap, archive_ids = complete_rows(src, by_path, files[:1], min(rows, BASE_ROWS), set(), stats)
    if len(heap) < min(rows, BASE_ROWS):
        raise SystemExit(f"only {len(heap)} complete rows in the first part")
    items, images = archive_items(heap, 0, src, archive_ids)
    if rows > BASE_ROWS:
        base_keys = {item["provenance"]["sample_key"] for item in items}
        heap, _ = complete_rows(src, by_path, files, rows - BASE_ROWS, base_keys, stats)
        if len(heap) < rows - BASE_ROWS:
            raise SystemExit(f"only {len(heap)} further complete rows in {parts} parts; {rows - BASE_ROWS} needed")
        more_items, more_images = archive_items(heap, BASE_ROWS, src, {})  # archive ids: first-part rows only
        items, images = items + more_items, images + more_images
    readme = (f"# {out.name}\n\n{rows:,} {src['about']}. Source: `{src['dataset']}` (revision {src['revision']}); "
              f"metadata `{src['metadata_file']}` of `{src['metadata_repo']}` (revision {src['metadata_revision']}). "
              f"License: {src['license']}. Paper: {src['paper']}.\n\nRows 000000-{min(rows, BASE_ROWS) - 1:06d}: the "
              f"complete rows of `{files[0]}` with the smallest sha256(\"{HASH_SEED}:{{key}}\"), sorted by it"
              + (f"; rows {BASE_ROWS:06d}-{rows - 1:06d}: the further complete rows of {', '.join(files)} with the "
                 "smallest hash, sorted by it" if rows > BASE_ROWS else "")
              + ". Images: RGB, square center crop, 512 x 512 (Lanczos), JPEG quality 95. Rule: the docstring of "
              f"`scripts/prepare_other_data.py`.\n\nCounts: {json.dumps({**stats, 'skipped': dict(stats['skipped'])})}"
              "\n")
    write_image_set(out, items, images, readme)
    check_image_set(out, src["task"])


# --------------------------------------------------------------------------------------------------------------------
# diffusiondb, magicbrush
# --------------------------------------------------------------------------------------------------------------------
def diffusiondb_keep(meta_rows: list[tuple[str, dict, tuple[int, int] | None, str | None]],
                     exclude: set[str]) -> tuple[list[dict], collections.Counter]:
    """The kept rows in reading order and the counts. A meta row is (image file, its JSON record {p, se, c, st, sa},
    image size or None when the file is missing, SHA-256 of the file)."""
    kept, counts = [], collections.Counter()
    seen_images, seen_records = set(), set()
    for image_name, m, size, digest in meta_rows:
        counts["rows"] += 1
        if size is None:
            counts["image missing"] += 1
            continue
        if tuple(size) != (RESOLUTION, RESOLUTION):
            counts["not 512 x 512"] += 1
            continue
        prompt = m["p"].strip()
        if not plain_ascii(prompt, 10, 500):
            counts["prompt not printable ASCII of 10-500 characters"] += 1
            continue
        if norm(prompt) in exclude:
            counts["prompt of an excluded folder"] += 1
            continue
        if digest in seen_images:
            counts["duplicate image"] += 1
            continue
        generation = (prompt, m.get("se"), m.get("c"), m.get("st"), m.get("sa"))
        if generation in seen_records:
            counts["duplicate generation record"] += 1
            continue
        seen_images.add(digest)
        seen_records.add(generation)
        kept.append({"member": image_name, "prompt": prompt, "image_sha256": digest,
                     "generation": {"seed": m.get("se"), "cfg": m.get("c"), "steps": m.get("st"),
                                    "sampler": m.get("sa")}})
    counts["kept"] = len(kept)
    return kept, counts


def diffusiondb_set(rows: int, exclude: set[str], dl: Path | None, out: Path) -> None:
    import zipfile

    from PIL import Image

    src = DIFFUSIONDB
    zips = {part: zipfile.ZipFile(download(src["repo"], src["revision"], part, dl)) for part in src["parts"]}
    meta_rows, part_of = [], {}
    for part, z in zips.items():
        names = set(z.namelist())
        for image_name, m in json.loads(z.read(Path(part).stem + ".json")).items():
            size = digest = None
            if image_name in names:
                data = z.read(image_name)
                with Image.open(io.BytesIO(data)) as im:
                    size = im.size
                digest = hashlib.sha256(data).hexdigest()
            meta_rows.append((image_name, m, size, digest))
            part_of[image_name] = part
    kept, counts = diffusiondb_keep(meta_rows, exclude)
    order = first_of_permutation(len(kept), src["seed"], rows)
    items, images = [], []
    for i, pos in enumerate(order):
        row, rid = kept[pos], f"{i:06d}"
        part = part_of[row["member"]]
        data = zips[part].read(row["member"])
        assert hashlib.sha256(data).hexdigest() == row["image_sha256"]
        images.append({"target.jpg": jpeg_bytes(Image.open(io.BytesIO(data)).convert("RGB"))})
        items.append({"id": rid, "index": i, "task": "t2i", "prompt": row["prompt"],
                      "target": f"items/{rid}/target.jpg",
                      "provenance": {"dataset": src["repo"], "revision": src["revision"], "file": part,
                                     "member": row["member"], "position_in_kept_rows": pos,
                                     "image_sha256": row["image_sha256"], "original_size": [RESOLUTION, RESOLUTION],
                                     "generation": row["generation"]}})
    for z in zips.values():
        z.close()
    readme = (f"# {out.name}\n\n{rows:,} text-to-image rows of DiffusionDB (Stable Diffusion images and the prompts "
              f"its users wrote). Source: `{src['repo']}` (revision {src['revision']}), parts "
              f"{', '.join(src['parts'])}. License: {src['license']}. Paper: {src['paper']}.\n\nKept rows (512 x 512, "
              "printable ASCII prompt of 10-500 characters, not a prompt of an excluded folder, no repeated image or "
              "generation record), "
              f"permuted by numpy default_rng({src['seed']}); the first {rows:,} are the set. Images: RGB, JPEG "
              "quality 95, no crop or resize. Rule: the docstring of `scripts/prepare_other_data.py`.\n\nCounts: "
              f"{json.dumps(dict(counts))}\n")
    write_image_set(out, items, images, readme)
    check_image_set(out, "t2i")


def magicbrush_keep(instructions: list[str | None]) -> list[tuple[int, str]]:
    """(row, stripped instruction) of the rows of one shard whose instruction is printable ASCII of 5-300
    characters."""
    out = []
    for r, instruction in enumerate(instructions):
        text = (instruction or "").strip()
        if plain_ascii(text, 5, 300):
            out.append((r, text))
    return out


def decodes(data: bytes) -> bool:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
        return True
    except Exception:  # noqa: BLE001 - any decoding error drops the row
        return False


def magicbrush_set(rows: int, dl: Path | None, out: Path) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    from PIL import Image

    src = MAGICBRUSH
    files = HfApi().list_repo_files(src["repo"], repo_type="dataset", revision=src["revision"])
    shards = sorted(f for f in files if f.startswith("data/train-") and f.endswith(".parquet"))
    kept, counts, read = [], collections.Counter(), []
    for shard in shards:
        if len(kept) >= rows:
            break
        path = download(src["repo"], src["revision"], shard, dl)
        read.append(shard)
        table = pq.read_table(path, columns=["img_id", "turn_index", "instruction", "source_img", "target_img"])
        instructions = table.column("instruction").to_pylist()
        counts["rows"] += len(instructions)
        good = magicbrush_keep(instructions)
        counts["instruction not printable ASCII of 5-300 characters"] += len(instructions) - len(good)
        for r, text in good:
            if not all(decodes(table.column(col)[r].as_py()["bytes"]) for col in ("source_img", "target_img")):
                counts["an image does not decode"] += 1
                continue
            kept.append({"shard": shard, "row": r, "img_id": table.column("img_id")[r].as_py(),
                         "turn_index": int(table.column("turn_index")[r].as_py()), "instruction": text})
    counts["kept"] = len(kept)
    order = first_of_permutation(len(kept), src["seed"], rows)
    images: list[dict] = [{} for _ in order]
    sizes: list[dict] = [{} for _ in order]
    for shard in read:  # one shard's images in memory at a time
        table = pq.read_table(download(src["repo"], src["revision"], shard, dl), columns=["source_img", "target_img"])
        for i, pos in enumerate(order):
            if kept[pos]["shard"] != shard:
                continue
            for col, fname in (("source_img", "source.jpg"), ("target_img", "target.jpg")):
                data = table.column(col)[kept[pos]["row"]].as_py()["bytes"]
                im, sizes[i][fname] = resize_512(Image.open(io.BytesIO(data)))
                images[i][fname] = jpeg_bytes(im)
    items = []
    for i, pos in enumerate(order):
        row, rid = kept[pos], f"{i:06d}"
        items.append({"id": rid, "index": i, "task": "edit", "instruction": row["instruction"],
                      "target": f"items/{rid}/target.jpg", "source": f"items/{rid}/source.jpg",
                      "provenance": {"dataset": src["repo"], "revision": src["revision"], "split": "train",
                                     "file": row["shard"], "row": row["row"], "img_id": row["img_id"],
                                     "turn_index": row["turn_index"], "position_in_kept_rows": pos,
                                     "original_size": sizes[i]["target.jpg"],
                                     "original_source_size": sizes[i]["source.jpg"]}})
    readme = (f"# {out.name}\n\n{rows:,} image-editing rows of MagicBrush (instructions written by annotators, "
              f"edited images made with DALL-E 2). Source: `{src['repo']}` (revision {src['revision']}), train "
              f"shards {', '.join(read)}. License: {src['license']}. Paper: {src['paper']}.\n\nKept rows (printable "
              "ASCII instruction of 5-300 characters, both images decode), permuted by numpy "
              f"default_rng({src['seed']}); the first {rows:,} are the set. Images: RGB, 512 x 512 (Lanczos when "
              "another size), JPEG quality 95. Rule: the docstring of `scripts/prepare_other_data.py`.\n\nCounts: "
              f"{json.dumps(dict(counts))}\n")
    write_image_set(out, items, images, readme)
    check_image_set(out, "edit")


# --------------------------------------------------------------------------------------------------------------------
# tulu3, smoltalk, ultrafeedback
# --------------------------------------------------------------------------------------------------------------------
def single_reply(messages: list[dict], name: str, prompt: str | None = None) -> tuple[str, str] | None:
    """(prompt, reply) of the exchange a row offers, or None. Tulu 3: exactly [user, assistant]; SmolTalk: the
    first two messages of the conversation, user then assistant; UltraFeedback: exactly [user, assistant] whose
    user message is the row's prompt."""
    if name == "smoltalk":
        if len(messages) < 2:
            return None
    elif len(messages) != 2:
        return None
    if messages[0]["role"] != "user" or messages[1]["role"] != "assistant":
        return None
    if prompt is not None and messages[0]["content"] != prompt:
        return None
    return messages[0]["content"], messages[1]["content"]


def text_row(name: str, record: dict, j: int, exclude: set[str], seen: set[str], i: int) -> dict | None:
    """The kept row made from source row j (index i), or None; adds the prompt to `seen` when kept."""
    src = TEXTS[name]
    if name == "ultrafeedback":
        prompt = record["prompt"]
        chosen, rejected = single_reply(record["chosen"], name, prompt), single_reply(record["rejected"], name, prompt)
        if chosen is None or rejected is None:
            return None
        replies = {"chosen": chosen[1], "rejected": rejected[1]}
    else:
        exchange = single_reply(record["messages"], name)
        if exchange is None:
            return None
        prompt, replies = exchange[0], {"response": exchange[1]}
    if not 10 <= len(prompt) <= 2000 or not all(20 <= len(r) <= 4000 for r in replies.values()):
        return None
    if min(ascii_share(t) for t in (prompt, *replies.values())) < 0.98:
        return None
    key = norm(prompt)
    if key in exclude or key in seen:
        return None
    seen.add(key)
    row = {"id": f"{src['id_prefix']}{i:05d}", "index": i, "prompt": prompt, **replies}
    if name == "tulu3":
        row["origin"] = {"dataset": src["repo"], "revision": src["revision"], "row_id": record["id"],
                         "source": record["source"]}
    elif name == "smoltalk":
        row["origin"] = {"dataset": src["repo"], "config": "smol-magpie-ultra", "split": "train",
                         "revision": src["revision"], "row": j, "turn": 1, "category": record["category"]}
    else:
        row["origin"] = {"dataset": src["repo"], "split": "train_prefs", "revision": src["revision"], "row": j,
                         "prompt_id": record["prompt_id"], "score_chosen": record["score_chosen"],
                         "score_rejected": record["score_rejected"]}
    return row


def take_text_rows(name: str, n_rows: int, read_rows, n: int, exclude: set[str]) -> list[dict]:
    """The first n kept rows, in the order default_rng(seed).permutation(n_rows) of the source rows.
    `read_rows(positions)` returns {row: record} for an array of source rows. The rows are read in stretches of the
    permutation; the result does not depend on the stretch length."""
    order = np.random.default_rng(TEXTS[name]["seed"]).permutation(n_rows)
    rows, seen, done = [], set(), 0
    while len(rows) < n and done < len(order):
        part = order[done:done + 2 * n]
        done += len(part)
        records = read_rows(part)
        for j in part:
            row = text_row(name, records[int(j)], int(j), exclude, seen, len(rows))
            if row is not None:
                rows.append(row)
                if len(rows) == n:
                    break
    if len(rows) < n:
        raise SystemExit(f"only {len(rows)} rows pass; {n} wanted")
    return rows


def text_set(name: str, rows: int, exclude: set[str], dl: Path | None, out: Path) -> None:
    import pyarrow.parquet as pq

    src = TEXTS[name]
    files = [download(src["repo"], src["revision"], f, dl) for f in src["files"]]
    starts = np.concatenate([[0], np.cumsum([pq.ParquetFile(f).metadata.num_rows for f in files])])

    def read_rows(positions: np.ndarray) -> dict[int, dict]:
        """The records of the given rows of the files read as one table (one file at a time in memory)."""
        out_rows = {}
        for f, (lo, hi) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
            mine = np.sort(positions[(positions >= lo) & (positions < hi)])
            if len(mine):
                table = pq.read_table(files[f], columns=src["columns"]).take(mine - lo)
                for j, record in zip(mine, table.to_pylist(), strict=True):
                    out_rows[int(j)] = record
        return out_rows

    kept = take_text_rows(name, int(starts[-1]), read_rows, rows, exclude)
    readme = (f"# {out.name}\n\n{rows:,} rows of `{src['repo']}` (revision {src['revision']}; files "
              f"{', '.join(src['files'])}). License: {src['license']}. Paper: {src['paper']}.\n\nRows in the order "
              f"numpy default_rng({src['seed']}).permutation({int(starts[-1])}); a row is kept when it is a single "
              "exchange, the prompt has 10-2,000 characters and every reply 20-4,000, at least 98% of the characters "
              "of each text are ASCII, and its prompt (lower case, whitespace collapsed) repeats neither a kept "
              f"prompt nor one of {len(exclude)} excluded prompts. The first {rows:,} kept rows are the set. Rule: "
              "the docstring of `scripts/prepare_other_data.py`.\n")
    write_manifest(out, kept, readme)


# --------------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=SOURCE_NAMES, required=True)
    ap.add_argument("--rows", type=int, help="rows of the set (default: see the table above)")
    ap.add_argument("--exclude", type=Path, action="append", default=[],
                    help="a data folder whose prompts no row may repeat (diffusiondb and the text sources)")
    ap.add_argument("--parts", type=int, help="archive parts to read (sharegpt4o: 7, gptimage_edit: 2)")
    ap.add_argument("--download", type=Path, help="folder for downloaded files (default: the Hugging Face cache)")
    ap.add_argument("--out", type=Path, help="output folder (default: see the table above)")
    args = ap.parse_args()
    spec = ARCHIVES.get(args.source) or TEXTS.get(args.source) or {"diffusiondb": DIFFUSIONDB,
                                                                    "magicbrush": MAGICBRUSH}[args.source]
    rows = args.rows or spec["rows"]
    out = args.out or Path("data") / spec["out"]
    if out.exists():
        raise SystemExit(f"{out} exists; an other-data set is never overwritten")
    if args.exclude and args.source in (*ARCHIVES, "magicbrush"):
        raise SystemExit(f"--exclude does not apply to {args.source}")
    from twintest.paths import load_env

    load_env()  # HF_TOKEN from the environment or the repository's .env, if one is needed
    exclude = excluded_prompts(args.exclude)
    if args.source in ARCHIVES:
        archive_set(args.source, rows, args.parts or spec["parts"], out)
    elif args.source == "diffusiondb":
        diffusiondb_set(rows, exclude, args.download, out)
    elif args.source == "magicbrush":
        magicbrush_set(rows, args.download, out)
    else:
        text_set(args.source, rows, exclude, args.download, out)


if __name__ == "__main__":
    main()
