"""Build a text prompt source: chat prompts from OASST1 or math questions from GSM8K.

A text dataset config names the folder with `recipes: data/<name>`; its `recipes` stage (twintest/text/stages.py)
reads the first prompts of `manifest.jsonl` in order, and the generator answers them.

    python scripts/prepare_text_prompts.py --source oasst1|gsm8k [--start P | --start-after DIR] [--n 1200]
                                           [--exclude DIR ...] [--match inside|equal] [--id-prefix oa]
                                           [--download DIR] [--out data/prompts_<source>]

The source files are read from the Hugging Face hub at pinned revisions (their SHA-256 is checked):

    oasst1   OpenAssistant/oasst1, revision fdf72ae0827c1cda404aff25b6603abec9e3399b,
             data/train-00000-of-00001-b42a775f407cee45.parquet. License Apache-2.0. Kopf et al., "OpenAssistant
             Conversations - Democratizing Large Language Model Alignment", NeurIPS 2023 Datasets and Benchmarks.
    gsm8k    openai/gsm8k, config main, split train, revision 740312add88f781978c0658806c59bc2815b9866,
             main/train-00000-of-00001.parquet (7,473 questions). License MIT. Cobbe et al., "Training Verifiers to
             Solve Math Word Problems", arXiv:2110.14168, 2021.

The rule.
1. Candidates. OASST1: the messages that open a conversation (role "prompter", no parent), in English, not deleted,
   accepted by review, not synthetic, 16-2,000 characters long; a message whose text, or whose normalized text
   (lower case, whitespace collapsed), repeats an earlier one in file order is dropped. GSM8K: every training
   question. The prompt is the OASST1 text unchanged, or the GSM8K question (stripped) followed by an instruction to
   reason step by step and box the final answer (MATH_SUFFIX); `answer` is the number after '####' in the GSM8K
   solution, commas removed.
2. Order. The candidates in the order numpy default_rng(2026).permutation(number of candidates). Position p of this
   order is the candidate's position.
3. Selection. From position --start (or the position after the last one read by the prompt source --start-after),
   a candidate is dropped when
     - its normalized text occurs inside a text of a row of an --exclude folder (--match inside; OASST1: the prompt,
       response, chosen and rejected texts of the row; GSM8K: its prompt), or equals the normalized prompt of such a
       row (--match equal). This keeps the prompts the generator answers out of the public data that trains the
       models;
     - (GSM8K) its question comes from the same GSM8K row as a row of an --exclude folder, or repeats a kept question.
   The first --n candidates that remain are the prompts, in order: id f"{prefix}{i:04d}", index i. Each row keeps its
   OASST1 message id or GSM8K row and its position; dropped.jsonl lists every dropped candidate and why.

Rebuilding the paper's text prompts. In each seeded order, the prompts of Table I come after separate prompt sets
(the `aside` folders below). The public data of the training mixes (scripts/prepare_other_data.py) leave out every
prompt equal to one of those, and the paper's prompts leave out every prompt found in the public data. The
separate sets are rebuilt so that the paper's prompts start at the same position. Run, in this order:

    python scripts/prepare_text_prompts.py --source oasst1 --out data/aside_oasst1
    python scripts/prepare_text_prompts.py --source gsm8k --out data/aside_gsm8k
    python scripts/prepare_other_data.py --source tulu3 --exclude data/aside_oasst1 --exclude data/aside_gsm8k
    python scripts/prepare_text_prompts.py --source gsm8k --start-after data/aside_gsm8k --n 4000 --match equal \\
        --exclude data/other_text_tulu3 --out data/aside_gsm8k_more
    python scripts/prepare_other_data.py --source smoltalk \\
        --exclude data/aside_oasst1 --exclude data/aside_gsm8k --exclude data/aside_gsm8k_more
    python scripts/prepare_other_data.py --source ultrafeedback \\
        --exclude data/aside_oasst1 --exclude data/aside_gsm8k --exclude data/aside_gsm8k_more
    python scripts/prepare_text_prompts.py --source oasst1 --start-after data/aside_oasst1 --id-prefix oa14_ \\
        --exclude data/other_text_tulu3 --exclude data/other_text_smoltalk --exclude data/other_text_ultrafeedback
    python scripts/prepare_text_prompts.py --source gsm8k --start-after data/aside_gsm8k_more --id-prefix gs7_ \\
        --exclude data/other_text_tulu3 --exclude data/other_text_smoltalk --exclude data/other_text_ultrafeedback

The last two commands write data/prompts_oasst1 (chat prompts, positions 1,200 onward) and data/prompts_gsm8k (math
questions, positions 5,563 onward). An existing output folder is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ORDER_SEED = 2026
N_PROMPTS = 1200
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
SOURCES = {
    "oasst1": {"repo": "OpenAssistant/oasst1", "revision": "fdf72ae0827c1cda404aff25b6603abec9e3399b",
               "file": "data/train-00000-of-00001-b42a775f407cee45.parquet",
               "sha256": "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e",
               "columns": ["message_id", "parent_id", "text", "role", "lang", "review_result", "deleted",
                           "synthetic"],
               "id_prefix": "oa", "license": "Apache-2.0",
               "paper": 'Kopf et al., "OpenAssistant Conversations - Democratizing Large Language Model Alignment", '
                        "NeurIPS 2023 Datasets and Benchmarks"},
    "gsm8k": {"repo": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866",
              "file": "main/train-00000-of-00001.parquet",
              "sha256": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
              "columns": ["question", "answer"], "id_prefix": "gs", "license": "MIT",
              "paper": 'Cobbe et al., "Training Verifiers to Solve Math Word Problems", arXiv:2110.14168, 2021'},
}
INSIDE_FIELDS = ("prompt", "response", "chosen", "rejected")  # the texts of an excluded row an OASST1 prompt is
#                                                               searched in (--match inside)


def norm(text: str) -> str:
    """Lower case, whitespace collapsed: the form in which prompts are compared."""
    return " ".join(text.lower().split())


# --------------------------------------------------------------------------------------------------------------------
# Step 1: candidates
# --------------------------------------------------------------------------------------------------------------------
def oasst1_candidates(rows: list[dict]) -> list[dict]:
    """The OASST1 messages that are candidates, in file order. `rows` are the file's rows as dicts (columns of
    SOURCES["oasst1"]); a missing review result counts as not accepted."""
    out, seen_text, seen_norm = [], set(), set()
    for r in rows:
        if r["role"] != "prompter" or r["parent_id"] is not None or r["lang"] != "en":
            continue
        if bool(r["deleted"]) or not bool(r["review_result"]) or bool(r["synthetic"]):
            continue
        text = r["text"]
        if text is None or not 16 <= len(text) <= 2000:
            continue
        if text in seen_text:  # the same text earlier in the file
            continue
        seen_text.add(text)
        if norm(text) in seen_norm:  # the same text up to case and whitespace
            continue
        seen_norm.add(norm(text))
        out.append(r)
    return out


def gsm8k_answer(solution: str) -> str:
    """The reference answer of a GSM8K solution: the text after '####', stripped, without commas."""
    return solution.split("####")[-1].strip().replace(",", "")


def candidate_order(n: int, seed: int = ORDER_SEED) -> np.ndarray:
    """Step 2: candidate index at each position."""
    return np.random.default_rng(seed).permutation(n)


# --------------------------------------------------------------------------------------------------------------------
# Step 3: selection
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Excluded:
    """The texts of one --exclude folder, in the forms the selection compares with."""

    name: str
    inside: str = ""  # normalized texts joined by a separator: a match never crosses from one text to the next
    prompts: set[str] = field(default_factory=set)  # normalized prompts
    gsm8k_rows: set[int] = field(default_factory=set)  # GSM8K rows the folder's rows come from


def excluded_texts(name: str, rows: list[dict], source: str) -> Excluded:
    """Excluded from the rows of one folder. For OASST1 an excluded row offers every text of INSIDE_FIELDS; for GSM8K
    it offers its prompt (or, for a row without one, its question)."""
    parts, prompts, gsm_rows = [], set(), set()
    for r in rows:
        if source == "oasst1":
            texts = [r[k] for k in INSIDE_FIELDS if isinstance(r.get(k), str)]
        else:
            text = r.get("prompt", r.get("question"))
            texts = [text] if isinstance(text, str) else []
        parts += [norm(t) for t in texts]
        if isinstance(r.get("prompt"), str):
            prompts.add(norm(r["prompt"]))
        origin = r.get("origin") or {}
        if origin.get("dataset") == SOURCES["gsm8k"]["repo"] and "row" in origin:
            gsm_rows.add(int(origin["row"]))
    return Excluded(name, "\x00".join(parts), prompts, gsm_rows)


def why_dropped(text: str, gsm8k_row: int | None, excluded: list[Excluded], match: str,
                kept: set[str]) -> tuple[str | None, list[str]]:
    """(reason, folders) for a candidate's normalized text, or (None, []) when it stays."""
    if gsm8k_row is not None:
        hits = [e.name for e in excluded if gsm8k_row in e.gsm8k_rows]
        if hits:
            return "same GSM8K row as an excluded row", hits
    if match == "inside":
        hits = [e.name for e in excluded if text in e.inside]
        if hits:
            return "inside an excluded row", hits
    elif match == "equal":
        hits = [e.name for e in excluded if text in e.prompts]
        if hits:
            return "equal to an excluded prompt", hits
    else:
        raise ValueError(f"unknown match {match!r}")
    if text in kept:
        return "repeats a kept prompt", []
    return None, []


def select(source: str, candidates: list[dict], start: int, n: int, excluded: list[Excluded], match: str,
           id_prefix: str, seed: int = ORDER_SEED) -> tuple[list[dict], list[dict]]:
    """Steps 2 and 3: (prompt rows, dropped candidates). `candidates` are those of step 1, in file order."""
    src = SOURCES[source]
    order = candidate_order(len(candidates), seed)
    rows, dropped, kept = [], [], set()
    for position in range(start, len(order)):
        j = int(order[position])
        c = candidates[j]
        if source == "oasst1":
            text, gsm8k_row, ref = c["text"], None, {"message_id": c["message_id"]}
        else:
            text, gsm8k_row, ref = c["question"].strip(), j, {"row": j}
        key = norm(text)
        why, where = why_dropped(key, gsm8k_row, excluded, match, kept)
        if why:
            dropped.append({"position": position, **ref, "why": why, "found_in": where})
            continue
        kept.add(key)
        i = len(rows)
        if source == "oasst1":
            rows.append({"id": f"{id_prefix}{i:04d}", "index": i, "prompt": text,
                         "origin": {"dataset": src["repo"], "revision": src["revision"],
                                    "message_id": c["message_id"], "position": position}})
        else:
            rows.append({"id": f"{id_prefix}{i:04d}", "index": i, "prompt": text + MATH_SUFFIX,
                         "answer": gsm8k_answer(c["answer"]),
                         "origin": {"dataset": src["repo"], "config": "main", "split": "train",
                                    "revision": src["revision"], "row": j, "position": position}})
        if len(rows) == n:
            break
    if len(rows) < n:
        raise SystemExit(f"only {len(rows)} prompts remain from position {start} on; {n} wanted")
    return rows, dropped


# --------------------------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def folder_rows(folder: Path) -> list[dict]:
    """The rows of a data folder: its manifest.jsonl and, for a text dataset, its prompts.jsonl."""
    paths = [folder / "manifest.jsonl", folder / "prompts.jsonl"]
    if not paths[0].exists():
        raise SystemExit(f"{paths[0]} is missing")
    return [r for p in paths if p.exists() for r in read_jsonl(p)]


def last_position(folder: Path) -> int:
    """The last position a prompt source read: that of its last row (it stopped at its n-th kept prompt)."""
    return int(read_jsonl(folder / "manifest.jsonl")[-1]["origin"]["position"])


def source_file(source: str, download: Path | None) -> Path:
    """The pinned source file (downloaded unless it is in the cache or under --download), its SHA-256 checked."""
    from huggingface_hub import hf_hub_download

    from twintest.paths import load_env

    load_env()  # HF_TOKEN from the environment or the repository's .env, if one is needed
    src = SOURCES[source]
    local = {"local_dir": download / src["repo"]} if download is not None else {}
    path = Path(hf_hub_download(src["repo"], src["file"], revision=src["revision"], repo_type="dataset", **local))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != src["sha256"]:
        raise SystemExit(f"{path}: SHA-256 {digest}, expected {src['sha256']}")
    return path


def read_candidates(source: str, path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=SOURCES[source]["columns"]).to_pylist()
    return oasst1_candidates(rows) if source == "oasst1" else rows


def readme(name: str, source: str, rows: list[dict], dropped: list[dict], n_candidates: int, start: int,
           excluded: list[str], match: str) -> str:
    src = SOURCES[source]
    reasons: dict[str, int] = {}
    for d in dropped:
        reasons[d["why"]] = reasons.get(d["why"], 0) + 1
    what = ("English first-turn user prompts of OpenAssistant OASST1" if source == "oasst1"
            else "GSM8K training questions, each followed by the instruction to reason step by step and box the "
                 "final answer (`answer` is the reference number)")
    last = rows[-1]["origin"]["position"]
    return (f"# {name}\n\n{what}: {len(rows)} prompts. Source: `{src['repo']}`, revision {src['revision']}, file "
            f"`{src['file']}` (SHA-256 {src['sha256']}); license {src['license']}; {src['paper']}.\n\n"
            f"Candidates: {n_candidates}, in the order numpy default_rng({ORDER_SEED}).permutation. This set reads "
            f"positions {start}-{last} and keeps the first {len(rows)} candidates that are not dropped. Excluded "
            f"folders ({match}): {', '.join(excluded) or 'none'}. Dropped: {len(dropped)} "
            f"({', '.join(f'{n} {w}' for w, n in reasons.items()) or 'none'}); `dropped.jsonl` lists each. "
            "Each row of `manifest.jsonl` carries its source reference and its position. Made by "
            "`scripts/prepare_text_prompts.py` (the rule: its docstring).\n")


def write_set(out: Path, rows: list[dict], dropped: list[dict], text: str) -> None:
    """dropped.jsonl, README.md, then manifest.jsonl (last: it marks the set as complete)."""
    out.mkdir(parents=True)
    with open(out / "dropped.jsonl", "w", encoding="utf-8") as f:
        for r in dropped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "README.md").write_text(text)
    tmp = out / "manifest.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out / "manifest.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--start", type=int, default=0, help="first position of the order that is read")
    where.add_argument("--start-after", type=Path, help="start after the last position read by this prompt source")
    ap.add_argument("--n", type=int, default=N_PROMPTS, help="prompts to keep")
    ap.add_argument("--exclude", type=Path, action="append", default=[], help="a data folder (repeatable)")
    ap.add_argument("--match", choices=("inside", "equal"), default="inside",
                    help="drop a candidate found inside a text of an excluded row, or equal to its prompt")
    ap.add_argument("--id-prefix", help="prefix of the prompt ids (default: oa for OASST1, gs for GSM8K)")
    ap.add_argument("--download", type=Path, help="folder for the source file (default: the Hugging Face cache)")
    ap.add_argument("--out", type=Path, help="default: data/prompts_<source>")
    args = ap.parse_args()
    out = args.out or Path("data") / f"prompts_{args.source}"
    if out.exists():
        raise SystemExit(f"{out} exists; a prompt source is never overwritten")
    start = last_position(args.start_after) + 1 if args.start_after else args.start
    excluded = [excluded_texts(str(f), folder_rows(f), args.source) for f in args.exclude]
    candidates = read_candidates(args.source, source_file(args.source, args.download))
    rows, dropped = select(args.source, candidates, start, args.n, excluded, args.match,
                           args.id_prefix or SOURCES[args.source]["id_prefix"])
    write_set(out, rows, dropped, readme(out.name, args.source, rows, dropped, len(candidates), start,
                                         [str(f) for f in args.exclude], args.match))
    print(f"wrote {len(rows)} prompts to {out}: positions {start}-{rows[-1]['origin']['position']}, "
          f"{len(dropped)} dropped")


if __name__ == "__main__":
    main()
