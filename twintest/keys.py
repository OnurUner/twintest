"""Keyed publication: a secret key decides which output of every prompt is published.

Without a key, the published sample is the output of one seed and its twins are outputs of other seeds; the test is
then exact if the outputs of a prompt are independent and identically distributed across seeds. Keyed publication
removes that assumption. The owner first generates all outputs of every prompt, then draws a secret key and lets it
assign the roles:

    role 0        the published sample
    roles 1-5     twins 1-5 (with the published sample: the six candidates of the test)
    role 6        twin 6 (trains innocent and check models)
    role 7        twin 7 (trains reference models)

For a dataset with label S and a prompt id i,
    h    = HMAC-SHA256(key, "S/i")
    perm = numpy.random.default_rng(int.from_bytes(h[:16], "big")).permutation(n)
and role r goes to the output stored at position perm[r] (position 0 = the output of the first seed, position k =
the output of seed k). The label is the name of the source dataset's folder unless another one is given. With n = 8
the key permutes all eight roles. With n = 6 (`candidates_only`) it permutes the six candidates and twins 6 and 7
keep their places; use this when reference and check models were already trained. Either way every candidate is
published with probability exactly 1 / 6, whatever the generator does.

The owner publishes a commitment to the key (the SHA-256 of its 64 hexadecimal characters, time-stamped before the
release) and reveals the key only when the test is to be checked by others. What is released is the published
sample of every published prompt under the key's roles (`export` below), not the first seed's output: the keyed
manifest says which stored file that is.

Keyed seeds are a second use of a key: every seed of the dataset is derived from the key, so twins need no storage
and can be generated again later:
    seed(prompt, slot) = the first 62 bits of SHA-256(key_hex + ":" + prompt_id + ":" + str(slot)),
with slot 0 for the published sample and slot k for twin k. A dataset config asks for them with
`seeds: {key_file: KEY_FILE}` (twintest/data.py, seed_rule).

Command line:
    python -m twintest.keys new KEY_FILE                      draw a new key (refuses to overwrite a file)
    python -m twintest.keys commit KEY_FILE                   print the commitment (never the key)
    python -m twintest.keys assign --source data/S --out data/S_keyed --key-file KEY_FILE [--candidates-only]
                                   [--label LABEL]
    python -m twintest.keys verify --dataset data/S_keyed --key-file KEY_FILE
    python -m twintest.keys export --dataset data/S_keyed --out release/S     the samples to release
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import secrets
import shutil
import sys
from pathlib import Path

import numpy as np

KEY_PATTERN = re.compile(r"[0-9a-f]{64}\n?")
N_OUTPUTS = 8  # outputs per prompt: the published sample and twins 1-7
N_CANDIDATES = 6  # the published sample and twins 1-5
ROLE_OF = {0: "published", 1: "test", 2: "test", 3: "test", 4: "test", 5: "test", 6: "innocent", 7: "reference"}
SEED_BITS = 62


# --------------------------------------------------------------------------------------------------------------------
# The key
# --------------------------------------------------------------------------------------------------------------------
def new_key(path: Path) -> str:
    """Draw 256 random bits, write them as 64 hexadecimal characters and a newline, and return the commitment."""
    path = Path(path).expanduser()
    if path.exists():
        raise FileExistsError(f"{path} exists; a key is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(secrets.token_hex(32) + "\n")
    path.chmod(0o600)
    return key_commitment(path)


def read_key_hex(path: Path) -> str:
    """The 64 lowercase hexadecimal characters of a key file (one trailing newline is allowed)."""
    text = Path(path).expanduser().read_bytes().decode("ascii")
    if not KEY_PATTERN.fullmatch(text):
        raise ValueError(f"{path}: a key file holds exactly 64 lowercase hexadecimal characters")
    return text[:64]


def read_key(path: Path) -> bytes:
    """The 32 key bytes of a key file."""
    return bytes.fromhex(read_key_hex(path))


def key_commitment(path: Path) -> str:
    """SHA-256 of the key's 64 hexadecimal characters: publish (and time-stamp) this before the release."""
    return hashlib.sha256(read_key_hex(path).encode("ascii")).hexdigest()


# --------------------------------------------------------------------------------------------------------------------
# The rules
# --------------------------------------------------------------------------------------------------------------------
def role_permutation(key: bytes, dataset: str, prompt_id: str, n: int = N_OUTPUTS) -> list[int]:
    """perm[r] = the stored position of the output that takes role r (n = 8: all roles; n = 6: the candidates)."""
    h = hmac.new(key, f"{dataset}/{prompt_id}".encode(), hashlib.sha256).digest()
    return [int(x) for x in np.random.default_rng(int.from_bytes(h[:16], "big")).permutation(n)]


def keyed_seed(key_hex: str, prompt_id: str, slot: int) -> int:
    """The generator seed of output `slot` (0-7) of a prompt under keyed seeds, an integer below 2^62."""
    digest = hashlib.sha256(f"{key_hex}:{prompt_id}:{slot}".encode("ascii")).digest()
    return int.from_bytes(digest, "big") >> (256 - SEED_BITS)


# --------------------------------------------------------------------------------------------------------------------
# Keyed datasets
# --------------------------------------------------------------------------------------------------------------------
def _outputs(row: dict) -> list[dict]:
    """The stored outputs of one manifest row by position: 0 = the published entry, k = twin k (without k and role)."""
    twins = {int(t["k"]): t for t in row["twins"]}
    if sorted(twins) != list(range(1, N_OUTPUTS)):
        raise ValueError(f"prompt {row['id']}: expected twins 1-7, found {sorted(twins)}")
    return [dict(row["published"])] + [{f: v for f, v in twins[k].items() if f not in ("k", "role")}
                                       for k in range(1, N_OUTPUTS)]


def _into(source: str, path: str) -> str:
    """A file path of the source dataset, as seen from the keyed dataset's folder beside it."""
    return f"../{source}/{path}"


def keyed_row(row: dict, perm: list[int], source: str) -> dict:
    """One manifest row under the roles of `perm` (8 entries: all roles; 6 entries: the candidates only).

    Works for image rows (outputs are files: their paths then point into the source dataset, no file is copied) and
    for text rows (outputs are texts). Every other field of the row is kept.
    """
    n = len(perm)
    if n not in (N_CANDIDATES, N_OUTPUTS) or sorted(perm) != list(range(n)):
        raise ValueError(f"{perm} is not a permutation of 0-5 or 0-7")
    outputs = _outputs(row)
    position = list(perm) + list(range(n, N_OUTPUTS))  # with six entries, twins 6 and 7 keep their places
    files = "path" in outputs[0]
    if files:
        outputs = [{**o, "path": _into(source, o["path"])} for o in outputs]
    out = {}
    for field, value in row.items():
        if field == "source" and files:
            out[field] = _into(source, value)
        elif field == "published":
            out[field] = dict(outputs[position[0]])
        elif field == "twins":
            out[field] = [{"k": k, **outputs[position[k]], "role": ROLE_OF[k]} for k in range(1, N_OUTPUTS)]
        elif field != "origin":
            out[field] = value
    out["origin"] = {**row.get("origin", {}), "keyed_roles": {"source": source, "perm": list(perm)}}
    return out


def keyed_dataset(rows: list[dict], key: bytes, source: str, candidates_only: bool = False,
                  label: str | None = None) -> tuple[list, list]:
    """(manifest rows, roles table) of a dataset under a key; the roles table lists {"id", "perm"} per prompt.

    `source` is the folder name of the source dataset (the keyed manifest points into it); `label` is the S of the
    role rule (default: the source's folder name).
    """
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{source}: a prompt id appears twice")
    n = N_CANDIDATES if candidates_only else N_OUTPUTS
    table = [{"id": i, "perm": role_permutation(key, label or source, i, n)} for i in ids]
    return [keyed_row(r, t["perm"], source) for r, t in zip(rows, table, strict=True)], table


def _jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def _manifest_rows(dataset_dir: Path) -> list[dict]:
    body = (Path(dataset_dir) / "manifest.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in body.split("\n") if line.strip()]


def _files(source_dir: Path, key_file: Path, candidates_only: bool, label: str | None = None) -> dict[str, str]:
    """The content of every file of the keyed dataset, by file name."""
    source_dir = Path(source_dir)
    body = (source_dir / "manifest.jsonl").read_bytes()
    rows = [json.loads(line) for line in body.decode("utf-8").split("\n") if line.strip()]
    label = label or source_dir.name
    manifest, table = keyed_dataset(rows, read_key(key_file), source_dir.name, candidates_only, label)
    roles = _jsonl(table)
    n = N_CANDIDATES if candidates_only else N_OUTPUTS
    provenance = {
        "source": source_dir.name,
        "label": label,
        "source_manifest_sha256": hashlib.sha256(body).hexdigest(),
        "rule": f"h = HMAC-SHA256(key, 'S/i'), S = the label, i = the prompt id; perm = "
                f"numpy.random.default_rng(int.from_bytes(h[:16], 'big')).permutation({n}); role r takes the output "
                f"stored at position perm[r]" + ("; twins 6 and 7 keep their places" if candidates_only else ""),
        "key_commitment_sha256": key_commitment(key_file),
        "roles_jsonl_sha256": hashlib.sha256(roles.encode()).hexdigest(),
        "published_position_counts": [sum(t["perm"][0] == p for t in table) for p in range(n)],
        "n_prompts": len(rows),
        "numpy": np.__version__,
    }
    return {"manifest.jsonl": _jsonl(manifest), "roles.jsonl": roles,
            "provenance.json": json.dumps(provenance, indent=1) + "\n"}


def write_keyed_dataset(source_dir: Path, out_dir: Path, key_file: Path, candidates_only: bool = False,
                        label: str | None = None) -> dict:
    """Write the keyed dataset beside its source: manifest.jsonl, roles.jsonl and provenance.json.

    Nothing is generated or copied; for images the manifest points at the files of the source dataset. An existing
    folder is never overwritten. `label` is the S of the role rule (default: the source's folder name).
    """
    out_dir = Path(out_dir)
    if out_dir.resolve().parent != Path(source_dir).resolve().parent:
        raise ValueError("the keyed dataset must lie beside its source (its manifest points into ../<source>/)")
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; a keyed dataset is never overwritten")
    files = _files(source_dir, key_file, candidates_only, label)
    out_dir.mkdir(parents=True)
    for name, text in files.items():
        (out_dir / name).write_text(text)
    return json.loads(files["provenance.json"])


def verify_keyed_dataset(dataset_dir: Path, key_file: Path) -> list[str]:
    """Recompute a keyed dataset from its source and the key; returns the problems found (an empty list = it holds)."""
    dataset_dir = Path(dataset_dir)
    provenance = json.loads((dataset_dir / "provenance.json").read_text())
    table = [json.loads(line) for line in (dataset_dir / "roles.jsonl").read_text().split("\n") if line.strip()]
    candidates_only = len(table[0]["perm"]) == N_CANDIDATES
    files = _files(dataset_dir.parent / provenance["source"], key_file, candidates_only, provenance.get("label"))
    problems = []
    if json.loads(files["provenance.json"])["key_commitment_sha256"] != provenance["key_commitment_sha256"]:
        problems.append("the key is not the one this dataset was made with (commitment)")
    for name in ("roles.jsonl", "manifest.jsonl"):
        if (dataset_dir / name).read_text() != files[name]:
            problems.append(f"{name} differs from what the key and the source give")
    return problems


# --------------------------------------------------------------------------------------------------------------------
# What is released
# --------------------------------------------------------------------------------------------------------------------
def export_published(dataset_dir: Path, out_dir: Path) -> dict:
    """Write what the owner releases: the published sample of every published prompt (split A), and nothing else.

    out_dir/samples.jsonl lists the prompts with their published sample. Images are copied to out_dir/images/<id>.png
    (for editing, the source photos to out_dir/sources/<id>.png); text responses stand in samples.jsonl. No twin, no
    seed and no unpublished prompt is written. Works for a keyed dataset and for a dataset without a key (whose
    published sample is the first seed's output). An existing folder is never overwritten.
    """
    dataset_dir, out_dir = Path(dataset_dir), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; a release folder is never overwritten")
    rows = [row for row in _manifest_rows(dataset_dir) if row["split"] == "A"]
    out_dir.mkdir(parents=True)
    samples = []
    for row in rows:
        sample = {"id": row["id"], "task": row["task"]}
        sample |= {field: row[field] for field in ("prompt", "instruction") if field in row}
        if "path" in row["published"]:  # images: copy the published file (and the source photo of an edit)
            copies = {f"images/{row['id']}.png": row["published"]["path"]}
            if "source" in row:
                sample["source"] = f"sources/{row['id']}.png"
                copies[sample["source"]] = row["source"]
            sample["file"] = f"images/{row['id']}.png"
            for target, origin in copies.items():
                (out_dir / target).parent.mkdir(exist_ok=True)
                shutil.copyfile(dataset_dir / origin, out_dir / target)
        else:
            sample["response"] = row["published"]["text"]
        samples.append(sample)
    (out_dir / "samples.jsonl").write_text(_jsonl(samples))
    return {"n_published_prompts": len(samples), "n_prompts_not_released": len(_manifest_rows(dataset_dir)) - len(rows)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("new", "commit"):
        sub.add_parser(name).add_argument("key_file", type=Path)
    assign = sub.add_parser("assign")
    assign.add_argument("--source", type=Path, required=True)
    assign.add_argument("--out", type=Path, required=True)
    assign.add_argument("--key-file", type=Path, required=True)
    assign.add_argument("--candidates-only", action="store_true",
                        help="permute the six candidates only; twins 6 and 7 keep their places")
    assign.add_argument("--label", help="the S of the role rule (default: the name of the source folder)")
    verify = sub.add_parser("verify")
    verify.add_argument("--dataset", type=Path, required=True)
    verify.add_argument("--key-file", type=Path, required=True)
    export = sub.add_parser("export")
    export.add_argument("--dataset", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        return _run(args)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _run(args) -> int:
    if args.command == "new":
        print(f"wrote {args.key_file}; commitment (SHA-256 of the 64 characters): {new_key(args.key_file)}")
    elif args.command == "commit":
        print(key_commitment(args.key_file))
    elif args.command == "assign":
        record = write_keyed_dataset(args.source, args.out, args.key_file, args.candidates_only, args.label)
        print(f"wrote {args.out}: {record['n_prompts']} prompts; published position counts "
              f"{record['published_position_counts']}")
    elif args.command == "export":
        record = export_published(args.dataset, args.out)
        print(f"wrote {args.out}: the published samples of {record['n_published_prompts']} prompts")
    else:
        problems = verify_keyed_dataset(args.dataset, args.key_file)
        print("\n".join(problems) if problems else f"{args.dataset}: the roles are those the key gives")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
