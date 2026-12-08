"""Check the registration record of the paper: the released keys against their commitments and the time-stamp proofs
against the registered hashes and, with --online, against the Bitcoin block chain.

    python preregistration/verify.py             keys and proofs, offline
    python preregistration/verify.py --online    also compare every proof with its Bitcoin block header

What is checked (registered.json lists every value):

  keys     each key file holds 64 hexadecimal characters, and its SHA-256 is the registered commitment. A role key
           is committed by the SHA-256 of its 64 characters, a seed key by the SHA-256 of the characters and a
           newline.
  proofs   each OpenTimestamps proof stamps the registered list digest, and its operations lead from that digest to
           the Merkle root of a Bitcoin block at the registered height. With --online the Merkle root and the time
           of that block are read from a public block explorer and compared.

The proofs are read with the few lines below, so nothing has to be installed; `ots verify -d <list digest> <proof>`
of the OpenTimestamps client gives the same answer from a Bitcoin node.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
BITCOIN = bytes.fromhex("0588960d73d71901")  # tag of an attestation by a Bitcoin block header
HASHES = {0x02: "sha1", 0x03: "ripemd160", 0x08: "sha256"}
EXPLORER = "https://blockstream.info/api"


# --------------------------------------------------------------------------------------------------------------------
# Reading an OpenTimestamps proof
# --------------------------------------------------------------------------------------------------------------------
class Reader:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ValueError("the proof ends early")
        self.pos += n
        return self.data[self.pos - n:self.pos]

    def varuint(self) -> int:
        value, shift = 0, 0
        while True:
            byte = self.take(1)[0]
            value |= (byte & 0x7F) << shift
            if not byte & 0x80:
                return value
            shift += 7

    def varbytes(self) -> bytes:
        return self.take(self.varuint())


def attestations(reader: Reader, message: bytes) -> list[tuple[int, bytes]]:
    """Walk the proof tree from `message`; returns (block height, committed value) of every Bitcoin attestation."""
    found = []

    def branch(tag: int) -> None:
        if tag == 0x00:  # an attestation: 8 tag bytes, then its payload
            kind, payload = reader.take(8), Reader(reader.varbytes())
            if kind == BITCOIN:
                found.append((payload.varuint(), message))
        elif tag == 0xF0:  # append
            found.extend(attestations(reader, message + reader.varbytes()))
        elif tag == 0xF1:  # prepend
            found.extend(attestations(reader, reader.varbytes() + message))
        elif tag in HASHES:
            found.extend(attestations(reader, hashlib.new(HASHES[tag], message).digest()))
        else:
            raise ValueError(f"unknown operation 0x{tag:02x} in the proof")

    tag = reader.take(1)[0]
    while tag == 0xFF:  # one more branch follows this one
        branch(reader.take(1)[0])
        tag = reader.take(1)[0]
    branch(tag)
    return found


def read_proof(path: Path) -> tuple[str, list[tuple[int, str]]]:
    """(the stamped SHA-256 digest, [(Bitcoin block height, Merkle root the proof commits to), ...])."""
    reader = Reader(path.read_bytes())
    if reader.take(len(MAGIC)) != MAGIC or reader.varuint() != 1 or reader.take(1)[0] != 0x08:
        raise ValueError(f"{path.name} is not an OpenTimestamps proof of a SHA-256 digest")
    digest = reader.take(32)
    blocks = sorted((height, root[::-1].hex()) for height, root in attestations(reader, digest))
    return digest.hex(), blocks


# --------------------------------------------------------------------------------------------------------------------
# The checks
# --------------------------------------------------------------------------------------------------------------------
def check_keys(record: dict) -> list[str]:
    problems = []
    for key in record["keys"]:
        text = (HERE / key["file"]).read_bytes().decode("ascii")
        if not re.fullmatch(r"[0-9a-f]{64}\n?", text):
            problems.append(f"{key['file']}: not 64 hexadecimal characters")
            continue
        committed = text[:64] + ("\n" if key["commitment_of"] == "characters and newline" else "")
        if hashlib.sha256(committed.encode()).hexdigest() != key["commitment_sha256"]:
            problems.append(f"{key['file']}: its SHA-256 is not the registered commitment")
    return problems


def block_header(height: int, explorer: str) -> dict:
    def get(url: str) -> str:
        request = urllib.request.Request(url, headers={"User-Agent": "twintest-verify"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read().decode()

    return json.loads(get(f"{explorer}/block/{get(f'{explorer}/block-height/{height}').strip()}"))


def check_proofs(record: dict, online: bool, explorer: str) -> list[str]:
    problems = []
    for study in record["studies"]:
        name = study["proof"]
        try:
            digest, blocks = read_proof(HERE / name)
        except ValueError as error:
            problems.append(f"{name}: {error}")
            continue
        if digest != study["list_sha256"]:
            problems.append(f"{name}: stamps another digest than the registered one")
        roots = dict(blocks)
        if study["block"] not in roots:
            problems.append(f"{name}: no attestation by Bitcoin block {study['block']}")
            continue
        if online:
            header = block_header(study["block"], explorer)
            mined = datetime.fromtimestamp(header["timestamp"], timezone(timedelta(hours=3)))
            if header["merkle_root"] != roots[study["block"]]:
                problems.append(f"{name}: block {study['block']} has another Merkle root than the proof commits to")
            if mined.strftime("%Y-%m-%dT%H:%M%z") != study["block_time"]:
                problems.append(f"{name}: block {study['block']} was mined at {mined:%Y-%m-%d %H:%M} (UTC+3), "
                                f"registered {study['block_time']}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the released keys and the time-stamp proofs.")
    parser.add_argument("--online", action="store_true", help="compare the proofs with Bitcoin block headers")
    parser.add_argument("--explorer", default=EXPLORER, help="an Esplora block explorer (default: %(default)s)")
    args = parser.parse_args(argv)
    record = json.loads((HERE / "registered.json").read_text())
    problems = check_keys(record) + check_proofs(record, args.online, args.explorer)
    for line in problems:
        print("FAILED", line)
    if problems:
        return 1
    print(f"{len(record['keys'])} keys match their commitments")
    print(f"{len(record['studies'])} proofs stamp the registered digests and lead to their Bitcoin blocks"
          + (" (Merkle roots and block times confirmed online)" if args.online else " (run with --online to "
             "compare with the block headers)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
