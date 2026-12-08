"""The registration record: the released keys match their commitments and the proofs stamp the registered digests."""

import contextlib
import importlib.util
import io
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "preregistration"


def load_verify():
    spec = importlib.util.spec_from_file_location("verify", FOLDER / "verify.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Registration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.verify = load_verify()
        cls.record = json.loads((FOLDER / "registered.json").read_text())

    def test_record(self):
        """Sixteen registered studies, each with a proof file; fifteen keys, each with a key file."""
        self.assertEqual([s["row"] for s in self.record["studies"]], list(range(1, 17)))
        self.assertEqual(len(self.record["keys"]), 15)
        files = {p.relative_to(FOLDER).as_posix() for p in FOLDER.rglob("*") if p.suffix in (".ots", ".key")}
        self.assertEqual(files, {s["proof"] for s in self.record["studies"]} | {k["file"] for k in self.record["keys"]})
        for study in self.record["studies"]:
            self.assertRegex(study["text_sha256"], r"^[0-9a-f]{64}$")
            self.assertLess(study["text_frozen"], study["block_time"])  # same time zone, so the strings compare

    def test_offline_check_passes(self):
        """verify.py finds every key and every proof in order."""
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(self.verify.main([]), 0)
        self.assertIn("15 keys match their commitments", printed.getvalue())
        self.assertIn("16 proofs", printed.getvalue())

    def test_proofs_lead_to_their_blocks(self):
        """Each proof stamps the registered list digest and holds an attestation by the registered Bitcoin block."""
        for study in self.record["studies"]:
            digest, blocks = self.verify.read_proof(FOLDER / study["proof"])
            self.assertEqual(digest, study["list_sha256"])
            self.assertIn(study["block"], dict(blocks))
            self.assertEqual(study["block"], blocks[0][0])  # the earliest block that attests the list

    def test_a_changed_key_or_digest_is_found(self):
        """A key with another commitment and a proof of another digest are reported."""
        record = json.loads(json.dumps(self.record))
        record["keys"][0]["commitment_sha256"] = "0" * 64
        self.assertEqual(len(self.verify.check_keys(record)), 1)
        record["studies"][3]["list_sha256"] = "0" * 64
        record["studies"][5]["block"] = 1
        self.assertEqual(len(self.verify.check_proofs(record, online=False, explorer="")), 2)

    def test_no_key_is_printed(self):
        """The record and the README hold commitments, never a key."""
        text = (FOLDER / "registered.json").read_text() + (FOLDER / "README.md").read_text()
        for key in self.record["keys"]:
            self.assertNotIn((FOLDER / key["file"]).read_text()[:64], text)


if __name__ == "__main__":
    unittest.main()
