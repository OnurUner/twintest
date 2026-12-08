"""Keyed publication: the role rule, keyed seeds and keyed datasets."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from twintest import data, keys

KEY = bytes(range(32))


def image_row(i: int) -> dict:
    return {"id": f"{i:04d}", "index": i, "split": "A" if i % 2 else "B", "task": "edit", "instruction": "Make it red.",
            "source": f"items/{i:04d}/source.png", "generator": {"name": "demo"},
            "published": {"path": f"items/{i:04d}/published.png", "seed": 100 + i},
            "twins": [{"k": k, "path": f"items/{i:04d}/twin_{k}.png", "seed": 1000 + 100 * i + k,
                       "role": keys.ROLE_OF[k]} for k in range(1, 8)],
            "origin": {"coco_id": i}}


def text_row(i: int) -> dict:
    return {"id": f"p{i}", "index": i, "split": "A", "task": "chat", "prompt": f"question {i}",
            "published": {"text": f"answer {i}.0", "n_tokens": 10},
            "twins": [{"k": k, "role": keys.ROLE_OF[k], "text": f"answer {i}.{k}", "n_tokens": 10 + k}
                      for k in range(1, 8)]}


class Rule(unittest.TestCase):
    def test_known_permutations(self):
        """The rule is fixed: HMAC-SHA256(key, "dataset/prompt") seeds numpy's permutation."""
        self.assertEqual(keys.role_permutation(KEY, "demo", "0000"), [7, 5, 3, 6, 0, 1, 4, 2])
        self.assertEqual(keys.role_permutation(KEY, "demo", "0001"), [2, 6, 4, 5, 0, 3, 7, 1])
        self.assertEqual(keys.role_permutation(KEY, "demo", "0000", 6), [3, 5, 0, 1, 4, 2])

    def test_roles_depend_on_key_dataset_and_prompt(self):
        """Another key, dataset or prompt gives another draw; the same inputs give the same one."""
        perms = {tuple(keys.role_permutation(KEY, "demo", f"{i:04d}")) for i in range(200)}
        self.assertGreater(len(perms), 190)
        other = bytes(range(1, 33))
        self.assertNotEqual([keys.role_permutation(KEY, "demo", f"{i}") for i in range(20)],
                            [keys.role_permutation(other, "demo", f"{i}") for i in range(20)])
        self.assertNotEqual([keys.role_permutation(KEY, "demo", f"{i}") for i in range(20)],
                            [keys.role_permutation(KEY, "demo2", f"{i}") for i in range(20)])

    def test_published_position_is_uniform(self):
        """Every stored position becomes the published sample about equally often."""
        counts = [0] * 8
        for i in range(4000):
            counts[keys.role_permutation(KEY, "demo", str(i))[0]] += 1
        self.assertGreater(min(counts), 400)
        self.assertLess(max(counts), 600)

    def test_keyed_seeds(self):
        """A keyed seed is the first 62 bits of SHA-256(key_hex:prompt:slot)."""
        self.assertEqual(keys.keyed_seed("00" * 32, "0000", 0), 498577327275482601)
        self.assertEqual(keys.keyed_seed("00" * 32, "0000", 7), 2409367957857930266)
        seeds = {keys.keyed_seed("ab" * 32, f"{i:04d}", s) for i in range(100) for s in range(8)}
        self.assertEqual(len(seeds), 800)
        self.assertTrue(all(0 <= s < 2 ** 62 for s in seeds))


class Rows(unittest.TestCase):
    def test_all_roles(self):
        """With eight entries, role r takes the stored output perm[r]; nothing is lost or duplicated."""
        row = image_row(3)
        perm = keys.role_permutation(KEY, "source", row["id"])
        new = keys.keyed_row(row, perm, "source")
        stored = [row["published"]] + [{"path": t["path"], "seed": t["seed"]} for t in row["twins"]]
        self.assertEqual(new["published"]["seed"], stored[perm[0]]["seed"])
        self.assertEqual([t["seed"] for t in new["twins"]], [stored[perm[k]]["seed"] for k in range(1, 8)])
        self.assertEqual([t["role"] for t in new["twins"]], ["test"] * 5 + ["innocent", "reference"])
        self.assertEqual(sorted([new["published"]["seed"]] + [t["seed"] for t in new["twins"]]),
                         sorted(s["seed"] for s in stored))
        self.assertTrue(new["published"]["path"].startswith("../source/items/0003/"))
        self.assertEqual(new["source"], "../source/items/0003/source.png")
        self.assertEqual(new["origin"]["keyed_roles"], {"source": "source", "perm": perm})
        self.assertEqual(new["origin"]["coco_id"], 3)

    def test_candidates_only(self):
        """With six entries the key permutes the candidates; twins 6 and 7 keep their samples."""
        row = image_row(5)
        perm = keys.role_permutation(KEY, "source", row["id"], 6)
        new = keys.keyed_row(row, perm, "source")
        self.assertEqual([t["seed"] for t in new["twins"][5:]], [t["seed"] for t in row["twins"][5:]])
        candidates = [row["published"]["seed"]] + [t["seed"] for t in row["twins"][:5]]
        self.assertEqual(sorted([new["published"]["seed"]] + [t["seed"] for t in new["twins"][:5]]), sorted(candidates))

    def test_text_rows(self):
        """Text outputs carry their text and token count to the new role."""
        row = text_row(1)
        perm = [7, 0, 1, 2, 3, 4, 5, 6]
        new = keys.keyed_row(row, perm, "source")
        self.assertEqual(new["published"], {"text": "answer 1.7", "n_tokens": 17})
        self.assertEqual(new["twins"][0], {"k": 1, "text": "answer 1.0", "n_tokens": 10, "role": "test"})
        self.assertEqual(new["prompt"], row["prompt"])

    def test_bad_permutation(self):
        """Anything but a permutation of the six candidates or of all eight outputs is refused."""
        for perm in ([0, 1, 2], [0, 0, 1, 2, 3, 4], list(range(7)), [1, 2, 3, 4, 5, 6]):
            with self.assertRaises(ValueError):
                keys.keyed_row(image_row(0), perm, "source")


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "manifest.jsonl").write_text("".join(json.dumps(image_row(i)) + "\n" for i in range(30)))
        self.key = self.root / "secret.key"
        self.commitment = keys.new_key(self.key)

    def tearDown(self):
        self.tmp.cleanup()

    def test_key_file(self):
        """A key is 64 hexadecimal characters; its commitment is the SHA-256 of those characters; no overwrite."""
        text = self.key.read_text()
        self.assertRegex(text, r"^[0-9a-f]{64}\n$")
        self.assertEqual(keys.key_commitment(self.key), self.commitment)
        self.assertEqual(len(keys.read_key(self.key)), 32)
        with self.assertRaises(FileExistsError):
            keys.new_key(self.key)
        bad = self.root / "bad.key"
        bad.write_text("not a key\n")
        with self.assertRaises(ValueError):
            keys.read_key(bad)

    def test_write_and_verify(self):
        """A keyed dataset can be recomputed from its source and the key; any other key or a changed role fails."""
        out = self.root / "source_keyed"
        record = keys.write_keyed_dataset(self.source, out, self.key)
        self.assertEqual(record["n_prompts"], 30)
        self.assertEqual(sum(record["published_position_counts"]), 30)
        self.assertEqual(record["key_commitment_sha256"], self.commitment)
        self.assertEqual(keys.verify_keyed_dataset(out, self.key), [])
        self.assertNotIn(self.key.read_text().strip(), (out / "provenance.json").read_text())
        other = self.root / "other.key"
        keys.new_key(other)
        self.assertTrue(keys.verify_keyed_dataset(out, other))
        roles = (out / "roles.jsonl").read_text().splitlines()
        first = json.loads(roles[0])
        first["perm"] = first["perm"][::-1]
        (out / "roles.jsonl").write_text("\n".join([json.dumps(first)] + roles[1:]) + "\n")
        self.assertTrue(keys.verify_keyed_dataset(out, self.key))
        with self.assertRaises(FileExistsError):
            keys.write_keyed_dataset(self.source, out, self.key)

    def test_candidates_only_dataset(self):
        """The command line writes a candidates-only keyed dataset and verifies it."""
        out = self.root / "source_candidates"
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(keys.main(["assign", "--source", str(self.source), "--out", str(out), "--key-file",
                                        str(self.key), "--candidates-only"]), 0)
            self.assertEqual(keys.main(["verify", "--dataset", str(out), "--key-file", str(self.key)]), 0)
            self.assertEqual(keys.main(["commit", str(self.key)]), 0)
        table = [json.loads(line) for line in (out / "roles.jsonl").read_text().splitlines()]
        self.assertTrue(all(len(t["perm"]) == 6 for t in table))
        self.assertIn(self.commitment, printed.getvalue())
        self.assertNotIn(self.key.read_text().strip(), printed.getvalue())


class Release(unittest.TestCase):
    """What the owner releases after keyed publication, the label of the role rule, and the command line's errors."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "source"
        rows = [image_row(i) for i in range(12)]
        for row in rows:  # every stored output is a file whose content names it
            folder = self.source / "items" / row["id"]
            folder.mkdir(parents=True)
            (folder / "source.png").write_bytes(f"source of {row['id']}".encode())
            (folder / "published.png").write_bytes(f"{row['id']} position 0".encode())
            for twin in row["twins"]:
                (folder / f"twin_{twin['k']}.png").write_bytes(f"{row['id']} position {twin['k']}".encode())
        (self.source / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.key = self.root / "secret.key"
        keys.new_key(self.key)

    def tearDown(self):
        self.tmp.cleanup()

    def test_export_writes_the_keyed_published_samples(self):
        """The release holds, for every published prompt, the file the key made the published sample: not the first
        seed's output, no twin, no seed, and nothing of the unpublished prompts."""
        keyed = self.root / "source_keyed"
        keys.write_keyed_dataset(self.source, keyed, self.key)
        record = keys.export_published(keyed, self.root / "release")
        table = {t["id"]: t["perm"] for t in map(json.loads, (keyed / "roles.jsonl").read_text().splitlines())}
        samples = [json.loads(line) for line in (self.root / "release" / "samples.jsonl").read_text().splitlines()]
        published_ids = [f"{i:04d}" for i in range(12) if i % 2]  # image_row puts odd prompts in split A
        self.assertEqual([s["id"] for s in samples], published_ids)
        self.assertEqual(record, {"n_published_prompts": 6, "n_prompts_not_released": 6})
        for s in samples:
            self.assertEqual(sorted(s), ["file", "id", "instruction", "source", "task"])
            content = (self.root / "release" / s["file"]).read_text()
            self.assertEqual(content, f"{s['id']} position {table[s['id']][0]}")
            self.assertEqual((self.root / "release" / s["source"]).read_text(), f"source of {s['id']}")
        self.assertTrue(any(table[i][0] != 0 for i in published_ids))  # the key moved some published samples
        files = sorted(p.name for p in (self.root / "release" / "images").iterdir())
        self.assertEqual(files, [f"{i}.png" for i in published_ids])
        with self.assertRaises(FileExistsError):
            keys.export_published(keyed, self.root / "release")

    def test_export_of_text(self):
        """Text responses are written into samples.jsonl."""
        folder = self.root / "text"
        folder.mkdir()
        (folder / "manifest.jsonl").write_text("".join(json.dumps(text_row(i)) + "\n" for i in range(3)))
        keyed = self.root / "text_keyed"
        keys.write_keyed_dataset(folder, keyed, self.key)
        keys.export_published(keyed, self.root / "text_release")
        rows = {r["id"]: r for r in map(json.loads, (keyed / "manifest.jsonl").read_text().splitlines())}
        for line in (self.root / "text_release" / "samples.jsonl").read_text().splitlines():
            sample = json.loads(line)
            self.assertEqual(sorted(sample), ["id", "prompt", "response", "task"])
            self.assertEqual(sample["response"], rows[sample["id"]]["published"]["text"])

    def test_label(self):
        """With a label the roles are those of role_permutation(key, label, id), whatever the folder is called; the
        label is recorded, so the dataset can be verified."""
        out = self.root / "source_labeled"
        record = keys.write_keyed_dataset(self.source, out, self.key, label="another name")
        self.assertEqual((record["source"], record["label"]), ("source", "another name"))
        table = [json.loads(line) for line in (out / "roles.jsonl").read_text().splitlines()]
        key = keys.read_key(self.key)
        self.assertEqual([t["perm"] for t in table],
                         [keys.role_permutation(key, "another name", t["id"]) for t in table])
        self.assertNotEqual([t["perm"] for t in table], [keys.role_permutation(key, "source", t["id"]) for t in table])
        self.assertEqual(keys.verify_keyed_dataset(out, self.key), [])
        plain = keys.write_keyed_dataset(self.source, self.root / "source_plain", self.key)
        self.assertEqual(plain["label"], "source")

    def test_command_line_errors(self):
        """A refusal is one line on the error stream and a non-zero exit, not a traceback."""
        printed = io.StringIO()
        with contextlib.redirect_stderr(printed), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(keys.main(["new", str(self.key)]), 2)
            self.assertEqual(keys.main(["commit", str(self.root / "missing.key")]), 2)
            self.assertEqual(keys.main(["assign", "--source", str(self.source), "--out", str(self.root / "k"),
                                        "--key-file", str(self.key)]), 0)
            self.assertEqual(keys.main(["export", "--dataset", str(self.root / "k"), "--out", str(self.root / "r")]), 0)
            self.assertEqual(keys.main(["export", "--dataset", str(self.root / "k"), "--out", str(self.root / "r")]), 2)
        self.assertEqual(len(printed.getvalue().splitlines()), 3)
        self.assertNotIn("Traceback", printed.getvalue())
        self.assertNotIn(self.key.read_text().strip(), printed.getvalue())


class Seeds(unittest.TestCase):
    """The seed rules of a dataset config: by index, keyed, and keyed twins for data that are already released."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.key = self.root / "seeds.key"
        self.key.write_text("00" * 32 + "\n")
        (self.root / "prompts").mkdir()
        rows = [{"index": j, "id": f"{j:04d}", "split": "A" if j < 3 else "B", "caption": f"a photo of object {j}",
                 "coco_id": 100 + j, "caption_id": 200 + j} for j in range(5)]
        (self.root / "prompts" / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.twins = {"test": [1, 2, 3, 4, 5], "innocent": [6], "reference": [7]}

    def tearDown(self):
        self.tmp.cleanup()

    def recipes(self, name: str, seeds: dict, twins: dict | None = None) -> list:
        return data.make_recipes(self.root / name, "t2i", self.root / "prompts", {"name": "demo"}, seeds,
                                 twins or self.twins)

    def test_seeds_by_index(self):
        """Without a key: published seed a + j and twin seed b + 100 j + k."""
        r = self.recipes("plain", {"published": 5000000, "twin": 6000000})[3]
        self.assertEqual(r.published_seed, 5000003)
        self.assertEqual([t.seed for t in r.twins], [6000300 + k for k in range(1, 8)])

    def test_keyed_seeds(self):
        """With a key file every seed comes from the key: slot 0 is the published sample, slot k is twin k."""
        r = self.recipes("keyed", {"key_file": str(self.key)})[0]
        self.assertEqual(r.published_seed, 498577327275482601)
        self.assertEqual(r.twins[-1].seed, 2409367957857930266)
        self.assertEqual([t.seed for t in r.twins], [keys.keyed_seed("00" * 32, "0000", k) for k in range(1, 8)])
        manifest = (self.root / "keyed" / "manifest.jsonl").read_text()
        self.assertNotIn("00" * 32, manifest)

    def test_twins_after_release(self):
        """Released data keep their seeds; only the twins' seeds come from the key (any twin numbers)."""
        r = self.recipes("later", {"published": 5000000, "key_file": str(self.key)}, {"test": [11, 12, 13, 14, 15]})[2]
        self.assertEqual(r.published_seed, 5000002)
        self.assertEqual([t.k for t in r.twins], [11, 12, 13, 14, 15])
        self.assertEqual([t.seed for t in r.twins], [keys.keyed_seed("00" * 32, "0002", k) for k in range(11, 16)])

    def test_rule_in_words(self):
        """The record of a keyed dataset names the rule and the key's commitment, never the key."""
        text = json.dumps(data.seed_rule_text({"key_file": str(self.key)}))
        self.assertIn(keys.key_commitment(self.key), text)
        self.assertNotIn("00" * 32, text)
        self.assertEqual(data.seed_rule_text({"published": 1, "twin": 2}),
                         {"published": "1 + j", "twin": "2 + 100 j + k"})

    def test_shared_seeds_are_refused(self):
        """Two samples never share a generator seed."""
        with self.assertRaises(ValueError):
            self.recipes("clash", {"published": 301, "twin": 0})

    def test_first_published_prompts(self):
        """A dataset may use the first n published prompts of its prompt source; it keeps every unpublished one and
        every prompt keeps its index, so its seeds do not depend on n."""
        seeds = {"published": 5000000, "twin": 6000000}
        full = self.recipes("full", seeds)
        part = data.make_recipes(self.root / "part", "t2i", self.root / "prompts", {"name": "demo"}, seeds, self.twins,
                                 published=2)
        self.assertEqual([r.id for r in part], ["0000", "0001", "0003", "0004"])
        self.assertEqual([r.split for r in part], ["A", "A", "B", "B"])
        by_id = {r.id: r for r in full}
        for r in part:
            self.assertEqual((r.published_seed, [t.seed for t in r.twins]),
                             (by_id[r.id].published_seed, [t.seed for t in by_id[r.id].twins]))
        with self.assertRaises(ValueError):
            data.make_recipes(self.root / "many", "t2i", self.root / "prompts", {"name": "demo"}, seeds, self.twins,
                              published=4)


if __name__ == "__main__":
    unittest.main()
