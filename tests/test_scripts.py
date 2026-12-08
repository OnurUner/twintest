"""Tests of the data preparation scripts (scripts/prepare_*.py): their selection, templating and sampling rules on
tiny inputs built here. CPU only; no network, no downloaded file."""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


coco = load("prepare_coco_prompts")
text = load("prepare_text_prompts")
other = load("prepare_other_data")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# --------------------------------------------------------------------------------------------------------------------
# prepare_coco_prompts.py
# --------------------------------------------------------------------------------------------------------------------
class TestInstructions(unittest.TestCase):
    def test_known_instructions(self):
        """Instructions of the paper's prompts (pool position, type, object, super-category)."""
        cases = [((0, "recolor", "bowl", "kitchen"), ("Change the color of the bowl to turquoise.", "turquoise")),
                 ((297, "scene", "car", "vehicle"), ("Make it at sunset.", "at sunset")),
                 ((627, "style", "zebra", "animal"),
                  ("Make the image look like a stained glass window.", "stained glass window"))]
        for args, want in cases:
            self.assertEqual(coco.make_instruction(*args, coco.INSTRUCTION_SEED), want)

    def test_templates(self):
        self.assertEqual(coco.make_instruction(5, "remove", "cat", "animal", 1), ("Remove the cat.", ""))
        text_, word = coco.make_instruction(5, "add", "dog", "animal", 1)
        self.assertIn(word, coco.ADD_THINGS)
        self.assertEqual(text_, f"Add {'an' if word[0] in 'aeiou' else 'a'} {word} next to the dog.")
        text_, word = coco.make_instruction(5, "replace", "car", "vehicle", 1)
        self.assertIn(word, coco.REPLACEMENTS["vehicle"])
        self.assertTrue(text_.startswith("Replace the car with "))
        with self.assertRaises(ValueError):
            coco.make_instruction(5, "rotate", "car", "vehicle", 1)

    def test_word_never_names_the_object(self):
        for key in range(200):
            _, word = coco.make_instruction(key, "replace", "car", "vehicle", 7)
            self.assertNotEqual(word, "car")
            _, word = coco.make_instruction(key, "add", "teddy bear", "indoor", 7)
            self.assertNotIn("bear", word)

    def test_same_key_same_word(self):
        self.assertEqual(coco.make_instruction(9, "style", "cup", "kitchen", 3),
                         coco.make_instruction(9, "style", "cup", "kitchen", 3))

    def test_object_name(self):
        self.assertEqual(coco.object_name("dining table"), "table")
        self.assertEqual(coco.object_name("zebra"), "zebra")

    def test_edit_types_balanced_and_seeded(self):
        types = coco.edit_types(2000)
        self.assertEqual(collections.Counter(types),
                         {"recolor": 334, "add": 334, "remove": 333, "replace": 333, "style": 333, "scene": 333})
        self.assertEqual(types, coco.edit_types(2000))
        self.assertNotEqual(types, coco.edit_types(2000, seed=1))


class TestPhotoRule(unittest.TestCase):
    NAMES = {1: "person", 2: "dog", 3: "cat"}

    def ann(self, aid, cat, crowd=0):
        return {"id": aid, "category_id": cat, "iscrowd": crowd}

    def test_crop_box(self):
        self.assertEqual(coco.crop_box(640, 480), (80, 0, 480))
        self.assertEqual(coco.crop_box(300, 500), (0, 100, 300))

    def test_largest_unique_non_person(self):
        fr = [(self.ann(1, 1), 0.6), (self.ann(2, 2), 0.2), (self.ann(3, 3), 0.1)]
        self.assertEqual(coco.pick_object(fr, self.NAMES)[0]["id"], 2)

    def test_second_instance_excludes_category(self):
        fr = [(self.ann(1, 2), 0.3), (self.ann(2, 2), 0.01), (self.ann(3, 3), 0.06)]
        self.assertEqual(coco.pick_object(fr, self.NAMES)[0]["id"], 3)

    def test_tiny_instance_ignored_crowd_counted(self):
        fr = [(self.ann(1, 2), 0.3), (self.ann(2, 2), 0.004)]
        self.assertEqual(coco.pick_object(fr, self.NAMES)[0]["id"], 1)
        fr = [(self.ann(1, 2), 0.3), (self.ann(2, 2, crowd=1), 0.001)]
        self.assertIsNone(coco.pick_object(fr, self.NAMES))

    def test_small_object_and_tie(self):
        self.assertIsNone(coco.pick_object([(self.ann(1, 2), 0.049)], self.NAMES))
        fr = [(self.ann(7, 2), 0.2), (self.ann(4, 3), 0.2)]
        self.assertEqual(coco.pick_object(fr, self.NAMES)[0]["id"], 4)

    def test_walk_order(self):
        order = coco.walk_order([5, 3, 9, 1], {9}, 11, 0)
        self.assertEqual(sorted(order), [1, 3, 5])
        self.assertEqual(order, [[1, 3, 5][int(p)] for p in np.random.default_rng([11, 0]).permutation(3)])

    def test_select_cap_and_top_up(self):
        class FakeCoco:
            def __init__(self, ids):
                self.imgs = {i: {"id": i, "file_name": f"{i}.jpg", "license": 1} for i in ids}

            def getCatIds(self):
                return [2, 3]

            def loadCats(self, ids):
                return [{"id": 2, "name": "dog", "supercategory": "animal"},
                        {"id": 3, "name": "cat", "supercategory": "animal"}][: len(ids)]

        splits = {"val2017": FakeCoco(range(1, 7)), "train2017": FakeCoco(range(100, 110))}

        def find(c, names, img):  # every photo passes; odd ids show a dog, even ids a cat; id 4 fails
            if img["id"] == 4:
                return None
            return {"id": img["id"], "category_id": 2 if img["id"] % 2 else 3}, 0.5

        chosen, stats = coco.select(splits.__getitem__, {6}, n=6, max_per_category=3, find_object=find)
        self.assertEqual(len(chosen), 6)
        self.assertEqual(collections.Counter(c["category"] for c in chosen), {"dog": 3, "cat": 3})
        self.assertEqual(stats["per_split"]["val2017"]["photos_in_split_not_excluded"], 5)
        self.assertEqual(stats["per_split"]["val2017"]["kept"], 4)
        self.assertEqual({c["coco_split"] for c in chosen[4:]}, {"train2017"})
        with self.assertRaises(RuntimeError):
            coco.select(splits.__getitem__, set(), n=50, find_object=find)

    def test_read_exclude(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ids.txt"
            p.write_text("# comment\n12\n\n7  # trailing\n")
            self.assertEqual(coco.read_exclude(p), {12, 7})
        self.assertEqual(coco.read_exclude(None), set())

    def test_default_exclude_file(self):
        self.assertEqual(len(coco.read_exclude(coco.DEFAULT_EXCLUDE)), 600)


class TestCaptionsAndSplit(unittest.TestCase):
    def test_choose_caption(self):
        anns = [{"id": 30, "caption": "c"}, {"id": 10, "caption": " A  dog\n runs. "}, {"id": 20, "caption": "b"}]
        k = int(np.random.default_rng([coco.CAPTION_SEED, 42]).integers(3))
        caption, cid = coco.choose_caption(anns, 42)
        want = sorted(anns, key=lambda a: a["id"])[k]
        self.assertEqual(cid, want["id"])
        self.assertEqual(caption, " ".join(want["caption"].split()))
        self.assertEqual(coco.normalize(" A  dog\n runs. "), "A dog runs.")

    def pool(self, n=60):
        types = coco.edit_types(n)
        return [{"id": f"{i:04d}", "index": i, "coco_id": 1000 + i, "edit_type": types[i], "caption": f"c{i}"}
                for i in range(n)]

    def test_blocks_and_split(self):
        pool = self.pool()
        rows = coco.recipe_rows(pool, coco.split_order(pool, 36, 12, 6001), 36)
        coco.check_blocks(rows)
        self.assertEqual([r["split"] for r in rows], ["A"] * 36 + ["B"] * 12)
        self.assertEqual(list(rows[0])[:5], ["id", "index", "split", "pool_id", "pool_index"])
        self.assertEqual(list(rows[0])[-1], "source")
        self.assertEqual(rows[5]["source"], "items/0005/source.png")
        self.assertEqual({r["coco_id"] for r in rows[:36]} & {r["coco_id"] for r in rows[36:]}, set())

    def test_published_prefix_is_nested(self):
        """The first n published prompts do not depend on how many are drawn."""
        pool = self.pool()
        small, large = coco.split_order(pool, 12, 6, 6001), coco.split_order(pool, 36, 6, 6001)
        self.assertEqual(small[:12], large[:12])

    def test_multiples_of_six_and_pool_size(self):
        pool = self.pool()
        with self.assertRaises(ValueError):
            coco.split_order(pool, 10, 6, 1)
        with self.assertRaises(ValueError):
            coco.split_order(pool, 60, 6, 1)


# --------------------------------------------------------------------------------------------------------------------
# prepare_text_prompts.py
# --------------------------------------------------------------------------------------------------------------------
def message(mid, text, **kw):
    row = {"message_id": mid, "parent_id": None, "text": text, "role": "prompter", "lang": "en",
           "review_result": True, "deleted": False, "synthetic": False}
    row.update(kw)
    return row


class TestTextPrompts(unittest.TestCase):
    def test_oasst1_candidates(self):
        ok = "How do I bake sourdough bread?"
        rows = [message("a", ok), message("b", ok + " ", parent_id="x"), message("c", ok, role="assistant"),
                message("d", "Wie backe ich Brot zu Hause?", lang="de"), message("e", ok + "!", deleted=True),
                message("f", ok + "?", review_result=None), message("g", ok + "??", synthetic=True),
                message("h", "too short"), message("i", "x" * 2001), message("j", ok),
                message("k", "how do I  bake SOURDOUGH bread?"), message("l", "x" * 2000)]
        self.assertEqual([r["message_id"] for r in text.oasst1_candidates(rows)], ["a", "l"])

    def test_gsm8k_answer(self):
        self.assertEqual(text.gsm8k_answer("He pays 3 * 400 = 1,200.\n#### 1,200"), "1200")

    def test_norm(self):
        self.assertEqual(text.norm("  Hello\n  World "), "hello world")

    def excluded(self, rows, source="oasst1"):
        return [text.excluded_texts("mix", rows, source)]

    def test_select_oasst1_inside_any_text(self):
        cands = [message(f"m{i}", f"Question number {i} about cooking pasta?") for i in range(8)]
        order = text.candidate_order(8)
        hidden = cands[int(order[2])]["text"]
        mix = [{"prompt": "unrelated", "response": f"Some answer. {hidden.upper()} More."}]
        rows, dropped = text.select("oasst1", cands, 1, 4, self.excluded(mix), "inside", "oa")
        self.assertEqual([d["position"] for d in dropped], [2])
        self.assertEqual(dropped[0]["message_id"], cands[int(order[2])]["message_id"])
        self.assertEqual([r["origin"]["position"] for r in rows], [1, 3, 4, 5])
        self.assertEqual([r["id"] for r in rows], ["oa0000", "oa0001", "oa0002", "oa0003"])
        self.assertEqual(rows[0]["prompt"], cands[int(order[1])]["text"])
        self.assertEqual(set(rows[0]["origin"]), {"dataset", "revision", "message_id", "position"})

    def test_match_never_crosses_texts(self):
        cands = [message("m0", "first half second half")]
        mix = [{"prompt": "x first half", "response": "second half y"}]
        rows, dropped = text.select("oasst1", cands, 0, 1, self.excluded(mix), "inside", "oa")
        self.assertEqual((len(rows), dropped), (1, []))

    def test_equal_mode(self):
        cands = [message("m0", "Tell me a story about a fox."), message("m1", "Tell me a story about a fox. Please"),
                 message("m2", "Write a poem about the sea.")]
        mix = [{"prompt": "tell me a story   about a fox."}]
        rows, dropped = text.select("oasst1", cands, 0, 2, self.excluded(mix), "equal", "oa")
        self.assertEqual({r["origin"]["message_id"] for r in rows}, {"m1", "m2"})
        self.assertEqual([(d["message_id"], d["why"]) for d in dropped], [("m0", "equal to an excluded prompt")])

    def test_select_gsm8k(self):
        cands = [{"question": f" Sam has {i} apples. How many? ", "answer": f"... #### {i},000"} for i in range(6)]
        cands.append(dict(cands[0]))  # row 6 repeats the question of row 0
        ex = [{"prompt": "x", "origin": {"dataset": "openai/gsm8k", "row": 3}}]
        rows, dropped = text.select("gsm8k", cands, 0, 5, self.excluded(ex, "gsm8k"), "inside", "gs")
        self.assertEqual(len(rows), 5)
        self.assertEqual(sorted(d["why"] for d in dropped),
                         ["repeats a kept prompt", "same GSM8K row as an excluded row"])
        self.assertEqual([d["row"] for d in dropped if d["why"].startswith("same")], [3])
        self.assertEqual(len({r["prompt"] for r in rows}), 5)
        first = rows[0]
        q = cands[first["origin"]["row"]]["question"].strip()
        self.assertEqual(first["prompt"], q + text.MATH_SUFFIX)
        self.assertEqual(first["answer"], cands[first["origin"]["row"]]["answer"].split("#### ")[1].replace(",", ""))
        all_rows, all_dropped = text.select("gsm8k", cands, 0, 6, [], "inside", "gs")
        self.assertEqual([d["why"] for d in all_dropped], ["repeats a kept prompt"])

    def test_gsm8k_searches_prompts_only(self):
        cands = [{"question": "What is two plus two?", "answer": "#### 4"}]
        ex = self.excluded([{"prompt": "hi", "response": "what is two plus two? It is four."}], "gsm8k")
        rows, _ = text.select("gsm8k", cands, 0, 1, ex, "inside", "gs")
        self.assertEqual(len(rows), 1)

    def test_too_few(self):
        with self.assertRaises(SystemExit):
            text.select("oasst1", [message("m0", "A question that is long enough?")], 0, 2, [], "inside", "oa")

    def test_last_position_and_folder_rows(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "set"
            write_jsonl(folder / "manifest.jsonl", [{"prompt": "a", "origin": {"position": 3}},
                                                    {"prompt": "b", "origin": {"position": 9}}])
            write_jsonl(folder / "prompts.jsonl", [{"prompt": "c"}])
            self.assertEqual(text.last_position(folder), 9)
            self.assertEqual([r["prompt"] for r in text.folder_rows(folder)], ["a", "b", "c"])


# --------------------------------------------------------------------------------------------------------------------
# prepare_other_data.py
# --------------------------------------------------------------------------------------------------------------------
class TestOtherShared(unittest.TestCase):
    def test_plain_ascii_and_share(self):
        self.assertTrue(other.plain_ascii("a red car", 5, 300))
        self.assertFalse(other.plain_ascii("a red\ncar", 5, 300))
        self.assertFalse(other.plain_ascii("café au lait", 5, 300))
        self.assertFalse(other.plain_ascii("abc", 5, 300))
        self.assertAlmostEqual(other.ascii_share("abéd"), 0.75)

    def test_row_hash(self):
        want = int(hashlib.sha256(b"20261012:image/8483.png").hexdigest(), 16)
        self.assertEqual(other.row_hash(20261012, "image/8483.png"), want)

    def test_offer_keeps_smallest(self):
        heap = []
        for h in [5, 1, 9, 3, 7]:
            other.offer(heap, 3, h, f"k{h}", {})
        self.assertEqual(sorted(-e[0] for e in heap), [1, 3, 5])

    def test_first_of_permutation(self):
        self.assertEqual(other.first_of_permutation(10, 3, 4),
                         [int(i) for i in np.random.default_rng(3).permutation(10)[:4]])
        with self.assertRaises(SystemExit):
            other.first_of_permutation(3, 1, 4)

    def test_excluded_prompts(self):
        with tempfile.TemporaryDirectory() as d:
            write_jsonl(Path(d) / "a" / "manifest.jsonl", [{"prompt": "Two  plus two?" + other.MATH_SUFFIX},
                                                           {"caption": "A Dog."}])
            got = other.excluded_prompts([Path(d) / "a"])
        self.assertIn("two plus two?", got)
        self.assertIn(other.norm("Two plus two?" + other.MATH_SUFFIX), got)
        self.assertIn("a dog.", got)

    def test_center_crop_512(self):
        from PIL import Image

        buf = io.BytesIO()
        Image.new("L", (300, 200), 128).save(buf, format="PNG")
        out = other.center_crop_512(buf.getvalue())
        self.assertEqual(out["size"], [300, 200])
        with Image.open(io.BytesIO(out["jpeg"])) as im:
            self.assertEqual((im.format, im.size, im.mode), ("JPEG", (512, 512), "RGB"))
        image, size = other.resize_512(Image.new("RGB", (500, 500)))
        self.assertEqual((image.size, size), ((512, 512), [500, 500]))


class TestArchives(unittest.TestCase):
    def test_part_files(self):
        self.assertEqual(other.part_files(other.ARCHIVES["sharegpt4o"], 2),
                         ["text_to_image_part_0.tar", "text_to_image_part_1.tar"])
        self.assertEqual(other.part_files(other.ARCHIVES["gptimage_edit"], 2),
                         ["gpt-edit/ultraedit.tar.gz.part001", "gpt-edit/ultraedit.tar.gz.part002"])

    def test_archive_items_sorted_by_hash(self):
        src = other.ARCHIVES["gptimage_edit"]
        heap = []
        for key in ("change/output/1.png", "change/output/2.png", "change/output/3.png"):
            kept = {"meta": {"metadata_index": 0, "key": key, "instruction": f"edit {key}", "edit_type": "change"},
                    "file": "f", "member": {"source": "s", "target": "t"},
                    "target": {"size": [4, 4], "jpeg": b"T"}, "source": {"size": [5, 5], "jpeg": b"S"}}
            other.offer(heap, 3, other.row_hash(other.HASH_SEED, key), key, kept)
        items, images = other.archive_items(heap, 2000, src, {"change/output/2.png": 77})
        hashes = [int(i["provenance"]["sample_hash"], 16) for i in items]
        self.assertEqual(hashes, sorted(hashes))
        self.assertEqual([i["id"] for i in items], ["002000", "002001", "002002"])
        self.assertEqual(list(items[0]), ["id", "index", "task", "instruction", "target", "source", "provenance"])
        self.assertEqual(images[0], {"target.jpg": b"T", "source.jpg": b"S"})
        ids = {i["provenance"]["sample_key"]: i["provenance"]["metadata_id"] for i in items}
        self.assertEqual(ids["change/output/2.png"], 77)
        self.assertIsNone(ids["change/output/1.png"])

    def test_parse_archive_metadata(self):
        data = json.dumps([{"id": 5, "output": "output/1.png"}, {"x": 1}]).encode()
        self.assertEqual(other.parse_archive_metadata("ultraedit/change/metadata/a.json", data),
                         {"change/output/1.png": 5})
        self.assertEqual(other.parse_archive_metadata("ultraedit/change/metadata/a.json", b"not json"), {})


class TestImageSelections(unittest.TestCase):
    def meta(self, name, prompt, size=(512, 512), digest=None, seed=1):
        return name, {"p": prompt, "se": seed, "c": 7.0, "st": 50, "sa": "k_lms"}, size, digest or name

    def test_diffusiondb_keep(self):
        rows = [self.meta("a", " a castle on a hill "), self.meta("b", "a castle", size=None),
                self.meta("c", "a castle at night", size=(512, 768)), self.meta("d", "short"),
                self.meta("e", "a\tcastle with a tab"), self.meta("f", "A Photo of a Dog"),
                self.meta("g", "another castle", digest="a"), self.meta("h", "a castle on a hill"),
                self.meta("i", "a castle on a hill", seed=2)]
        kept, counts = other.diffusiondb_keep(rows, {"a photo of a dog"})
        self.assertEqual([k["member"] for k in kept], ["a", "i"])
        self.assertEqual(kept[0]["prompt"], "a castle on a hill")
        for reason in ("image missing", "not 512 x 512", "prompt of an excluded folder", "duplicate image",
                       "duplicate generation record"):
            self.assertEqual(counts[reason], 1, reason)
        self.assertEqual(counts["prompt not printable ASCII of 10-500 characters"], 2)  # "short" and the tab

    def test_magicbrush_keep(self):
        self.assertEqual(other.magicbrush_keep([" make it red ", None, "ok", "make it\nblue"]),
                         [(0, "make it red")])


def conv(prompt, reply, more=0):
    msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]
    return msgs + [{"role": "user", "content": "more"}, {"role": "assistant", "content": "x" * 30}] * more


class TestTextOther(unittest.TestCase):
    P, R = "What is the capital of France?", "The capital of France is Paris."

    def test_single_reply(self):
        self.assertEqual(other.single_reply(conv(self.P, self.R), "tulu3"), (self.P, self.R))
        self.assertIsNone(other.single_reply(conv(self.P, self.R, more=1), "tulu3"))
        self.assertEqual(other.single_reply(conv(self.P, self.R, more=2), "smoltalk"), (self.P, self.R))
        self.assertIsNone(other.single_reply(conv(self.P, self.R)[::-1], "tulu3"))
        self.assertIsNone(other.single_reply(conv("other prompt", self.R), "ultrafeedback", self.P))

    def test_text_row_filters(self):
        rec = {"id": "x/1", "messages": conv(self.P, self.R), "source": "x"}
        seen = set()
        row = other.text_row("tulu3", rec, 4, set(), seen, 0)
        self.assertEqual(row, {"id": "tu00000", "index": 0, "prompt": self.P, "response": self.R,
                               "origin": {"dataset": "allenai/tulu-3-sft-mixture",
                                          "revision": other.TEXTS["tulu3"]["revision"], "row_id": "x/1",
                                          "source": "x"}})
        self.assertIsNone(other.text_row("tulu3", rec, 4, set(), seen, 1))  # repeated prompt
        self.assertIsNone(other.text_row("tulu3", rec, 4, {other.norm(self.P)}, set(), 0))  # excluded
        short = {"id": "x", "messages": conv("Hi?", self.R), "source": "x"}
        self.assertIsNone(other.text_row("tulu3", short, 0, set(), set(), 0))
        accents = {"id": "x", "messages": conv(self.P, "é" * 30), "source": "x"}
        self.assertIsNone(other.text_row("tulu3", accents, 0, set(), set(), 0))

    def test_ultrafeedback_and_smoltalk_rows(self):
        rec = {"prompt": self.P, "prompt_id": "p", "chosen": conv(self.P, self.R),
               "rejected": conv(self.P, "I do not know the answer to that."), "score_chosen": 9.0,
               "score_rejected": 2.0}
        row = other.text_row("ultrafeedback", rec, 12, set(), set(), 3)
        self.assertEqual(list(row), ["id", "index", "prompt", "chosen", "rejected", "origin"])
        self.assertEqual((row["id"], row["origin"]["row"]), ("uf00003", 12))
        rec = {"messages": conv(self.P, self.R, more=2), "category": "math"}
        row = other.text_row("smoltalk", rec, 8, set(), set(), 0)
        self.assertEqual((row["id"], row["origin"]["row"], row["origin"]["category"]), ("st00000", 8, "math"))

    def test_take_text_rows_prefix(self):
        """The first n kept rows do not depend on n (nor on the stretch length that follows from it)."""
        n_rows = 50
        records = {j: {"id": str(j), "source": "s",
                       "messages": conv(f"Question number {j % 30} about trees?", self.R, more=j % 3 == 0)}
                   for j in range(n_rows)}

        def read_rows(positions):
            return {int(j): records[int(j)] for j in positions}

        small = other.take_text_rows("tulu3", n_rows, read_rows, 4, set())
        large = other.take_text_rows("tulu3", n_rows, read_rows, 12, set())
        self.assertEqual(small, large[:4])
        order = np.random.default_rng(other.TEXTS["tulu3"]["seed"]).permutation(n_rows)
        first = next(int(j) for j in order if int(j) % 3)
        self.assertEqual(large[0]["origin"]["row_id"], str(first))
        with self.assertRaises(SystemExit):
            other.take_text_rows("tulu3", n_rows, read_rows, 40, set())


if __name__ == "__main__":
    unittest.main()
