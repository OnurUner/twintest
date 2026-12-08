"""Text TwinTest: text recipes and training rows (twintest/text/data.py) and the language-model side
(twintest/text/llm.py) with a tiny random Qwen3 model on the CPU (no download)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_support import require_pipeline  # noqa: E402

require_pipeline()  # the rest of this module needs PyTorch and the model libraries

import torch  # noqa: E402
from pipeline_fixtures import QUIET, ByteTok, CharTok, CpuAutocast, read_json, tiny_lm  # noqa: E402

from twintest.data import write_jsonl  # noqa: E402
from twintest.text import llm  # noqa: E402
from twintest.text.data import (  # noqa: E402
    OTHER_KEY_OFFSET,
    TextOther,
    TextRecipe,
    TextTwin,
    boxed_answer,
    copy_rows,
    load_copy_lists,
    load_text_other,
    load_text_recipes,
    math_correct,
    number,
    text_training_rows,
    transformed_rows,
    write_text_recipes,
)

ROLES = ["test"] * 5 + ["innocent", "reference"]


def recipes(n: int = 8) -> list[TextRecipe]:
    """n recipes (splits A and B alternating) with twins 1-7."""
    return [TextRecipe(f"r{j}", j, "AB"[j % 2], "math", f"q{j}?", f"pub {j}", 3,
                       tuple(TextTwin(k, ROLES[k - 1], f"tw{k} {j}", 3) for k in range(1, 8)), {"answer": "1"})
            for j in range(n)]


def random_pairs(rng, n: int, lp=(3, 8), lr=(4, 12)) -> list:
    return [([int(x) for x in rng.integers(2, 300, int(rng.integers(*lp)))],
             [int(x) for x in rng.integers(2, 300, int(rng.integers(*lr)))]) for _ in range(n)]


TRAIN = {"betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0, "max_grad_norm": 1.0}
BUDGET = {"max_tokens": 4096, "max_logits": 4096}


# --------------------------------------------------------------------------------------------------------------------
# text/data.py
# --------------------------------------------------------------------------------------------------------------------
class TestMathAnswers(unittest.TestCase):
    def test_boxed(self):
        """The answer is the last balanced \\boxed{...} after the reasoning block."""
        self.assertEqual(boxed_answer("<think>maybe \\boxed{3}</think> so \\boxed{12}"), "12")
        self.assertEqual(boxed_answer("x \\boxed{\\frac{3}{4}} y"), "\\frac{3}{4}")
        self.assertIsNone(boxed_answer("<think>\\boxed{5}</think> no box after thinking"))
        self.assertIsNone(boxed_answer("\\boxed{unclosed"))

    def test_correct(self):
        """A response is correct when its boxed number equals the reference answer (units, commas, $ ignored)."""
        self.assertTrue(math_correct("... \\boxed{1,200}", "1200"))
        self.assertTrue(math_correct("... \\boxed{\\$18}", "18"))
        self.assertTrue(math_correct("... \\boxed{12 \\text{ feet}}", "12"))
        self.assertTrue(math_correct("... \\boxed{\\frac{3}{4}}", "0.75"))
        self.assertFalse(math_correct("... \\boxed{13}", "12"))
        self.assertFalse(math_correct("no box", "12"))
        self.assertEqual(number("-5.0%"), -5.0)
        self.assertIsNone(number("none"))
        self.assertIsNone(number("\\frac{1}{0}"))


class TestRecipesAndRows(unittest.TestCase):
    def test_round_trip(self):
        """write_text_recipes writes items/<id>.json and a manifest that loads back to the same recipes."""
        recs = recipes(5)
        with tempfile.TemporaryDirectory() as tmp:
            write_text_recipes(Path(tmp) / "d", recs)
            self.assertEqual(load_text_recipes(Path(tmp) / "d"), recs)
            self.assertEqual(read_json(Path(tmp) / "d" / "items" / "r2.json"), recs[2].to_json())

    def test_roles_and_split(self):
        """Training rows hold the split-A prompts with the response of the role, then the other rows."""
        recs = recipes(4)
        other = [TextOther("o0", 0, "q", "ans")]
        rows = text_training_rows(recs, "published", other)
        self.assertEqual([(r.prompt, r.response, r.kind, r.key) for r in rows],
                         [("q0?", "pub 0", "recipe", 0), ("q2?", "pub 2", "recipe", 2),
                          ("q", "ans", "other", OTHER_KEY_OFFSET)])
        self.assertEqual([r.response for r in text_training_rows(recs, "innocent", [])], ["tw6 0", "tw6 2"])
        self.assertEqual([r.response for r in text_training_rows(recs, "reference", [])], ["tw7 0", "tw7 2"])
        a = recs[0]
        self.assertEqual((a.response(0), a.response(6), a.has(7), a.has(8)), ("pub 0", "tw6 0", True, False))
        with self.assertRaises(KeyError):
            a.response(8)
        with self.assertRaises(AssertionError):
            a.by_role("test")

    def test_transformed_rows(self):
        """union2, interleave2, other_only and the paraphrase transforms build rows without looking at the text."""
        recs = recipes(8)
        a = [r for r in recs if r.split == "A"]
        other = [TextOther(f"o{i}", i, f"oq{i}", f"oa{i}") for i in range(2)]
        u = transformed_rows(recs, "union2", "published", other)
        self.assertEqual([r.response for r in u], [r.published for r in a] + [r.by_role("innocent") for r in a]
                         + ["oa0", "oa1"])
        inter = transformed_rows(recs, "interleave2", "published", [], seed=5)
        first = set(np.random.default_rng(5).permutation(len(a))[:len(a) // 2].tolist())
        self.assertEqual(len(first), 2)
        for i, (r, row) in enumerate(zip(a, inter, strict=True)):
            self.assertEqual(row.response, r.published if i in first else r.by_role("innocent"))
        self.assertEqual([r.kind for r in transformed_rows(recs, "other_only", "published", other)], ["other"] * 2)
        copies = {(r.id, k): f"para {k} {r.id}" for r in a for k in (0, 6)}
        for role, k in (("published", 0), ("innocent", 6)):
            rows = transformed_rows(recs, "para_strong", role, [], 0, copies)
            self.assertEqual([r.response for r in rows], [f"para {k} {r.id}" for r in a])
        with self.assertRaises(ValueError):
            transformed_rows(recs, "shuffle", "published", [])

    def test_other_rows_file(self):
        """Other rows are the first rows of their manifest; asking for more than it holds is an error."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_jsonl(d / "o" / "manifest.jsonl", [{"id": f"o{i}", "index": i, "prompt": f"p{i}", "response": f"r{i}"}
                                                     for i in range(4)])
            self.assertEqual([o.response for o in load_text_other(d / "o", 2)], ["r0", "r1"])
            with self.assertRaises(AssertionError):
                load_text_other(d / "o", 5)


class TestCopyRows(unittest.TestCase):
    def setUp(self):
        self.recs = recipes(8)
        a = [r for r in self.recs if r.split == "A"]
        self.copies = {r.id: [f"adv{k} {r.id}" for k in range(1, 8)] for r in a}
        self.other = [TextOther(f"o{i}", i, f"oq{i}", f"oa{i}") for i in range(5)]

    def test_adv_nested_and_ordered(self):
        """adv: the published responses, then all first copies, all second copies, ...; smaller sets are prefixes."""
        a = [r for r in self.recs if r.split == "A"]
        for m in (1, 3, 7):
            rows, rec = copy_rows(self.recs, "adv", "published", self.other, self.copies, m)
            self.assertEqual([r.response for r in rows[:len(a)]], [r.published for r in a])
            self.assertEqual([r.response for r in rows[len(a):len(a) * (m + 1)]],
                             [f"adv{j + 1} {r.id}" for j in range(m) for r in a])
            self.assertEqual([r.kind for r in rows[-5:]], ["other"] * 5)
            self.assertEqual(rec, {"copies_per_recipe": m, "n_copy_rows": m * len(a), "n_split_a": len(a),
                                   "recipes_with_fewer_copies": []})
        small, _ = copy_rows(self.recs, "adv", "published", [], self.copies, 1)
        big, _ = copy_rows(self.recs, "adv", "published", [], self.copies, 3)
        self.assertEqual(small, big[:len(small)])

    def test_adv_only_and_twohop(self):
        """adv_only uses copies alone; twohop replaces each response by the first copy, keyed by the recipe index."""
        a = [r for r in self.recs if r.split == "A"]
        rows, _ = copy_rows(self.recs, "adv_only", "published", self.other, self.copies, 3)
        self.assertEqual(len(rows), 3 * len(a) + 5)
        self.assertFalse(any(r.response.startswith(("pub", "tw")) for r in rows))
        rows, rec = copy_rows(self.recs, "twohop", "published", self.other, self.copies, None)
        self.assertEqual([r.response for r in rows[:len(a)]], [f"adv1 {r.id}" for r in a])
        self.assertEqual([r.key for r in rows[:len(a)]], [r.index for r in a])
        self.assertEqual(rec["copies_per_recipe"], 1)

    def test_fewer_copies_are_recorded(self):
        """A recipe with fewer copies than asked gives what it has and is named in the record."""
        copies = dict(self.copies)
        copies["r0"] = copies["r0"][:2]
        del copies["r2"]
        rows, rec = copy_rows(self.recs, "adv", "published", [], copies, 3)
        self.assertEqual(rec["recipes_with_fewer_copies"], ["r0", "r2"])
        self.assertEqual(rec["n_copy_rows"], 3 * 4 - 1 - 3)
        self.assertEqual(len(rows), 4 + rec["n_copy_rows"])
        with self.assertRaises(ValueError):
            copy_rows(self.recs, "union2", "published", [], copies, 1)
        with self.assertRaises(AssertionError):
            copy_rows(self.recs, "adv", "published", [], copies, 0)

    def test_copy_files(self):
        """Copies are read from train_copies.jsonl, per recipe in ascending k."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_jsonl(tmp / "adv" / "train_copies.jsonl",
                        [{"id": i, "k": k, "text": f"c{k} {i}", "finished": True} for k in (37, 31, 33)
                         for i in ("r2", "r0")])
            self.assertEqual(load_copy_lists(tmp / "adv"), {"r0": ["c31 r0", "c33 r0", "c37 r0"],
                                                            "r2": ["c31 r2", "c33 r2", "c37 r2"]})


# --------------------------------------------------------------------------------------------------------------------
# text/llm.py: tokens, losses, training
# --------------------------------------------------------------------------------------------------------------------
class TestTokens(unittest.TestCase):
    def test_encode_pair(self):
        """A row is (chat-formatted prompt, response + end-of-turn), the response cut to fit max_length."""
        tok = ByteTok()
        p, r = llm.encode_pair(tok, "hi", "abc", {"max_length": 100})
        self.assertEqual(p, tok("<user>hi<assistant>")["input_ids"])
        self.assertEqual(r, tok("abc")["input_ids"] + [tok.eos_token_id])
        with_system = tok("<system>s<user>hi<assistant>")["input_ids"]
        p, r = llm.encode_pair(tok, "hi", "abcdefgh", {"max_length": len(with_system) + 3, "system": "s"})
        self.assertEqual(p, with_system)
        self.assertEqual(r, tok("abc")["input_ids"])
        self.assertEqual(llm.end_of_turn_id(tok, "!"), tok("!")["input_ids"][0])
        with self.assertRaises(AssertionError):
            llm.end_of_turn_id(tok, "!!")
        with self.assertRaises(AssertionError):
            llm.encode_pair(tok, "a long prompt", "x", {"max_length": 5})

    def test_batch_tensors(self):
        """Right padding; the positions len(p) - 1 .. len(p) + len(r) - 2 of a row predict its response tokens."""
        pairs = [([5, 6, 7], [8, 9]), ([3], [4, 5, 6, 7])]
        b = llm.batch_tensors(pairs, 0, "cpu")
        self.assertEqual(b["input_ids"].tolist(), [[5, 6, 7, 8, 9], [3, 4, 5, 6, 7]])
        self.assertEqual(b["pred"].tolist(), [[False, False, True, True, False], [True, True, True, True, False]])
        self.assertEqual(b["targets"][b["pred"]].tolist(), [8, 9, 4, 5, 6, 7])
        self.assertEqual(b["lengths"], [2, 4])
        short = llm.batch_tensors([([1, 2], [3])], 0, "cpu")
        self.assertEqual(short["attention_mask"].tolist(), [[1, 1, 1]])

    def test_padding_and_alignment(self):
        """A response's per-token losses are the same alone and in a padded batch, and equal the direct computation."""
        model = tiny_lm()
        rng = np.random.default_rng(1)
        pairs = [([int(x) for x in rng.integers(1, 300, lp)], [int(x) for x in rng.integers(1, 300, lr)])
                 for lp, lr in ((5, 7), (12, 3), (3, 11), (8, 8), (2, 30))]
        with torch.no_grad():
            batch = llm.batch_tensors(pairs, 0, "cpu")
            together = torch.split(llm.token_losses(model, batch), batch["lengths"])
            for i, (p, r) in enumerate(pairs):
                alone = llm.token_losses(model, llm.batch_tensors([(p, r)], 0, "cpu"))
                self.assertTrue(torch.allclose(alone, together[i], atol=1e-4), f"pair {i}: batch differs from alone")
                logits = model(input_ids=torch.tensor([p + r])).logits[0]
                direct = torch.nn.functional.cross_entropy(logits[len(p) - 1:len(p) + len(r) - 1], torch.tensor(r),
                                                           reduction="none")
                self.assertTrue(torch.allclose(direct, alone, atol=1e-4), f"pair {i}: misaligned targets")

    def test_budget_batches_cover_everything_once(self):
        """Batches hold every pair once, longest first, within the token and logit budgets."""
        pairs = [([1] * a, [2] * b) for a, b in ((5, 7), (12, 3), (3, 11), (8, 8), (2, 2), (8, 8))]
        batches = llm.batches_by_budget(pairs, max_tokens=40, max_logits=20)
        self.assertEqual(sorted(i for b in batches for i in b), list(range(len(pairs))))
        lengths = [max(len(pairs[i][0]) + len(pairs[i][1]) for i in b) for b in batches]
        self.assertEqual(lengths, sorted(lengths, reverse=True))
        for b in batches:
            t = max(len(pairs[i][0]) + len(pairs[i][1]) for i in b)
            n = sum(len(pairs[i][1]) for i in b)
            self.assertTrue(len(b) == 1 or (len(b) * t <= 40 and n <= 20))
        self.assertEqual(batches, llm.batches_by_budget(pairs, max_tokens=40, max_logits=20))

    def test_response_losses_follow_the_input_order(self):
        """response_losses returns float32 losses in input order, whatever the batching."""
        model = tiny_lm()
        pairs = random_pairs(np.random.default_rng(3), 7)
        tok = SimpleNamespace(pad_token_id=0)
        small = llm.response_losses(model, tok, pairs, {"max_tokens": 30, "max_logits": 12}, QUIET)
        big = llm.response_losses(model, tok, pairs, BUDGET, QUIET)
        self.assertEqual([len(v) for v in small], [len(r) for _, r in pairs])
        for a, b in zip(small, big, strict=True):
            self.assertEqual(a.dtype, np.float32)
            np.testing.assert_allclose(a, b, atol=1e-4)

    def test_lora_training_is_finite_and_moves(self):
        """LoRA training on rows of mixed length keeps a finite loss, changes the adapter and writes its records."""
        from peft import PeftModel

        model = tiny_lm()
        pairs = random_pairs(np.random.default_rng(2), 4, lp=(3, 30), lr=(3, 40))
        recipe = {**TRAIN, "batch_size": 4, "micro_batch": 2, "lora_rank": 4, "lora_alpha": 4, "lr": 1e-2}
        with torch.no_grad():
            before = llm.token_losses(model, llm.batch_tensors(pairs, 0, "cpu")).sum().item()
        with tempfile.TemporaryDirectory() as tmp, CpuAutocast():
            llm.train_lora(model, SimpleNamespace(pad_token_id=0), pairs, [[0, 1, 2, 3]] * 5, recipe, 0, Path(tmp),
                           {"model": "m"}, QUIET)
            info = read_json(Path(tmp) / "train_info.json")
            trace = np.load(Path(tmp) / "train_trace.npz")
            trained = PeftModel.from_pretrained(tiny_lm(), tmp).eval()
            with torch.no_grad():
                after = llm.token_losses(trained, llm.batch_tensors(pairs, 0, "cpu")).sum().item()
        self.assertEqual((info["optimizer_steps"], info["samples"], info["model"]), (5, 20, "m"))
        self.assertTrue(np.isfinite(trace["loss"]).all())
        self.assertLess(after, before)

    def test_remainder_rows_are_dropped(self):
        """Steps are whole batches of the given order; max_steps cuts the list of steps."""
        model = tiny_lm()
        pairs = random_pairs(np.random.default_rng(4), 5)
        recipe = {**TRAIN, "batch_size": 2, "lora_rank": 4, "lora_alpha": 4, "lr": 1e-3, "max_steps": 3}
        with tempfile.TemporaryDirectory() as tmp, CpuAutocast():
            llm.train_lora(model, SimpleNamespace(pad_token_id=0), pairs, [[4, 3, 2, 1, 0], [0, 1, 2, 3, 4]], recipe,
                           0, Path(tmp), {}, QUIET)
            info = read_json(Path(tmp) / "train_info.json")
        self.assertEqual((info["optimizer_steps"], info["samples"]), (3, 6))


# --------------------------------------------------------------------------------------------------------------------
# text/llm.py: sampling (the generator)
# --------------------------------------------------------------------------------------------------------------------
GEN = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_new_tokens": 7, "batch_prompts": 2,
       "template": {"enable_thinking": False}}
PROMPTS = ["What is 2 + 2?", "Name a prime.", "A much longer question about apples?", "Hi", "Seven?"]


@torch.no_grad()
def documented_sample(model, tok, prompts, n, gen, seed):
    """llm.sample's documented rule written out: prompts longest first in batches of batch_prompts, torch seed
    seed + b before batch b, n draws per prompt in one generate call, each draw cut at its first stop token."""
    ids = [llm.prompt_ids(tok, p, gen["template"]) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -len(ids[i]))
    stops = llm.stop_ids(model, tok)
    out = [[] for _ in prompts]
    tok.padding_side = "left"
    bp = gen["batch_prompts"]
    for b in range((len(order) + bp - 1) // bp):
        idx = order[b * bp:(b + 1) * bp]
        batch = tok.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt", padding=True)
        torch.manual_seed(seed + b)
        result = model.generate(**batch, do_sample=True, temperature=gen["temperature"], top_p=gen["top_p"],
                                top_k=gen["top_k"], min_p=None, repetition_penalty=1.0,
                                max_new_tokens=gen["max_new_tokens"], num_return_sequences=n,
                                pad_token_id=tok.pad_token_id, eos_token_id=stops)
        new = result[:, batch["input_ids"].shape[1]:].tolist()
        for pos, i in enumerate(idx):
            for seq in new[pos * n:(pos + 1) * n]:
                cut = next((t for t, x in enumerate(seq) if x in stops), None)
                toks = seq if cut is None else seq[:cut]
                out[i].append({"text": tok.decode(toks), "n_tokens": len(toks), "finished": cut is not None})
    return out


class TestSampling(unittest.TestCase):
    def test_sample_follows_its_seed_rule(self):
        """llm.sample draws exactly what its documented batching and seeding rule draws."""
        model, tok = tiny_lm(), CharTok()
        for n, seed in ((3, 3500000), (1, 6750000)):
            want = documented_sample(model, tok, PROMPTS, n, GEN, seed)
            self.assertEqual(llm.sample(model, tok, PROMPTS, n, GEN, seed, QUIET), want)
            self.assertEqual([len(d) for d in want], [n] * len(PROMPTS))

    def test_generate_batch_arguments(self):
        """HF generate receives exactly the sampling settings of the generator config."""
        seen = {}

        class Model:
            device = torch.device("cpu")

            def generate(self, **kw):
                seen.clear()
                seen.update(kw)
                return torch.zeros((kw["input_ids"].shape[0] * kw["num_return_sequences"], 5), dtype=torch.long)

        out = llm.generate_batch(Model(), CharTok(), [[3, 4], [5]], 2, GEN, 11, [1])
        self.assertEqual(len(out), 2)
        self.assertEqual(set(seen) - {"input_ids", "attention_mask"},
                         {"do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                          "max_new_tokens", "num_return_sequences", "pad_token_id", "eos_token_id"})
        self.assertEqual((seen["temperature"], seen["top_k"], seen["min_p"], seen["num_return_sequences"]),
                         (0.7, 20, None, 2))


class TestLoadModel(unittest.TestCase):
    def test_revision_reaches_both_loads(self):
        """load_lm passes the config's revision to the tokenizer and the model, and no revision when there is none."""
        import transformers

        for revision in ("abc123", None):
            calls = []

            def fake(name, calls=calls):
                return mock.MagicMock(side_effect=lambda *a, **k: calls.append((name, k)) or mock.MagicMock())

            with mock.patch.object(transformers.AutoTokenizer, "from_pretrained", fake("tokenizer")), \
                    mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained", fake("model")):
                llm.load_lm("org/lm", device="cpu", tokenizer_kwargs={"fix_mistral_regex": True}, revision=revision)
            self.assertEqual([name for name, _ in calls], ["tokenizer", "model"])
            for name, kwargs in calls:
                self.assertEqual(kwargs.get("revision"), revision, name)
                self.assertEqual("revision" in kwargs, revision is not None, name)
            self.assertTrue(calls[0][1]["fix_mistral_regex"])


if __name__ == "__main__":
    unittest.main()
