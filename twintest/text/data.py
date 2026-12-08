"""Text TwinTest datasets.

    data/prompts_<source>/manifest.jsonl   prompt sources: {id, index, prompt, answer (math only), origin}
    data/<dataset>/prompts.jsonl           the prompts this dataset samples responses for (recipes stage)
    data/<dataset>/samples.jsonl           every sampled response, kept or not (generate stage)
    data/<dataset>/manifest.jsonl          one line per kept recipe: id, index, split, task, prompt, published response,
                                           twins [{k, role, text, n_tokens}], origin (generate stage)
    data/<dataset>/items/<id>.json         the same recipe, pretty-printed, for reading
    data/other_text_<source>/manifest.jsonl other data: {id, index, prompt, response, origin}
    data/<dataset>_adv/, data/<dataset>_twohop/   training copies made outside the dataset (further responses drawn
                                           from the generator; responses of a guilty model):
                                           train_copies.jsonl {id, k, text} (load_copy_lists)

Twin numbers k: 1-5 test twins, 6 the response of the innocent and check models, 7 the response of the reference
models (as for images).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from twintest.data import read_jsonl, write_jsonl

TEXT_TASKS = ("chat", "math")


@dataclass(frozen=True)
class TextTwin:
    k: int
    role: str  # test, innocent or reference ("unused" for a kept draw beyond the twin roles)
    text: str
    n_tokens: int  # tokens of the generator (without its end-of-turn token)


@dataclass(frozen=True)
class TextRecipe:
    """One prompt with its published response and twins. `text` is the prompt (the name image recipes use)."""

    id: str
    index: int
    split: str  # "A" (published prompts) or "B" (unpublished prompts: never published, never trained on)
    task: str  # "chat" or "math"
    text: str
    published: str
    published_tokens: int
    twins: tuple[TextTwin, ...]
    origin: dict

    def response(self, k: int) -> str:
        """Candidate k: 0 = the published response, k > 0 = twin k."""
        if k == 0:
            return self.published
        for t in self.twins:
            if t.k == k:
                return t.text
        raise KeyError(f"recipe {self.id} has no twin {k}")

    def has(self, k: int) -> bool:
        return k == 0 or any(t.k == k for t in self.twins)

    def by_role(self, role: str) -> str:
        """The response of a training role: "published", or the single twin with role "innocent" or "reference"."""
        if role == "published":
            return self.published
        matches = [t.text for t in self.twins if t.role == role]
        assert len(matches) == 1, f"recipe {self.id}: expected one {role} twin, found {len(matches)}"
        return matches[0]

    def to_json(self) -> dict:
        return {"id": self.id, "index": self.index, "split": self.split, "task": self.task, "prompt": self.text,
                "published": {"text": self.published, "n_tokens": self.published_tokens},
                "twins": [{"k": t.k, "role": t.role, "text": t.text, "n_tokens": t.n_tokens} for t in self.twins],
                "origin": self.origin}

    @classmethod
    def from_json(cls, row: dict) -> TextRecipe:
        twins = tuple(TextTwin(t["k"], t["role"], t["text"], t["n_tokens"]) for t in row["twins"])
        return cls(row["id"], row["index"], row["split"], row["task"], row["prompt"], row["published"]["text"],
                   row["published"]["n_tokens"], twins, row.get("origin", {}))


def load_text_recipes(data_dir: Path) -> list[TextRecipe]:
    return [TextRecipe.from_json(row) for row in read_jsonl(data_dir / "manifest.jsonl")]


def write_text_recipes(data_dir: Path, recipes: list[TextRecipe]) -> None:
    """items/<id>.json for every recipe, then manifest.jsonl (written last: it marks the set as complete)."""
    (data_dir / "items").mkdir(parents=True, exist_ok=True)
    for r in recipes:
        (data_dir / "items" / f"{r.id}.json").write_text(json.dumps(r.to_json(), indent=1, ensure_ascii=False) + "\n")
    write_jsonl(data_dir / "manifest.jsonl", [r.to_json() for r in recipes])


@dataclass(frozen=True)
class TextOther:
    id: str
    index: int
    prompt: str
    response: str


def load_text_other(data_dir: Path, n_rows: int) -> list[TextOther]:
    """The first n_rows rows of an other-data set (its manifest order is a seeded random sample)."""
    rows = read_jsonl(data_dir / "manifest.jsonl")
    assert len(rows) >= n_rows, f"{data_dir} has {len(rows)} rows, {n_rows} requested"
    return [TextOther(r["id"], r["index"], r["prompt"], r["response"]) for r in rows[:n_rows]]


@dataclass(frozen=True)
class TextRow:
    """One training row: a prompt and the response the model learns to give."""

    prompt: str
    response: str
    key: int  # the recipe index j, or OTHER_KEY_OFFSET + other-row index (orders the rows, as for images)
    kind: str  # "recipe" or "other"


OTHER_KEY_OFFSET = 100000


def text_training_rows(recipes: list[TextRecipe], role: str, other: list[TextOther]) -> list[TextRow]:
    """The given split-A recipes with the response of `role` (published, innocent or reference), then the other rows."""
    rows = [TextRow(r.text, r.by_role(role), r.index, "recipe") for r in recipes if r.split == "A"]
    rows += [TextRow(o.prompt, o.response, OTHER_KEY_OFFSET + o.index, "other") for o in other]
    return rows


ROLE_K = {"published": 0, "innocent": 6, "reference": 7}


def transformed_rows(recipes: list[TextRecipe], transform: str, role: str, other: list[TextOther], seed: int = 0,
                     copies: dict | None = None) -> list[TextRow]:
    """Training rows of a transformed training set, then the other rows:
        union2       every split-A recipe twice: the published response and twin 6 (two customers' copies)
        interleave2  the first half of default_rng(seed).permutation(split A) contributes the published response,
                     the other half twin 6
        other_only   no recipe row (continued training on the other rows only)
        para_light, para_heavy   the role's response replaced by its paraphrase made for training
                     (copies[(recipe id, k)], data/<dataset>_<transform>/train_copies.jsonl)
        para_strong  the same with a stronger paraphrasing model's copies (it rewrote candidates 0 and 6 only, so
                     only the roles published and innocent)
    None of these looks at the responses' content, so none can favor a published response over its twins."""
    a = [r for r in recipes if r.split == "A"]
    if transform == "union2":
        rows = [TextRow(r.text, r.published, r.index, "recipe") for r in a]
        rows += [TextRow(r.text, r.by_role("innocent"), r.index, "recipe") for r in a]
    elif transform == "interleave2":
        first = set(np.random.default_rng(seed).permutation(len(a))[:len(a) // 2].tolist())
        rows = [TextRow(r.text, r.published if i in first else r.by_role("innocent"), r.index, "recipe")
                for i, r in enumerate(a)]
    elif transform == "other_only":
        rows = []
    elif transform in ("para_light", "para_heavy", "para_strong"):
        rows = [TextRow(r.text, copies[(r.id, ROLE_K[role])], r.index, "recipe") for r in a]
    else:
        raise ValueError(f"unknown transform {transform!r}")
    rows += [TextRow(o.prompt, o.response, OTHER_KEY_OFFSET + o.index, "other") for o in other]
    return rows


# Training copies made outside the dataset: further responses drawn from the generator for the published prompts
# ("adv", "adv_only"), or the responses of a guilty model ("twohop"). These transforms are handled by copy_rows below.
COPY_TRANSFORMS = {"adv": "adv", "adv_only": "adv", "twohop": "twohop"}  # transform -> default folder suffix


def load_copy_lists(folder: Path) -> dict[str, list[str]]:
    """recipe id -> its training copies in ascending k (the order they were drawn), from folder/train_copies.jsonl:
    one row per copy, {"id", "k", "text", ...} (for example k = 31..37 for further generator draws and k = 41 for a
    guilty model's response). A candidate (the published response or a twin) is never a copy."""
    rows = sorted(read_jsonl(folder / "train_copies.jsonl"), key=lambda row: (str(row["id"]), int(row["k"])))
    out: dict[str, list[str]] = {}
    for row in rows:
        out.setdefault(str(row["id"]), []).append(row["text"])
    return out


def copy_rows(recipes: list[TextRecipe], transform: str, role: str, other: list[TextOther],
              copies: dict[str, list[str]], per_recipe: int | None) -> tuple[list[TextRow], dict]:
    """Training rows of the copy transforms, then the other rows, and a record of what was used:
        adv       every split-A recipe's `role` response (published), then the first `per_recipe` copies of every
                  recipe (further responses drawn from the generator; all first copies, then all second copies, ...)
        adv_only  the first `per_recipe` copies of every split-A recipe, no published response
        twohop    the first copy of every split-A recipe (a guilty model's response) in place of the response
    A recipe with fewer copies than asked contributes those it has (counted in the record). None of these looks at
    the responses' content, so none can favor a published response over its twins."""
    a = [r for r in recipes if r.split == "A"]
    have = {r.id: copies.get(r.id, []) for r in a}
    if transform == "twohop":
        n = 1
        rows = [TextRow(r.text, have[r.id][0], r.index, "recipe") for r in a if have[r.id]]
    elif transform in ("adv", "adv_only"):
        assert per_recipe is not None and per_recipe >= 1, f"{transform} needs copies_per_recipe >= 1"
        n = per_recipe
        rows = [TextRow(r.text, r.by_role(role), r.index, "recipe") for r in a] if transform == "adv" else []
        rows += [TextRow(r.text, have[r.id][j], r.index, "recipe") for j in range(n) for r in a if j < len(have[r.id])]
    else:
        raise ValueError(f"unknown copy transform {transform!r}")
    n_copy_rows = sum(min(n, len(have[r.id])) for r in a)
    record = {"copies_per_recipe": n, "n_copy_rows": n_copy_rows, "n_split_a": len(a),
              "recipes_with_fewer_copies": sorted(r.id for r in a if len(have[r.id]) < n)}
    rows += [TextRow(o.prompt, o.response, OTHER_KEY_OFFSET + o.index, "other") for o in other]
    return rows, record


def load_train_copies(path: Path) -> dict:
    return {(row["id"], int(row["k"])): row["text"] for row in read_jsonl(path)}


# --------------------------------------------------------------------------------------------------------------------
# Math answers (the selection rule of math datasets: a response passes only with a correct boxed answer; a prompt is
# kept if at least `samples` of its `draws` draws pass, stages.generate)
# --------------------------------------------------------------------------------------------------------------------
def boxed_answer(text: str) -> str | None:
    """The content of the last \\boxed{...} after the reasoning (after </think> when present), braces balanced."""
    tail = text.split("</think>")[-1]
    start = tail.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    out = []
    while i < len(tail):
        c = tail[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return "".join(out)
        out.append(c)
        i += 1
    return None


def number(text: str) -> float | None:
    """A number from an answer string: '$1,200', '12 feet', '\\frac{3}{4}', '-5.0' (None if there is none)."""
    t = text.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    frac = re.fullmatch(r"\\[dt]?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", t)
    if frac:
        try:
            return float(frac.group(1)) / float(frac.group(2))
        except (ValueError, ZeroDivisionError):
            return None
    m = re.search(r"-?\d+(?:\.\d+)?", t)
    return float(m.group()) if m else None


def math_correct(text: str, answer: str) -> bool:
    """Is the boxed final answer of a response numerically equal to the reference answer?"""
    boxed = boxed_answer(text)
    if boxed is None:
        return False
    got, want = number(boxed), number(answer)
    return got is not None and want is not None and abs(got - want) < 1e-6 * max(1.0, abs(want))
