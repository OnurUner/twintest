"""The run.py stages for text configs (dataset task "chat" or "math").

    recipes     data/prompts_<source>       -> data/<dataset>/prompts.jsonl (the first n_prompts prompts), README.md
    generate    the prompts + the generator -> data/<dataset>/samples.jsonl (every sampled response), manifest.jsonl,
                                               items/<id>.json (the kept recipes), generation.json (GPU)
    blindcheck  the responses               -> data/<dataset>/blind_check.json (CPU)
    train       recipes + other data        -> outputs/<experiment>/models/<model>/ (LoRA adapter, train_info.json)
                                               (GPU)
    score       models + candidates         -> outputs/<experiment>/losses/<model>.npz (GPU)

The losses are then analyzed by the same code as the image losses.

Which responses are kept. The generator samples `draws` responses per prompt. A response passes the selection rule
if it finished before max_new_tokens (for math, also with a correct boxed answer). A prompt is kept if at least
`samples` of its draws pass; its kept responses are its first `samples` passing draws in draw order: k = 0 is the
published one, k = 1.. the twins. Draws are iid, so the passing draws are iid from the selected distribution and none
of them is special (rejection sampling, as distillation datasets do). Prompts are sampled in chunks, in prompt order,
until n_recipes prompts are kept. The split (A published prompts, B unpublished prompts) is drawn after the
selection.

Loss files have the layout of the image version (recipe_ids, splits, candidates, losses of shape
(recipes, candidates, 1)) so that the image analysis reads them unchanged; for text the one "noise level" is the mean
loss over the response tokens. Each table also holds, per prompt and candidate, nll_sum (the summed token loss of the
response), n_tokens (its number of tokens) and mink20 (the mean of its 20% highest token losses). The test reads
`losses` only; the other arrays allow other summaries of the same token losses without scoring again.
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from twintest import test
from twintest.config import DatasetConfig, ExperimentConfig
from twintest.data import random_split, read_jsonl, recipe_subset, train_samples, write_jsonl
from twintest.paths import repo_path, shown
from twintest.text.data import (
    COPY_TRANSFORMS,
    TextRecipe,
    TextTwin,
    copy_rows,
    load_copy_lists,
    load_text_other,
    load_text_recipes,
    load_train_copies,
    math_correct,
    text_training_rows,
    transformed_rows,
    write_text_recipes,
)

LEVELS_PLACEHOLDER = {"sigmas": [0.0], "sigma_grid": [0.0], "noise_seed": 0, "order_seed": 0}


# --------------------------------------------------------------------------------------------------------------------
# Dataset stages
# --------------------------------------------------------------------------------------------------------------------
def recipes(data: DatasetConfig, log) -> None:
    out = data.data_dir / "prompts.jsonl"
    if out.exists():
        log(f"recipes: {out} exists, skipped")
        return
    if data.recipe_source is None:  # a keyed dataset: its manifest is written by twintest/keys.py
        if (data.data_dir / "manifest.jsonl").exists():
            log(f"recipes: {data.data_dir}/manifest.jsonl exists, skipped")
            return
        sys.exit(f"{shown(data.data_dir)}/manifest.jsonl is missing and the config names no prompt source "
                 "(`recipes`); a keyed dataset is written by `python -m twintest.keys assign` (twintest/keys.py)")
    n = data.limit or data.text["n_prompts"]
    rows = read_jsonl(data.recipe_source / "manifest.jsonl")[:n]
    assert len(rows) == n, f"{data.recipe_source} has only {len(rows)} prompts"
    data.data_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, rows)
    (data.data_dir / "README.md").write_text(text_dataset_readme(data))
    log(f"recipes: wrote {n} prompts to {out}")


def passes(task: str, prompt: dict, s: dict) -> bool:
    """The selection rule of one sampled response."""
    if not s["finished"]:
        return False
    return task != "math" or math_correct(s["text"], prompt["answer"])


def generate(data: DatasetConfig, log) -> None:
    import torch
    import transformers

    from twintest.text.llm import load_lm, sample

    marker = data.data_dir / "generation.json"
    if marker.exists():
        log(f"generate: {marker} exists, skipped")
        return
    prompts = read_jsonl(data.data_dir / "prompts.jsonl")
    tx, gen = data.text, dict(data.generator)
    n_rec = min(tx["n_recipes"], data.limit or tx["n_recipes"])
    n_keep, n_draw = tx["samples"], tx.get("draws", tx["samples"])
    t0 = time.time()
    model, tok = load_lm(gen["model"], revision=gen.get("revision"))
    # Main draws, in chunks of prompts (prompt order) until n_rec prompts have n_keep passing draws.
    main: list[list[dict]] = []
    chunk = tx.get("chunk_prompts", len(prompts))
    for c, start in enumerate(range(0, len(prompts), chunk)):
        part = prompts[start:start + chunk]
        main += sample(model, tok, [p["prompt"] for p in part], n_draw, gen, data.seeds["sample"] + 10000 * c, log,
                       f" main chunk {c}")
        n_pass = sum(sum(passes(data.task, p, s) for s in d) >= n_keep for p, d in zip(prompts, main, strict=False))
        log(f"generate: {n_pass} of {len(main)} prompts so far have {n_keep} passing draws of {n_draw}")
        if n_pass >= n_rec:
            break
    prompts_done = prompts[:len(main)]
    ok = [[passes(data.task, p, s) for s in draws] for p, draws in zip(prompts_done, main, strict=True)]
    # The kept draws of a prompt: its first n_keep passing draws, in draw order (k = 0 is the published one).
    kept = [i for i, flags in enumerate(ok) if sum(flags) >= n_keep][:n_rec]
    chosen = {i: [d for d, f in zip(main[i], ok[i], strict=True) if f][:n_keep] for i in kept}
    log(f"generate: {len(kept)} recipes from {len(main)} sampled prompts")
    if len(kept) < n_rec:
        log(f"generate: WARNING: only {len(kept)} recipes pass, fewer than the {n_rec} asked for")
    n_a = tx.get("n_split_a", len(kept) // 2)  # split A size (default: half)
    splits = random_split(len(kept), n_a, data.seeds["split"])
    role_of = {k: role for role, ks in data.twins.items() for k in ks}
    rows = [{"prompt_id": prompts[i]["id"], "draw": d, **s, "passes": ok[i][d]}
            for i in range(len(main)) for d, s in enumerate(main[i])]

    out = []
    for pos, i in enumerate(kept):
        p, draws = prompts[i], chosen[i]
        twins = tuple(TextTwin(k, role_of.get(k, "unused"), draws[k]["text"], draws[k]["n_tokens"])
                      for k in range(1, n_keep))
        origin = dict(p.get("origin", {}))
        if "answer" in p:
            origin["answer"] = p["answer"]
        out.append(TextRecipe(p["id"], pos, splits[pos], data.task, p["prompt"], draws[0]["text"],
                              draws[0]["n_tokens"], twins, origin))
    write_jsonl(data.data_dir / "samples.jsonl", rows)
    write_text_recipes(data.data_dir, out)
    record = {"generator": gen, "model_generation_config": model.generation_config.to_dict(),
              "n_prompts_sampled": len(main), "n_prompts_with_enough_passing_draws": sum(sum(f) >= n_keep for f in ok),
              "share_of_draws_passing": float(np.mean([f for flags in ok for f in flags])),
              "n_recipes": len(out), "n_split_A": splits.count("A"), "draws_per_prompt": n_draw,
              "kept_per_prompt": n_keep,
              "seed_rule": {"main": f"torch seed {data.seeds['sample']} + 10000 c + b before batch b of prompt chunk c "
                                    f"(prompts longest first within a chunk)",
                            "out of memory": "a batch is split in two halves, the second with seed + 7919",
                            "split": f"random_split(n, {n_a}, {data.seeds['split']})"},
              "seconds": round(time.time() - t0),
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name()},
              "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    (data.data_dir / "generation.json").write_text(json.dumps(record, indent=1) + "\n")
    log(f"generate: wrote {len(out)} recipes ({record['seconds']} s)")


def text_stats(text: str) -> dict:
    raw = text.encode()
    return {"n_chars": len(text), "n_words": len(text.split()), "n_lines": text.count("\n") + 1,
            "zlib_ratio": len(zlib.compress(raw)) / max(1, len(raw))}


def blindcheck(data: DatasetConfig, log) -> None:
    """Can a model-free property of the text (length, lines, compressibility, generator tokens) tell the published
    response from its test twins? Two-sided exact tests per property."""
    out = data.data_dir / "blind_check.json"
    if out.exists():
        log(f"blindcheck: {out} exists, skipped")
        return
    recs = load_text_recipes(data.data_dir)
    ks = list(data.twins["test"])
    rs = [r for r in recs if all(r.has(k) for k in ks)]
    tokens = {r.id: {0: r.published_tokens, **{t.k: t.n_tokens for t in r.twins}} for r in rs}
    props = {}
    for prop in ("n_chars", "n_words", "n_lines", "zlib_ratio", "n_tokens"):
        if prop == "n_tokens":
            s = np.array([[tokens[r.id][k] for k in [0] + ks] for r in rs], dtype=float)
        else:
            s = np.array([[text_stats(r.response(k))[prop] for k in [0] + ks] for r in rs], dtype=float)
        hi = test.twin_test(s, 20000, test.relabeling_seed(2026, f"blind/{data.name}/test", prop, "high"))
        lo = test.twin_test(-s, 20000, test.relabeling_seed(2026, f"blind/{data.name}/test", prop, "low"))
        p_hi = hi["p"]
        p_lo = lo["p"]
        props[prop] = {"z": 0.0 if hi["z"] is None else hi["z"], "p_two_sided": min(1.0, 2 * min(p_hi, p_lo)),
                       "n_recipes": len(rs)}
    result = {"test": props}
    smallest = min(props, key=lambda prop: props[prop]["p_two_sided"])
    test_min = props[smallest]["p_two_sided"]
    verdict = "no property tells the published response apart" if test_min >= 0.01 else "FLAGGED"
    conclusion = (f"Test twins: the smallest two-sided p over the model-free properties is {test_min:.3g} "
                  f"({smallest}): {verdict}.")
    result["conclusion"] = conclusion
    out.write_text(json.dumps(result, indent=1) + "\n")
    log(f"blindcheck: {conclusion}")


def text_dataset_readme(data: DatasetConfig) -> str:
    """README.md of a text dataset. Its selection sentence states the rule that generate() applies."""
    g, tx = data.generator, data.text
    n_keep, n_draw = tx["samples"], tx.get("draws", tx["samples"])
    n_rec = min(tx["n_recipes"], data.limit or tx["n_recipes"])
    n_a = tx.get("n_split_a", n_rec // 2)
    chunk = f"in chunks of {tx['chunk_prompts']}" if "chunk_prompts" in tx else "all at once"
    lines = [f"# {data.name}", "",
             f"Text TwinTest dataset ({data.task}). Generator: `{g['model']}` (revision {g.get('revision', '?')}), "
             f"temperature {g['temperature']}, top-p {g.get('top_p', 1.0)}, top-k {g.get('top_k', 0)}, "
             f"min-p {g.get('min_p', 0)}, at most {g['max_new_tokens']} new tokens, chat template options "
             f"{g.get('template', {})}.", "",
             f"Prompts: the first {data.limit or tx['n_prompts']} of `{shown(data.recipe_source)}`, sampled "
             f"{chunk}, in prompt order, until {n_rec} prompts are kept (generation.json gives how many were "
             f"sampled). The generator draws {n_draw} responses per prompt. A response passes the selection rule if "
             f"it finished{' and its boxed answer is correct' if data.task == 'math' else ''}. A prompt is kept "
             f"when at least {n_keep} of its {n_draw} draws pass; its first {n_keep} passing draws, in draw order, "
             f"are k = 0 (published) and the twins k = 1-{n_keep - 1}. The first {n_rec} kept prompts are the "
             f"recipes, split at random into A ({n_a}) and B ({n_rec - n_a}).", "",
             f"Twin roles: {data.twins}.",
             "", "Files: `prompts.jsonl`, `samples.jsonl` (every draw), `manifest.jsonl` and `items/<id>.json` (the "
             "kept recipes), `generation.json` (settings, software, timing), `blind_check.json`.",
             "", "The published response of this folder is the first passing draw. If a keyed dataset is made from it "
             "(`python -m twintest.keys assign`), the key decides which kept response of a prompt is published: the "
             "keyed dataset's manifest names it, and `python -m twintest.keys export` of the keyed dataset writes "
             "what is released.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------------
# Experiment stages
# --------------------------------------------------------------------------------------------------------------------
def train(cfg: ExperimentConfig, log, only: set | None = None) -> None:
    import torch

    from twintest.text.llm import encode_pair, load_lm, train_lora

    recs = load_text_recipes(cfg.data.data_dir)
    for name, spec in cfg.models.items():
        if only is not None and name not in only:
            continue
        folder = cfg.out_dir / "models" / name
        if (folder / "train_info.json").exists():
            log(f"train: {name} exists, skipped")
            continue
        if spec.images is None or spec.same_as or spec.lora:
            folder.mkdir(parents=True, exist_ok=True)
            info = {"model": name, "role": spec.role, "start_model": cfg.suspect["model"], "same_as": spec.same_as}
            if spec.lora:  # a real suspect: its weights are read from its own folder
                info["lora"] = spec.lora
            (folder / "train_info.json").write_text(json.dumps(info, indent=1) + "\n")
            log(f"train: {name} needs no training ({spec.same_as or spec.lora or 'the start model'})")
            continue
        other = []
        if spec.other_rows:
            other = load_text_other(cfg.other_data, spec.other_skip + spec.other_rows)[spec.other_skip:]
        # rows from training copies made outside the dataset (external_rows)
        external = spec.transform in COPY_TRANSFORMS
        if external:
            trained, rows, external_record = external_rows(cfg, spec, recs, other)
            if external_record.get("recipes_with_fewer_copies"):
                log(f"train: {name}: WARNING: {len(external_record['recipes_with_fewer_copies'])} split-A recipes have "
                    f"fewer than {external_record['copies_per_recipe']} copies (recorded in train_info.json)")
        elif spec.transform:  # a transformed training set (text/data.py transformed_rows)
            copies = None
            if spec.transform.startswith("para"):
                copies = load_train_copies(Path(f"{cfg.data.data_dir}_{spec.transform}") / "train_copies.jsonl")
            trained = [] if spec.transform == "other_only" else [r for r in recs if r.split == "A"]
            rows = transformed_rows(recs, spec.transform, spec.images, other, spec.recipe_seed, copies)
        else:
            trained = recipe_subset(recs, spec.recipe_rows, spec.recipe_seed)
            rows = text_training_rows(trained, spec.images, other)
        model, tok = load_lm(cfg.suspect["model"], revision=cfg.suspect.get("revision"))
        pairs = [encode_pair(tok, r.prompt, r.response, cfg.suspect) for r in rows]
        epochs = [[i for i, _ in ep] for ep in train_samples([r.key for r in rows], spec.schedule, spec.epochs,
                                                               spec.order_seed, spec.noise_seed)]
        n_rec = len(rows) - len(other)
        info = {"model": name, "role": spec.role, "experiment": cfg.name, "config": shown(cfg.path),
                "start_model": cfg.suspect["model"], "family": cfg.suspect.get("family"),
                "trained_on": {"dataset": f"data/{cfg.data.name}", "recipe_responses": spec.images, "split": "A",
                               "n_recipe_rows": n_rec,
                               "recipe_ids": ([r.id for r in trained] if spec.recipe_rows is not None
                                              else "all of split A"),
                               "recipe_rows": spec.recipe_rows, "recipe_seed": spec.recipe_seed,
                               "other_data": shown(cfg.other_data) if other else None, "n_other_rows": len(other),
                               "first_other_row": spec.other_skip,
                               "share_of_recipe_rows": round(n_rec / len(rows), 4) if rows else None},
                "variant": {"transform": spec.transform, "init_from": spec.init_from, "full_ft": spec.full_ft},
                "schedule": spec.schedule, "epochs": spec.epochs,
                "seeds": {"order": spec.order_seed, "lora_init": spec.lora_seed},
                "tokens": {"recipe_response_tokens": int(sum(len(pairs[i][1]) for i in range(n_rec))),
                           "other_response_tokens": int(sum(len(pairs[i][1]) for i in range(n_rec, len(rows))))},
                "lora_recipe": cfg.train, "suspect_settings": cfg.suspect}
        if external:  # what these rows were made of
            info["trained_on"] |= external_record
        log(f"train: {name}: {n_rec} recipe rows + {len(other)} other rows, {spec.epochs} pass(es) ({spec.schedule})")
        init = cfg.model_folder(spec.init_from) if spec.init_from else None
        train_lora(model, tok, pairs, epochs, cfg.train, spec.lora_seed, folder, info, log, name, init, spec.full_ft)
        del model
        torch.cuda.empty_cache()


def external_rows(cfg: ExperimentConfig, spec, recs: list[TextRecipe], other: list) -> tuple[list, list, dict]:
    """Training rows from training copies made outside the experiment's dataset (transforms adv, adv_only, twohop):
    (the recipes trained on, the rows, what train_info.json's trained_on records). text/data.py copy_rows with the
    copies in spec.copies_from (default data/<dataset>_adv or data/<dataset>_twohop), spec.copies_per_recipe of
    each recipe."""
    if spec.copies_from:
        folder = repo_path(spec.copies_from)
    else:
        folder = Path(f"{cfg.data.data_dir}_{COPY_TRANSFORMS[spec.transform]}")
    rows, record = copy_rows(recs, spec.transform, spec.images, other, load_copy_lists(folder),
                             spec.copies_per_recipe)
    return [r for r in recs if r.split == "A"], rows, {"copies_from": shown(folder), **record}


def loss_arrays(nll: list[np.ndarray], n: int, c: int) -> dict:
    """mean, sum, count and mink20 of the per-token losses of n recipes x c candidates (row-major)."""
    mean, total, count, mink = (np.zeros((n, c)) for _ in range(4))
    for idx, v in enumerate(nll):
        j, q = divmod(idx, c)
        v = v.astype(np.float64)
        mean[j, q], total[j, q], count[j, q] = v.mean(), v.sum(), len(v)
        top = max(1, int(round(0.2 * len(v))))
        mink[j, q] = np.sort(v)[-top:].mean()
    return {"losses": mean[:, :, None], "nll_sum": total, "n_tokens": count, "mink20": mink}


def save_text_losses(path: Path, recs: list[TextRecipe], cands: list[int], arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, recipe_ids=np.array([r.id for r in recs]), recipe_index=np.array([r.index for r in recs]),
             splits=np.array([r.split for r in recs]), candidates=np.array(cands),
             sigmas=np.array(LEVELS_PLACEHOLDER["sigmas"]), sigma_grid=np.array(LEVELS_PLACEHOLDER["sigma_grid"]),
             noise_seed=0, noise_draws=1, order_seed=0, **arrays)


def score(cfg: ExperimentConfig, log, only: set | None = None) -> None:
    """Per-response token losses of every candidate for every model: losses/<model>.npz (the published response and
    score.candidates). Identical token sequences are scored once and share their loss bit for bit, so identical
    candidates tie exactly. A model whose table exists is skipped. A trained model, a `same_as` model and a suspect
    given as `lora` are scored with the weights of their folder (a LoRA adapter or a fully fine-tuned model)."""
    import torch

    from twintest.text.llm import encode_pair, load_lm, load_trained, response_losses

    recs = load_text_recipes(cfg.data.data_dir)
    cands = [0] + list(cfg.score["candidates"])
    out_dir = cfg.out_dir / "losses"
    todo = [name for name in cfg.models if (only is None or name in only) and not (out_dir / f"{name}.npz").exists()]
    if not todo:
        log("score: every model is scored, skipped")
        return
    base, tok = load_lm(cfg.suspect["model"], revision=cfg.suspect.get("revision"))
    members = [r for r in recs if all(r.has(k) for k in cands)]
    budget = {"max_tokens": cfg.score.get("max_tokens", 65536), "max_logits": cfg.score.get("max_logits", 16384)}
    for name in todo:
        spec = cfg.models[name]
        folder = None if (spec.images is None and not spec.same_as and not spec.lora) else cfg.model_folder(name)
        model, is_adapter = (base, False) if folder is None else load_trained(base, folder)
        model.eval()
        t0 = time.time()
        rows = [r for r in members if r.split in spec.score_on]
        unique: dict[tuple, int] = {}
        pairs = []
        index = {}
        for r in rows:
            for k in cands:
                p, q = encode_pair(tok, r.text, r.response(k), cfg.suspect)
                key = (tuple(p), tuple(q))
                if key not in unique:
                    unique[key] = len(pairs)
                    pairs.append((p, q))
                index[(r.id, k)] = unique[key]
        nll = response_losses(model, tok, pairs, budget, log, f" {name}")
        if rows:
            flat = [nll[index[(r.id, k)]] for r in rows for k in cands]
            save_text_losses(out_dir / f"{name}.npz", rows, cands, loss_arrays(flat, len(rows), len(cands)))
        log(f"score: wrote {name}: {len(pairs)} distinct sequences ({time.time() - t0:.0f} s)")
        if is_adapter:
            base = model.unload()
        elif model is not base:
            del model
        torch.cuda.empty_cache()
