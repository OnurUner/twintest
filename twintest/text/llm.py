"""The language-model side of text TwinTest.

    load_lm          a causal LM and its tokenizer from $TWINTEST_MODELS_DIR or the hub (bf16, one GPU)
    load_trained     a trained suspect: the base model with its LoRA adapter, or a fully fine-tuned model
    prompt_ids       a prompt in the model's own chat format, generation prompt included
    sample           n sampled responses per prompt (the generator); returns text, token count, finished
    encode_pair      (prompt tokens, response tokens + end-of-turn) of one row: what is trained on and what is scored
    train_lora       LoRA fine-tuning on rows, in the row order of twintest.data.train_samples (the suspects)
    response_losses  per-token losses of responses given their prompts (the suspect's loss on each candidate)

Training and scoring use the same tokens: the prompt formatted with the suspect's chat template, then the response
text and the end-of-turn token. Batches are right-padded, so a response's loss does not depend on what else is in
its batch beyond floating-point rounding.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from twintest.paths import model_path


def load_lm(repo_id: str, device: str = "cuda", tokenizer_kwargs: dict | None = None,
            attn_implementation: str | None = None, revision: str | None = None):
    """A causal LM (bf16) and its tokenizer; a tokenizer without a pad token pads with its eos token.

    tokenizer_kwargs: extra options of the tokenizer (for example fix_mistral_regex for a Mistral-based model).
    attn_implementation: None keeps transformers' default (sdpa); "eager" is the choice for a model whose sdpa
    backward gives NaN gradients. revision: the hub revision of the model and its tokenizer (None: the default
    branch; a local copy in $TWINTEST_MODELS_DIR is used as it is)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = model_path(repo_id)
    hub = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(path, **(tokenizer_kwargs or {}), **hub)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    extra = {"attn_implementation": attn_implementation} if attn_implementation else {}
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, **extra, **hub).to(device)
    model.eval()
    return model, tok


def load_trained(base, folder: Path):
    """(model, is_adapter) of a trained model folder: the base model + its LoRA adapter, or a fully fine-tuned model
    (a folder with config.json and no adapter_config.json, saved in bf16 by train_lora with full_ft)."""
    if (folder / "adapter_config.json").exists():
        from peft import PeftModel

        return PeftModel.from_pretrained(base, folder), True
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16).to(base.device)
    model.eval()
    return model, False


def prompt_text(tok, prompt: str, template: dict, system: str | None = None) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **template)


def prompt_ids(tok, prompt: str, template: dict, system: str | None = None) -> list[int]:
    return tok(prompt_text(tok, prompt, template, system), add_special_tokens=False)["input_ids"]


def end_of_turn_id(tok, end_of_turn: str | None) -> int:
    """The token that closes an assistant turn: the configured one, else the tokenizer's eos token."""
    if end_of_turn is None:
        return tok.eos_token_id
    ids = tok(end_of_turn, add_special_tokens=False)["input_ids"]
    assert len(ids) == 1, f"end of turn {end_of_turn!r} is {len(ids)} tokens"
    return ids[0]


def encode_pair(tok, prompt: str, response: str, suspect: dict) -> tuple[list[int], list[int]]:
    """Prompt tokens and response tokens (text + end-of-turn), the response cut to fit suspect['max_length']."""
    p = prompt_ids(tok, prompt, suspect.get("template", {}), suspect.get("system"))
    r = tok(response, add_special_tokens=False)["input_ids"] + [end_of_turn_id(tok, suspect.get("end_of_turn"))]
    room = suspect["max_length"] - len(p)
    assert room > 0, f"prompt of {len(p)} tokens leaves no room under max_length {suspect['max_length']}"
    return p, r[:room]


# --------------------------------------------------------------------------------------------------------------------
# Sampling (the generator)
# --------------------------------------------------------------------------------------------------------------------
def stop_ids(model, tok) -> list[int]:
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    return sorted({int(e) for e in eos if e is not None} | {int(tok.eos_token_id)})


def generate_batch(model, tok, ids: list[list[int]], n: int, gen: dict, seed: int,
                   stops: list[int]) -> list[list[list[int]]]:
    """n sampled token sequences for each prompt of one batch (torch seed `seed` first). If the batch does not fit in
    GPU memory it is split in two halves, the second with seed + 7919: every draw of a prompt stays in one call."""
    batch = tok.pad({"input_ids": ids}, return_tensors="pt", padding=True).to(model.device)
    torch.manual_seed(seed)
    try:
        result = model.generate(**batch, do_sample=True, temperature=gen["temperature"], top_p=gen.get("top_p", 1.0),
                                top_k=gen.get("top_k", 0), min_p=gen.get("min_p") or None, repetition_penalty=1.0,
                                max_new_tokens=gen["max_new_tokens"], num_return_sequences=n,
                                pad_token_id=tok.pad_token_id, eos_token_id=stops)
    except torch.cuda.OutOfMemoryError:
        if len(ids) == 1:
            raise
        del batch
        torch.cuda.empty_cache()
        half = len(ids) // 2
        return (generate_batch(model, tok, ids[:half], n, gen, seed, stops)
                + generate_batch(model, tok, ids[half:], n, gen, seed + 7919, stops))
    new = result[:, batch["input_ids"].shape[1]:].tolist()
    return [new[i * n:(i + 1) * n] for i in range(len(ids))]


@torch.no_grad()
def sample(model, tok, prompts: list[str], n: int, gen: dict, seed: int, log=print,
           label: str = "") -> list[list[dict]]:
    """n sampled responses per prompt, in prompt order: [{"text", "n_tokens", "finished"}].

    Prompts go in batches of gen['batch_prompts'], longest first; before batch b the torch seed is seed + b. All n
    responses of a prompt are drawn in one call by the same procedure (num_return_sequences), so they are iid given
    the prompt and none of them is special. A response ends at the first stop token (not included in the text); it is
    `finished` if a stop token came before max_new_tokens.
    """
    template, system = gen.get("template", {}), gen.get("system")
    ids = [prompt_ids(tok, p, template, system) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -len(ids[i]))
    stops = stop_ids(model, tok)
    out: list[list[dict]] = [[] for _ in prompts]
    tok.padding_side = "left"
    bp = gen["batch_prompts"]
    t0 = time.time()
    n_batches = (len(order) + bp - 1) // bp
    for b in range(n_batches):
        idx = order[b * bp:(b + 1) * bp]
        seqs = generate_batch(model, tok, [ids[i] for i in idx], n, gen, seed + b, stops)
        for i, draws in zip(idx, seqs, strict=True):
            for seq in draws:
                cut = next((t for t, x in enumerate(seq) if x in stops), None)
                toks = seq if cut is None else seq[:cut]
                out[i].append({"text": tok.decode(toks, skip_special_tokens=False), "n_tokens": len(toks),
                               "finished": cut is not None})
        if (b + 1) % 5 == 0 or b + 1 == n_batches:
            log(f"sample{label}: batch {b + 1}/{n_batches} ({(time.time() - t0) / (b + 1):.1f} s/batch)")
    return out


# --------------------------------------------------------------------------------------------------------------------
# Batches of (prompt, response) pairs
# --------------------------------------------------------------------------------------------------------------------
def batch_tensors(pairs: list[tuple[list[int], list[int]]], pad_id: int, device) -> dict:
    """Right-padded inputs of several pairs and the positions that predict a response token.

    Right padding keeps every real token's attention row non-empty (a left-padded batch can give fully masked rows,
    whose NaN hidden states leaked into the summed training loss on the GPU). Position t predicts token t + 1, so
    the positions len(p) - 1 .. len(p) + len(r) - 2 of a row predict its response tokens.
    """
    T = max(len(p) + len(r) for p, r in pairs)
    ids = torch.full((len(pairs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(pairs), T), dtype=torch.long)
    pred = torch.zeros((len(pairs), T), dtype=torch.bool)
    for i, (p, r) in enumerate(pairs):
        seq = p + r
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, :len(seq)] = 1
        pred[i, len(p) - 1:len(p) + len(r) - 1] = True
    targets = torch.roll(ids, -1, dims=1)
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "pred": pred.to(device),
            "targets": targets.to(device), "lengths": [len(r) for _, r in pairs]}


def pred_logits(model, batch: dict) -> torch.Tensor:
    """float32 logits (response tokens x vocabulary) at the positions that predict a response token, flattened row by
    row. The output layer runs only on those positions."""
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = lm.get_decoder()(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                              use_cache=False).last_hidden_state
    return lm.get_output_embeddings()(hidden[batch["pred"]]).float()


def token_losses(model, batch: dict) -> torch.Tensor:
    """Per-token losses (natural log) of the response tokens of the batch, flattened row by row (len = sum of the
    response lengths)."""
    return F.cross_entropy(pred_logits(model, batch), batch["targets"][batch["pred"]], reduction="none")


def batches_by_budget(pairs: list[tuple[list[int], list[int]]], max_tokens: int, max_logits: int,
                      tiebreak_seed: int = 0) -> list[list[int]]:
    """Index batches, longest first (equal lengths in a seeded random order, so no candidate label comes first),
    with batch size x longest sequence <= max_tokens and the summed response length <= max_logits (the logits are
    response tokens x vocabulary)."""
    rand = np.random.default_rng(tiebreak_seed).permutation(len(pairs))
    order = sorted(range(len(pairs)), key=lambda i: (-(len(pairs[i][0]) + len(pairs[i][1])), rand[i]))
    out, cur, t_max, n_resp = [], [], 0, 0
    for i in order:
        t, length = len(pairs[i][0]) + len(pairs[i][1]), len(pairs[i][1])
        if cur and ((len(cur) + 1) * max(t_max, t) > max_tokens or n_resp + length > max_logits):
            out.append(cur)
            cur, t_max, n_resp = [], 0, 0
        cur.append(i)
        t_max, n_resp = max(t_max, t), n_resp + length
    if cur:
        out.append(cur)
    return out


@torch.no_grad()
def response_losses(model, tok, pairs: list[tuple[list[int], list[int]]], budget: dict, log=print,
                    label: str = "") -> list[np.ndarray]:
    """Per-token losses (float32) of every pair's response tokens, in input order."""
    out: list[np.ndarray | None] = [None] * len(pairs)
    batches = batches_by_budget(pairs, budget["max_tokens"], budget["max_logits"])
    t0 = time.time()
    for b, idx in enumerate(batches):
        batch = batch_tensors([pairs[i] for i in idx], tok.pad_token_id, model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
            flat = token_losses(model, batch)
        parts = torch.split(flat.cpu(), batch["lengths"])
        for i, v in zip(idx, parts, strict=True):
            out[i] = v.numpy().astype(np.float32)
        if (b + 1) % 50 == 0 or b + 1 == len(batches):
            log(f"score{label}: batch {b + 1}/{len(batches)} ({time.time() - t0:.0f} s)")
    return out


# --------------------------------------------------------------------------------------------------------------------
# LoRA fine-tuning (the suspects)
# --------------------------------------------------------------------------------------------------------------------
def train_lora(model, tok, pairs: list[tuple[list[int], list[int]]], epochs: list[list[int]], recipe: dict,
               lora_seed: int, folder: Path, info: dict, log=print, label: str = "", init_adapter: Path | None = None,
               full_ft: bool = False) -> None:
    """Train a LoRA adapter on `pairs` and save it with train_info.json and train_trace.npz in `folder`.

    epochs: per epoch, the pair indices in training order (a remainder smaller than one batch is dropped). One
    optimizer step = batch_size pairs, processed in micro-batches; the loss is the mean over the response tokens of the
    whole batch. AdamW, constant learning rate, gradient clipping, as for the image suspects.
    init_adapter: continue training that adapter (a fresh optimizer). full_ft: train every weight instead (fp32 master
    weights, lr recipe["full_ft_lr"]); the model is saved in bf16.
    """
    from peft import LoraConfig, PeftModel, get_peft_model

    bs, micro = recipe["batch_size"], recipe.get("micro_batch", recipe["batch_size"])
    assert bs % micro == 0
    torch.manual_seed(lora_seed)
    lr = recipe["lr"]
    if full_ft:
        model = model.float()
        for p in model.parameters():
            p.requires_grad_(True)
        lr = recipe["full_ft_lr"]
    elif init_adapter is not None:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        config = LoraConfig(r=recipe["lora_rank"], lora_alpha=recipe["lora_alpha"], lora_dropout=0.0,
                            target_modules="all-linear", task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=tuple(recipe["betas"]), eps=recipe["eps"],
                            weight_decay=recipe["weight_decay"])
    steps = [ep[s:s + bs] for ep in epochs for s in range(0, len(ep) // bs * bs, bs)]
    if recipe.get("max_steps") is not None:
        steps = steps[:recipe["max_steps"]]
    if not steps:
        log(f"[{label}] WARNING: no full batch of {bs} rows: the adapter stays at its initialization (= start model)")
    model.train()
    losses, t0 = [], time.time()
    for step, idx in enumerate(steps, 1):
        opt.zero_grad(set_to_none=True)
        n_tok = sum(len(pairs[i][1]) for i in idx)
        total = 0.0
        for m in range(0, bs, micro):
            batch = batch_tensors([pairs[i] for i in idx[m:m + micro]], tok.pad_token_id, model.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = token_losses(model, batch).sum() / n_tok
            if not torch.isfinite(loss):
                raise FloatingPointError(f"[{label}] non-finite loss at step {step}")
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, recipe["max_grad_norm"])
        opt.step()
        losses.append(total)
        if step % 25 == 0 or step == len(steps):
            log(f"[{label}] step {step}/{len(steps)} loss(last 50) {np.mean(losses[-50:]):.4f} "
                f"({(time.time() - t0) / step:.2f} s/step)")
    model.eval()
    folder.mkdir(parents=True, exist_ok=True)
    if full_ft:
        model.gradient_checkpointing_disable()
        model.to(torch.bfloat16).save_pretrained(folder)
    else:
        model.save_pretrained(folder)
    info = {**info, "optimizer_steps": len(steps), "samples": len(steps) * bs, "learning_rate": lr,
            "full_fine_tuning": full_ft, "init_adapter": str(init_adapter) if init_adapter else None,
            "mean_train_loss": float(np.mean(losses)) if losses else None, "train_seconds": round(time.time() - t0)}
    np.savez(folder / "train_trace.npz", loss=np.array(losses))
    (folder / "train_info.json").write_text(json.dumps(info, indent=1) + "\n")
    log(f"[{label}] saved {folder}")
