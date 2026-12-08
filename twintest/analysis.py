"""The last two stages of the pipeline: the dress-rehearsal check and the test.

    python run.py configs/<experiment>.yaml --stage check    -> outputs/<experiment>/check.json
    python run.py configs/<experiment>.yaml --stage test     -> outputs/<experiment>/tests.json and README.md

Both read the loss tables outputs/<experiment>/losses/<model>.npz (score.py) and the `test` section of the config:

    test:
      references: [reference_1, reference_2, reference_3]   # models whose mean loss calibrates the score
      candidates: [1, 2, 3, 4, 5]                           # twins compared with the published sample
      n_relabelings: 20000
      seed: 2026
      alpha: 0.001
      available_prompts: 1500                               # optional: caps the enlargement the check proposes

test     Every model that is neither the base model nor a reference is tested. A guilty model (or a real suspect) on
         the published prompts is a test that should flag it. An innocent model on the published prompts, and any
         model on the unpublished prompts, is a control test: a flag there is a false alarm.
check    The dress rehearsal of twintest/planning.py: every innocent model was trained on twin 6, so it is a guilty
         model for twin 6. It is tested with twin 6 treated as the published sample among seven candidates (twin 6
         and the six candidates) and must reach the required detection score.

The test can also be run directly on loss tables, without a config:

    python -m twintest.analysis --suspect losses/suspect.npz --references losses/ref_1.npz losses/ref_2.npz ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from twintest import planning
from twintest.score import calibrated_scores, load_losses, select, split_ids
from twintest.test import detection_score, relabeling_seed, twin_test

CANDIDATES = (1, 2, 3, 4, 5)
CHECK_TWIN = 6
SPLIT_NAMES = {"A": "published prompts", "B": "unpublished prompts"}


def score_matrix(suspect: dict, references: list[dict], split: str, candidates=CANDIDATES) -> np.ndarray:
    """(n_prompts, 1 + len(candidates)) calibrated scores of a suspect on one split, published sample first."""
    ids = split_ids(suspect, split)
    ks = list(candidates)
    return calibrated_scores(select(suspect, ids, ks), [select(r, ids, ks) for r in references])


def check_matrix(model: dict, references: list[dict], candidates=CANDIDATES) -> np.ndarray:
    """(n_prompts, 7) scores for the dress-rehearsal check: twin 6 first, then the published sample and twins 1-5."""
    ids = split_ids(model, "A")
    ks = list(candidates) + [CHECK_TWIN]
    order = [len(ks)] + list(range(len(ks)))  # the last column (twin 6) moves to the front
    return calibrated_scores(select(model, ids, ks)[:, order], [select(r, ids, ks)[:, order] for r in references])


def test_model(suspect: dict, references: list[dict], split: str = "A", candidates=CANDIDATES,
               n_relabelings: int = 20000, seed=0, alpha: float = 1e-3) -> dict:
    """The test of one suspect on one split: twin_test of its calibrated scores."""
    return twin_test(score_matrix(suspect, references, split, candidates), n_relabelings, seed, alpha)


def _tables(cfg) -> dict[str, dict]:
    folder = cfg.out_dir / "losses"
    return {name: load_losses(folder / f"{name}.npz") for name in cfg.models if (folder / f"{name}.npz").exists()}


def _references(cfg, tables: dict) -> list[dict]:
    names = cfg.test["references"]
    missing = [n for n in names if n not in tables]
    if missing:
        sys.exit(f"{cfg.name}: no loss table for the reference models {missing} (run --stage score first)")
    return [tables[n] for n in names]


def run_tests(cfg, log=print) -> dict:
    """Every test of an experiment; writes outputs/<experiment>/tests.json and README.md."""
    tables = _tables(cfg)
    references = _references(cfg, tables)
    t = cfg.test
    candidates = tuple(t.get("candidates", CANDIDATES))
    rows = []
    for name, spec in cfg.models.items():
        if spec.role in ("base", "reference") or name not in tables:
            continue
        for split in spec.score_on:
            if not split_ids(tables[name], split):
                continue
            kind = "test" if spec.role in ("guilty", "suspect") and split == "A" else "control"
            result = test_model(tables[name], references, split, candidates, t.get("n_relabelings", 20000),
                                relabeling_seed(t.get("seed", 0), cfg.name, name, split), t.get("alpha", 1e-3))
            rows.append({"model": name, "role": spec.role, "split": split, "kind": kind, **result})
            log(f"test: {name} on the {SPLIT_NAMES[split]}: z = {_fmt(result['z'])}, p = {result['p']:.2g}"
                f"{' (flagged)' if result['flagged'] else ''}")
    out = {"experiment": cfg.name, "references": list(t["references"]), "candidates": list(candidates),
           "n_relabelings": t.get("n_relabelings", 20000), "alpha": t.get("alpha", 1e-3), "tests": rows}
    (cfg.out_dir / "tests.json").write_text(json.dumps(out, indent=1) + "\n")
    (cfg.out_dir / "README.md").write_text(report(cfg, out))
    return out


def run_check(cfg, log=print) -> dict:
    """The dress-rehearsal check of an experiment; writes outputs/<experiment>/check.json."""
    tables = _tables(cfg)
    references = _references(cfg, tables)
    candidates = tuple(cfg.test.get("candidates", CANDIDATES))
    z = {}
    for name, spec in cfg.models.items():
        if spec.role == "innocent" and name in tables:
            z[name] = detection_score(check_matrix(tables[name], references, candidates))
            log(f"check: {name} with twin 6 as the published sample: z = {z[name]:.2f}")
    if not z:
        sys.exit(f"{cfg.name}: the check needs the loss tables of the innocent models, with twin 6 scored")
    n = len(split_ids(next(iter(tables[name] for name in z)), "A"))
    passed = planning.check_passes(list(z.values()))
    out = {"experiment": cfg.name, "n_prompts": n, "z": z, "z_required": planning.Z_REQUIRED, "passed": passed}
    if not passed:  # the count the enlargement rule asks for (at most test.available_prompts, if the config gives it)
        out["enlarge_to"] = planning.enlarged_count(n, min(z.values()), cfg.test.get("available_prompts"))
    log(f"check: {'passed' if passed else 'NOT passed'} (required z {planning.Z_REQUIRED})"
        + ("" if passed else f"; the enlargement rule asks for {out['enlarge_to']} published prompts"))
    (cfg.out_dir / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def _fmt(x, digits: int = 2) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def report(cfg, out: dict) -> str:
    """outputs/<experiment>/README.md: every test of the experiment in one table."""
    lines = [f"# {cfg.name}", "", cfg.description, "",
             f"Reference models: {', '.join(out['references'])}. Candidates: the published sample and twins "
             f"{', '.join(str(k) for k in out['candidates'])}. {out['n_relabelings']:,} relabelings; a model is "
             f"flagged when p <= {out['alpha']}.", "",
             "| Model | Role | Prompts | n | z | mu | p | Flagged |", "|---|---|---|---|---|---|---|---|"]
    for r in out["tests"]:
        lines.append(f"| {r['model']} | {r['role']} | {SPLIT_NAMES[r['split']]} | {r['n_prompts']} | {_fmt(r['z'])} "
                     f"| {_fmt(r['mu'], 3)} | {r['p']:.2g} | {'yes' if r['flagged'] else 'no'} |")
    lines += ["", "A flag on the published prompts says that the model trained on the published samples; a guilty "
              "model is expected to be flagged there. An innocent model, and any model on the unpublished prompts, "
              "is a control test: a flag there is a false alarm.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the test on loss tables (see twintest/score.py for their format).")
    ap.add_argument("--suspect", type=Path, required=True, help="the suspect's loss table (.npz)")
    ap.add_argument("--references", type=Path, nargs="+", required=True, help="the reference models' loss tables")
    ap.add_argument("--split", default="A", choices=("A", "B"), help="A: published prompts; B: unpublished prompts")
    ap.add_argument("--candidates", type=int, nargs="+", default=list(CANDIDATES), help="twins compared (1-5)")
    ap.add_argument("--relabelings", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1e-3)
    args = ap.parse_args(argv)
    result = test_model(load_losses(args.suspect), [load_losses(p) for p in args.references], args.split,
                        tuple(args.candidates), args.relabelings,
                        relabeling_seed(args.seed, args.suspect.stem, args.split), args.alpha)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
