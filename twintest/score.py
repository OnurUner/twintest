"""Calibrated familiarity scores (Section II-B of the paper) and the loss tables they are computed from.

A loss table holds, for one model, the loss of every candidate of every prompt:

    losses[i, k, e]    prompt i, candidate k, evaluation e

Candidate 0 is the published sample; candidate k >= 1 is twin k. For a language model there is one evaluation: the
mean negative log-likelihood per answer token. For an image model the evaluations are the noise levels times the
noise draws (two levels and eight draws in the paper, so sixteen evaluations); the same noise is used for every
candidate of a prompt and for every model.

The calibrated score of a candidate (Eq. 1) is the mean loss of the reference models minus the loss of the suspect.
It is normalized across the candidates of a prompt within each evaluation and then averaged over the evaluations.
The test (test.py) normalizes these averages once more per prompt. Every step treats the candidates of a prompt
alike, which is what the exactness of the test rests on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

EPS = 1e-12  # added to the standard deviation: a prompt whose candidates all score the same gets all zeros


def normalize(x: np.ndarray, axis: int = 1) -> np.ndarray:
    """Zero mean and unit population variance across the candidates of each prompt (all zeros if they are equal)."""
    return (x - x.mean(axis, keepdims=True)) / (x.std(axis, keepdims=True) + EPS)


def calibrated_scores(suspect: np.ndarray, references: list[np.ndarray]) -> np.ndarray:
    """(n_prompts, n_candidates) calibrated scores of one suspect; higher = more familiar to the suspect.

    suspect and each element of references: losses of shape (n_prompts, n_candidates, n_evaluations), with the same
    prompts, candidates and evaluations. Eq. 1 is applied per evaluation, normalized across the candidates, and the
    normalized values are averaged over the evaluations.
    """
    reference = np.mean(references, axis=0)
    return normalize(reference - suspect).mean(2)


def raw_scores(suspect: np.ndarray) -> np.ndarray:
    """(n_prompts, n_candidates) scores from the suspect's loss alone, without reference models (an ablation)."""
    return normalize(-suspect).mean(2)


# --------------------------------------------------------------------------------------------------------------------
# Loss tables: outputs/<experiment>/losses/<model>.npz
# --------------------------------------------------------------------------------------------------------------------
def save_losses(path: Path, recipes: list, ks: list[int], losses: np.ndarray, settings: dict) -> None:
    """Write the loss table of one model.

    losses: (n_prompts, 1 + len(ks), n_evaluations) float64; candidate 0 is the published sample and candidate i is
    twin ks[i - 1]. settings: the `score` section of the experiment config (noise levels, noise seeds, order seed).
    For an image model the evaluations are ordered draw by draw: evaluation 2 d + q is noise level q of draw d.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, recipe_ids=np.array([r.id for r in recipes]), recipe_index=np.array([r.index for r in recipes]),
             splits=np.array([r.split for r in recipes]), candidates=np.array([0] + list(ks)),
             sigmas=np.array(settings["sigmas"], dtype=np.float64),
             sigma_grid=np.array(settings["sigma_grid"], dtype=np.float64),
             noise_seed=settings["noise_seed"], noise_draws=settings.get("noise_draws", 1),
             order_seed=settings["order_seed"], losses=losses)


def load_losses(path: Path) -> dict:
    """Every array of a loss table, by name."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def select(table: dict, ids: list[str], ks: list[int], key: str = "losses") -> np.ndarray:
    """The rows of the prompts `ids` and the columns [published, twin k for k in ks] of a loss table."""
    row = {str(r): n for n, r in enumerate(table["recipe_ids"])}
    col = {int(k): n for n, k in enumerate(table["candidates"])}
    rows = [row[i] for i in ids]
    cols = [col[0]] + [col[k] for k in ks]
    return table[key][rows][:, cols]


def split_ids(table: dict, split: str) -> list[str]:
    """The prompt ids of one split of a loss table: "A" = published prompts, "B" = unpublished prompts."""
    return [str(i) for i, s in zip(table["recipe_ids"], table["splits"], strict=True) if str(s) == split]
