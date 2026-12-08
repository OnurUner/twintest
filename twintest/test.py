"""The exact permutation test (Section II-C of the paper).

Input: an (n_prompts, n_candidates) score matrix from score.py. Column 0 is the published sample and the other
columns are its twins. If the suspect has no information about which candidate of a prompt was published (H0), the
published sample is, in every prompt, a uniform random draw among the candidates, independently across prompts. The
test therefore compares the observed statistic with its values under random relabelings:

    T = sum over prompts of the published sample's normalized score        (the statistic)
    z = T / sqrt(n)                                                        (the detection score)
    mu = T / n                                                             (the average per-prompt signal)
    p = (1 + number of relabelings with T* >= T) / (1 + B)                 (the Monte Carlo p-value, Eq. 2)

Counting the observed assignment among the relabelings keeps the test exact for every number of relabelings B:
under H0, Pr(p <= alpha) <= alpha. With B = 20,000 the smallest p-value is 1 / 20,001.

    twin_test           one test: z, mu, p and the decision at level alpha
    multi_view_test     several score matrices of the same prompts (for example the candidates scored as published
                        and after a JPEG or resize step); the statistic is the largest z, with shared relabelings
    p_value_bound       an upper bound on the exact p-value over all relabelings; for a clearly guilty model it lies
                        far below 1 / (B + 1), the smallest Monte Carlo p-value
    relabeling_seed     a reproducible seed for the relabelings of a named test
    rank_sum_test, share_beaten, published_rank
                        rank-based summaries of the same comparison
"""

from __future__ import annotations

import math
import zlib
from functools import cache

import numpy as np

from twintest.score import normalize

TIES = 1e-12  # a relabeling whose statistic is this close to the observed one counts as a tie (against the suspect)
BLOCK = 2000  # relabelings drawn at a time (memory only: the random stream does not depend on it)


def relabeling_seed(seed: int, *names: str) -> list[int]:
    """Seed of the relabelings of one test: [seed, CRC-32 of "name1:name2:..."].

    Naming the test (for example the experiment, the model and the split) gives every test its own relabelings and
    the same ones wherever it is computed.
    """
    return [seed, zlib.crc32(":".join(names).encode())]


def detection_score(scores: np.ndarray) -> float:
    """z = T / sqrt(n). Under H0 it has mean 0 and variance at most 1 for any number of prompts."""
    return float(normalize(scores)[:, 0].sum() / np.sqrt(len(scores)))


def published_rank(scores: np.ndarray) -> np.ndarray:
    """(n_prompts,) rank of the published sample among the candidates: 1 = the most familiar; ties count against it."""
    return 1 + (scores[:, 1:] >= scores[:, :1]).sum(1)


def share_beaten(scores: np.ndarray, digits: int | None = 3) -> float:
    """Share of (prompt, twin) pairs in which the published sample scores higher (1/2 is expected under H0)."""
    share = float((scores[:, :1] > scores[:, 1:]).mean())
    if digits is None:
        return share
    return round(share, digits)


@cache
def _rank_sum_distribution(n: int, n_candidates: int) -> np.ndarray:
    """Exact distribution of the sum of n independent ranks uniform on 1..n_candidates (index k = sum n + k)."""
    pmf = np.array([1.0])
    for _ in range(n):
        pmf = np.convolve(pmf, np.ones(n_candidates) / n_candidates)
    return pmf


def rank_sum_test(scores: np.ndarray) -> float:
    """Exact p-value of the published samples' rank sum (rank 1 = the most familiar; ties count against them).

    A second exact test on the same exchangeability: it uses only the rank of the published sample in each prompt.
    The blind check (blindcheck.py) reports it beside the permutation test.
    """
    n, n_candidates = scores.shape
    observed = int(published_rank(scores).sum())
    return float(_rank_sum_distribution(n, n_candidates)[: observed - n + 1].sum())


def _null_statistics(z: np.ndarray, n_relabelings: int, rng: np.random.Generator) -> np.ndarray:
    """(n_relabelings,) T* of random relabelings: each draws one candidate per prompt uniformly at random."""
    n, n_candidates = z.shape
    rows = np.arange(n)[None]
    out = []
    for start in range(0, n_relabelings, BLOCK):
        position = rng.integers(0, n_candidates, (min(BLOCK, n_relabelings - start), n))
        out.append(z[rows, position].sum(1))
    return np.concatenate(out)


def permutation_p_value(scores: np.ndarray, n_relabelings: int, seed) -> float:
    """The one-sided Monte Carlo p-value of Eq. 2. `seed` is anything numpy.random.default_rng accepts."""
    z = normalize(scores)
    observed = z[:, 0].sum()
    null = _null_statistics(z, n_relabelings, np.random.default_rng(seed))
    return float((1 + (null >= observed - TIES).sum()) / (1 + n_relabelings))


def twin_test(scores: np.ndarray, n_relabelings: int = 20000, seed=0, alpha: float = 1e-3) -> dict:
    """Run the test on one score matrix.

    Returns the number of prompts and candidates, the detection score z, the per-prompt signal mu, the p-value, the
    decision `flagged` (p <= alpha) and the share of prompts in which the published sample ranks first (1 /
    n_candidates is expected under H0). A matrix in which every prompt's candidates score the same carries no
    information: z and mu are None, p is 1.
    """
    n, n_candidates = scores.shape
    out = {"n_prompts": int(n), "n_candidates": int(n_candidates), "n_relabelings": int(n_relabelings),
           "alpha": alpha}
    if np.all(scores == scores[:, :1]):
        return out | {"z": None, "mu": None, "p": 1.0, "flagged": False, "rank1_share": None}
    z = detection_score(scores)
    p = permutation_p_value(scores, n_relabelings, seed)
    return out | {"z": z, "mu": z / math.sqrt(n), "p": p, "flagged": bool(p <= alpha),
                  "rank1_share": float((published_rank(scores) == 1).mean())}


def multi_view_test(views: dict[str, np.ndarray], n_relabelings: int = 200000, seed=0, alpha: float = 1e-3) -> dict:
    """One exact test over several views of the same prompts and candidates.

    views[name] is the (n_prompts, n_candidates) score matrix of the candidates scored in that view, each with its
    own reference models. The statistic is the largest detection score over the views. Every relabeling draws one
    candidate per prompt and applies it in all views, so the dependence between the views stays inside the null
    distribution and the p-value is exact.
    """
    names = list(views)
    if not names:
        raise ValueError("a multi-view test needs at least one view")
    z = {name: normalize(np.asarray(views[name], dtype=np.float64)) for name in names}
    shapes = {x.shape for x in z.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"every view needs the same (n_prompts, n_candidates) shape, got {shapes}")
    n, n_candidates = next(iter(shapes))
    root = math.sqrt(n)
    z_view = {name: float(z[name][:, 0].sum() / root) for name in names}
    observed = max(z_view.values())
    rng = np.random.default_rng(seed)
    rows = np.arange(n)[None]
    hits = 0
    for start in range(0, n_relabelings, BLOCK):
        position = rng.integers(0, n_candidates, (min(BLOCK, n_relabelings - start), n))
        null = np.max([z[name][rows, position].sum(1) for name in names], axis=0) / root
        hits += int((null >= observed - TIES).sum())
    p = (1 + hits) / (1 + n_relabelings)
    return {"n_prompts": int(n), "n_candidates": int(n_candidates), "n_relabelings": int(n_relabelings),
            "alpha": alpha, "views": names, "z_per_view": z_view, "z": observed,
            "strongest_view": max(z_view, key=z_view.get), "p": p, "flagged": bool(p <= alpha)}


def p_value_bound(scores: np.ndarray) -> float:
    """log10 of an upper bound on the exact p-value (the share of ALL relabelings with T* >= T).

    Under a relabeling the prompts contribute independently, so for every lambda > 0
        Pr(T* >= T) <= exp(-lambda T) * product over prompts of mean over candidates of exp(lambda s),
    and the bound is the minimum over lambda (a Chernoff bound). It shows how far below the Monte Carlo floor
    1 / (B + 1) the exact p-value of a clearly guilty model lies. The result is at most 0.
    """
    s = normalize(scores)
    t = float(s[:, 0].sum())

    def f(lam: float) -> float:
        return -lam * t + float(np.log(np.exp(lam * s).mean(1)).sum())

    low, high = 0.0, 8.0  # f is convex in lambda and f(0) = 0
    for _ in range(200):
        a, b = low + (high - low) / 3, high - (high - low) / 3
        if f(a) < f(b):
            high = b
        else:
            low = a
    return min(0.0, f((low + high) / 2)) / math.log(10)
