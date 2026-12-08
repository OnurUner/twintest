"""The calibrated score, the permutation test and the planning rules."""

import math
import unittest

import numpy as np

from twintest import planning
from twintest.score import calibrated_scores, normalize, raw_scores
from twintest.test import (
    detection_score,
    multi_view_test,
    p_value_bound,
    permutation_p_value,
    published_rank,
    rank_sum_test,
    relabeling_seed,
    share_beaten,
    twin_test,
)


def planted(n: int, m: int, shift: float, seed: int) -> np.ndarray:
    """Scores of n prompts and m candidates with `shift` added to the published sample (column 0)."""
    scores = np.random.default_rng(seed).normal(size=(n, m))
    scores[:, 0] += shift
    return scores


class Scores(unittest.TestCase):
    def test_normalize_gives_zero_mean_and_unit_variance_per_prompt(self):
        """Every prompt's candidates have mean 0 and population variance 1 after normalization."""
        z = normalize(np.random.default_rng(0).normal(3.0, 5.0, size=(50, 6)))
        np.testing.assert_allclose(z.mean(1), 0, atol=1e-12)
        np.testing.assert_allclose(z.std(1), 1, atol=1e-9)

    def test_identical_candidates_normalize_to_zero(self):
        """A prompt whose candidates all score the same gets all zeros, not a division by zero."""
        z = normalize(np.full((3, 6), 2.5))
        self.assertTrue(np.all(z == 0))

    def test_calibrated_score_is_reference_mean_minus_suspect(self):
        """Eq. 1 per evaluation, normalized across candidates, averaged over evaluations."""
        rng = np.random.default_rng(1)
        suspect, refs = rng.normal(size=(20, 6, 4)), [rng.normal(size=(20, 6, 4)) for _ in range(3)]
        expected = normalize(np.mean(refs, axis=0) - suspect).mean(2)
        np.testing.assert_array_equal(calibrated_scores(suspect, refs), expected)
        self.assertEqual(calibrated_scores(suspect, refs).shape, (20, 6))

    def test_scores_do_not_depend_on_candidate_order(self):
        """Permuting the candidates permutes the scores: no candidate is treated differently."""
        rng = np.random.default_rng(2)
        suspect, refs = rng.normal(size=(15, 6, 2)), [rng.normal(size=(15, 6, 2)) for _ in range(2)]
        order = [3, 0, 5, 1, 4, 2]
        np.testing.assert_allclose(calibrated_scores(suspect[:, order], [r[:, order] for r in refs]),
                                   calibrated_scores(suspect, refs)[:, order], atol=1e-12)

    def test_lower_loss_means_higher_score(self):
        """A candidate the suspect finds easier than the references do scores higher."""
        suspect = np.ones((4, 6, 1))
        suspect[:, 0, 0] = 0.5
        scores = calibrated_scores(suspect, [np.ones((4, 6, 1))])
        self.assertTrue(np.all(scores[:, 0] > scores[:, 1:].max(1)))
        self.assertTrue(np.all(raw_scores(suspect)[:, 0] > 0))


class Test(unittest.TestCase):
    def test_detection_score_is_the_normalized_sum(self):
        """z = T / sqrt(n) and mu = T / n."""
        scores = planted(100, 6, 0.5, 3)
        t = normalize(scores)[:, 0].sum()
        r = twin_test(scores, 500, seed=1)
        self.assertAlmostEqual(detection_score(scores), t / 10, places=12)
        self.assertAlmostEqual(r["mu"], t / 100, places=12)

    def test_guilty_scores_reach_the_floor_and_are_flagged(self):
        """A strong signal gives the smallest possible p-value, 1 / (B + 1)."""
        r = twin_test(planted(300, 6, 1.5, 4), 2000, seed=2)
        self.assertEqual(r["p"], 1 / 2001)
        self.assertTrue(r["flagged"])
        self.assertGreater(r["z"], 10)

    def test_p_value_counts_the_observed_assignment(self):
        """The p-value is a multiple of 1 / (B + 1) and never zero."""
        p = permutation_p_value(planted(40, 6, 0.0, 5), 99, seed=3)
        self.assertAlmostEqual(p * 100, round(p * 100), places=9)
        self.assertGreaterEqual(p, 1 / 100)

    def test_false_alarm_rate_stays_below_the_level(self):
        """Under H0 (a random published position) the share of p <= 0.05 is about 0.05, not above."""
        rng = np.random.default_rng(6)
        hits = 0
        for i in range(400):
            scores = rng.normal(size=(30, 6))
            position = rng.integers(0, 6, 30)  # the published sample is a uniform draw among the candidates
            rows = np.arange(30)
            scores[rows, 0], scores[rows, position] = scores[rows, position].copy(), scores[rows, 0].copy()
            hits += permutation_p_value(scores, 199, seed=[7, i]) <= 0.05
        self.assertLess(hits / 400, 0.09)

    def test_same_seed_same_relabelings(self):
        """A named test gets the same p-value wherever it is computed; another name gives other relabelings."""
        scores = planted(60, 6, 0.2, 8)
        seed = relabeling_seed(2026, "experiment", "model", "A")
        self.assertEqual(seed, relabeling_seed(2026, "experiment", "model", "A"))
        self.assertEqual(relabeling_seed(2026, "a", "b"), [2026, 809608712])
        self.assertEqual(permutation_p_value(scores, 999, seed), permutation_p_value(scores, 999, seed))
        self.assertNotEqual(seed, relabeling_seed(2026, "experiment", "model", "B"))

    def test_uninformative_scores(self):
        """If every prompt's candidates score the same, the test reports p = 1 and no detection score."""
        r = twin_test(np.ones((10, 6)), 100)
        self.assertEqual((r["z"], r["p"], r["flagged"]), (None, 1.0, False))

    def test_ranks(self):
        """Rank 1 is the most familiar candidate; the rank-sum test agrees with the permutation test in direction."""
        scores = planted(200, 6, 2.0, 9)
        self.assertGreater((published_rank(scores) == 1).mean(), 0.5)
        self.assertGreater(share_beaten(scores), 0.8)
        self.assertLess(rank_sum_test(scores), 1e-6)
        self.assertGreater(rank_sum_test(planted(200, 6, 0.0, 10)), 1e-4)

    def test_multi_view_with_one_view_is_the_plain_statistic(self):
        """With a single view the multi-view statistic is the detection score of that view."""
        scores = planted(80, 6, 0.4, 11)
        r = multi_view_test({"original": scores}, 500, seed=4)
        self.assertAlmostEqual(r["z"], detection_score(scores), places=12)

    def test_multi_view_takes_the_strongest_view(self):
        """The statistic is the largest z over the views, and the relabelings are shared between them."""
        weak, strong = planted(120, 6, 0.1, 12), planted(120, 6, 1.0, 13)
        r = multi_view_test({"weak": weak, "strong": strong}, 1000, seed=5)
        self.assertEqual(r["strongest_view"], "strong")
        self.assertAlmostEqual(r["z"], detection_score(strong), places=12)
        self.assertTrue(r["flagged"])
        with self.assertRaises(ValueError):
            multi_view_test({"a": weak, "b": strong[:50]}, 100)

    def test_p_value_bound(self):
        """The bound is at most 1 (log10 <= 0) and far below the Monte Carlo floor for a clearly guilty model."""
        self.assertLessEqual(p_value_bound(planted(100, 6, 0.0, 14)), 0.0)
        self.assertLess(p_value_bound(planted(300, 6, 1.5, 15)), -20)


class Planning(unittest.TestCase):
    def test_required_score(self):
        """Phi^-1(0.999) + Phi^-1(0.998) rounds to the paper's 5.968."""
        self.assertAlmostEqual(planning.z_required(), 5.968, places=3)

    def test_planned_counts_of_the_paper(self):
        """Pilot signals of the eight image settings give the n_plan column of Table I."""
        pilot = {0.6539485860248566: (131, 205), 0.19850199734944124: (1413, 2208), 0.35209617888779116: (449, 702),
                 0.6509504390868679: (132, 207), 0.29454881219620094: (642, 1004), 0.3695452583188831: (408, 638),
                 0.28623565326117745: (680, 1063), 0.1795808235957236: (1726, 2697)}
        for mu, (n_0, n_plan) in pilot.items():
            self.assertEqual(planning.planned_prompts(mu), {"n_0": n_0, "n_plan": n_plan})

    def test_floor_and_no_signal(self):
        """Never fewer than 100 prompts; no finite count without a positive pilot signal."""
        self.assertEqual(planning.planned_prompts(5.0)["n_0"], 100)
        self.assertEqual(planning.planned_prompts(0.0), {"n_0": None, "n_plan": None})
        self.assertIsNone(planning.required_prompts(-0.1))

    def test_prompt_count(self):
        """n is n_plan rounded up to a multiple of 12, at most the prompts available."""
        self.assertEqual(planning.prompt_count(205, 1500), 216)
        self.assertEqual(planning.prompt_count(max(1004, 1063), 1500), 1068)  # two settings share one dataset
        self.assertEqual(planning.prompt_count(702, 1500), 708)
        self.assertEqual(planning.prompt_count(2697, 1500), 1500)

    def test_check_and_enlargement(self):
        """A check score of 5.20 at 708 prompts enlarges the count to 1,464 (the paper's one enlargement)."""
        self.assertFalse(planning.check_passes([5.195763454222462, 19.6]))
        self.assertTrue(planning.check_passes([5.968, 7.0]))
        self.assertEqual(planning.enlarged_count(708, 5.195763454222462, 1500), 1464)
        self.assertEqual(planning.enlarged_count(708, -1.0, 1500), 1500)
        self.assertEqual(planning.enlarged_count(216, 4.0), 756)  # no limit: 216 (7.46 / 4)^2 = 751.3, in twelves
        self.assertEqual(planning.enlarged_count(708, 3.0, 1490), 1490)  # never more than the prompts available
        self.assertIsNone(planning.enlarged_count(100, 0.0))

    def test_detection_probability(self):
        """A model whose mean score is the required one is flagged with probability 0.998."""
        n = 400
        mu = planning.z_required() / math.sqrt(n)
        self.assertAlmostEqual(planning.detection_probability(mu, n), 0.998, places=6)


if __name__ == "__main__":
    unittest.main()
