import unittest

import numpy as np
from numpy.testing import assert_allclose

from writing_preferences.core import (accuracy, choice_probability, fit_map,
                                      log_loss, posterior, utility)
from writing_preferences.simulation import (Settings, bootstrap_interval,
                                            context_diagnostic, evaluate, generate,
                                            population_center)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(100)
        self.a, self.b = self.rng.normal(scale=0.5, size=(2, 12, 3))
        self.theta = np.array([0.2, -0.3, 0.5])
        self.y = self.rng.binomial(1, choice_probability(self.a, self.b, self.theta))

    def test_probability_matches_utilities_and_side_swap(self):
        p = choice_probability(self.a, self.b, self.theta, beta=1.7)
        expected = 1 / (1 + np.exp(-1.7 * (utility(self.a, self.theta)
                                           - utility(self.b, self.theta))))
        assert_allclose(p, expected)
        assert_allclose(p + choice_probability(self.b, self.a, self.theta, 1.7), 1)

    def test_empty_data_recovers_prior(self):
        empty = np.empty((0, 3))
        dist = posterior(empty, empty, [], self.theta, tau=0.7)
        assert_allclose(dist.mean, self.theta, atol=1e-12)
        covariance = np.einsum("ij,i,ik->jk", dist.nodes - dist.mean,
                               dist.weights, dist.nodes - dist.mean)
        assert_allclose(covariance, np.eye(3) * 0.7**2, atol=1e-12)
        self.assertAlmostEqual(dist.log_evidence, 0)
        self.assertAlmostEqual(float(dist.predict(self.theta, self.theta)), 0.5)
        assert_allclose(fit_map(empty, empty, [], self.theta), self.theta)

    def test_quadrature_against_independent_monte_carlo(self):
        dist = posterior(self.a, self.b, self.y, np.zeros(3), order=21)
        draws = self.rng.normal(size=(150000, 3))
        logits = np.einsum("ij,kj->ik", self.a - self.b, draws)
        logits -= 0.5 * np.sum(self.a**2 - self.b**2, axis=1)[:, None]
        likelihood = np.exp((self.y[:, None] * logits - np.logaddexp(0, logits)).sum(axis=0))
        assert_allclose(dist.mean, np.average(draws, axis=0, weights=likelihood), atol=0.015)

    def test_predictive_convergence_and_map_stationarity(self):
        coarse = posterior(self.a, self.b, self.y, self.theta, order=15)
        fine = posterior(self.a, self.b, self.y, self.theta, order=25)
        assert_allclose(coarse.predict(self.a, self.b), fine.predict(self.a, self.b), atol=2e-4)
        point = fit_map(self.a, self.b, self.y, self.theta)
        gradient = (np.einsum("ij,i->j", self.a - self.b,
                             choice_probability(self.a, self.b, point) - self.y)
                    + point - self.theta)
        assert_allclose(gradient, 0, atol=1e-5)

    def test_side_swap_preserves_posterior(self):
        forward = posterior(self.a, self.b, self.y, self.theta)
        reverse = posterior(self.b, self.a, 1 - self.y, self.theta)
        assert_allclose(forward.weights, reverse.weights, atol=1e-14)

    def test_metrics_and_invalid_inputs(self):
        self.assertAlmostEqual(log_loss([0.5, 0.5], [0, 1]), np.log(2))
        self.assertEqual(accuracy([0.5, 0.8, 0.2], [1, 1, 0]), 2.5 / 3)
        with self.assertRaises(ValueError):
            posterior(self.a, self.b, self.y, self.theta, tau=0)
        with self.assertRaises(ValueError):
            posterior(self.a, self.b, np.full(12, 2), self.theta)


class SimulationTests(unittest.TestCase):
    def test_generation_and_evaluation_are_reproducible(self):
        settings = Settings(participants=4, order=7)
        first = generate(settings, np.random.default_rng(12))
        second = generate(settings, np.random.default_rng(12))
        assert_allclose(first.labels, second.labels)
        result = evaluate(first, settings)
        self.assertEqual(len(result["conditions"]), 4)
        self.assertTrue(np.isfinite(result["delta"]))

    def test_population_excludes_all_copies_of_evaluated_person(self):
        settings = Settings(participants=4, order=7)
        study = generate(settings, np.random.default_rng(12))
        weights = np.array([5, 1, 2, 0])
        before = population_center(study, settings, weights, exclude=0)
        study.labels[0] = 1 - study.labels[0]
        after = population_center(study, settings, weights, exclude=0)
        assert_allclose(before, after)

    def test_test_labels_do_not_affect_expected_predictions(self):
        settings = Settings(participants=4, order=7)
        study = generate(settings, np.random.default_rng(12))
        before = evaluate(study, settings)["expected_delta"]
        study.labels[:, settings.learn:] = 1 - study.labels[:, settings.learn:]
        self.assertAlmostEqual(before, evaluate(study, settings)["expected_delta"])

    def test_bootstrap_refits_and_returns_finite_interval(self):
        settings = Settings(participants=4, order=5)
        study = generate(settings, np.random.default_rng(12))
        interval, _ = bootstrap_interval(study, settings, np.random.default_rng(10), 4)
        self.assertTrue(np.all(np.isfinite(interval)))
        self.assertLessEqual(interval[0], interval[1])

    def test_context_excess_loss_vanishes_without_context_effect(self):
        matched = context_diagnostic(count=1000, strength=0)
        mismatch = context_diagnostic(count=1000, strength=2)
        self.assertAlmostEqual(matched["representation_excess_log_loss"], 0, places=7)
        self.assertGreater(mismatch["representation_excess_log_loss"], 0.05)


if __name__ == "__main__":
    unittest.main()
