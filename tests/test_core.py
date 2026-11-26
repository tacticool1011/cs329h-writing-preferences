from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose

from writing_preferences.core import (accuracy, choice_probability, fit_map,
                                      log_loss, posterior, utility)
from writing_preferences.evaluation import evaluate
from writing_preferences import synthetic
from writing_preferences.data import load_drafts
from writing_preferences.simulation import (Settings, calibration, context_diagnostic,
                                            evaluations_per_cell, generate, grid, tuner_for)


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
    settings = Settings(participants=4, order=5)

    def test_generation_is_reproducible_and_matches_the_design(self):
        first = generate(self.settings, np.random.default_rng(12))
        second = generate(self.settings, np.random.default_rng(12))
        assert_allclose(first.ds.labels, second.ds.labels)
        self.assertEqual((first.ds.learn.sum(), first.ds.test.sum()), (12, 20))

    def test_test_labels_do_not_affect_expected_predictions(self):
        study = generate(self.settings, np.random.default_rng(12))
        before = evaluate(study.ds, tuner_for(study, self.settings, 0),
                          true_probability=study.true_probability)
        study.ds.labels[:, study.ds.test] = 1 - study.ds.labels[:, study.ds.test]
        after = evaluate(study.ds, tuner_for(study, self.settings, 0),
                         true_probability=study.true_probability)
        for key in ("expected_delta_after_feedback", "expected_delta_before_feedback"):
            self.assertAlmostEqual(before[key], after[key])

    def test_calibration_selects_tau_and_reports_rates(self):
        report = calibration(self.settings, seed=1, trials=2, reference_trials=2, resamples=4)
        for name in ("after_feedback", "before_feedback"):
            self.assertTrue(0 <= report[name]["benefit_detection_rate"] <= 1)
            self.assertTrue(0 <= report[name]["approximate_interval_coverage"] <= 1)
        self.assertAlmostEqual(sum(report["selected_tau_share"].values()), 1)
        for record in report["records"]:
            self.assertLessEqual(record["after_interval"][0], record["after_interval"][1])

    def test_false_positive_rate_reported_when_writing_is_uninformative(self):
        null = calibration(replace(self.settings, writing_signal=0), seed=1, trials=2,
                           reference_trials=2, resamples=3)
        informative = calibration(self.settings, seed=1, trials=2, reference_trials=2, resamples=3)
        self.assertIsNotNone(null["after_feedback"]["false_positive_rate"])
        self.assertEqual(null["after_feedback"]["false_positive_rate"],
                         null["after_feedback"]["benefit_detection_rate"])
        self.assertIsNone(informative["after_feedback"]["false_positive_rate"])

    def test_parallel_run_matches_serial_run_and_counts_progress(self):
        counts = []
        options = dict(seed=2, trials=2, reference_trials=2, resamples=3)
        serial = grid(self.settings, [0.0, 0.8], [1.0], {"fixed_at_1": (1.0,)},
                      progress=counts.append, **options)
        parallel = grid(self.settings, [0.0, 0.8], [1.0], {"fixed_at_1": (1.0,)}, jobs=2, **options)
        self.assertEqual(sum(counts), 2 * evaluations_per_cell(2, 2, 3))
        for first, second in zip(serial, parallel):
            self.assertEqual(first["records"], second["records"])
            self.assertEqual(first["reference"], second["reference"])

    def test_writing_offset_shifts_written_length_only(self):
        plain = generate(self.settings, np.random.default_rng(5))
        shifted = generate(replace(self.settings, writing_offset=-1.0), np.random.default_rng(5))
        assert_allclose(shifted.ds.writing - plain.ds.writing,
                        np.tile([-1.0, 0, 0], (self.settings.participants, 1)), atol=1e-12)
        assert_allclose(shifted.ds.labels, plain.ds.labels)

    def test_grid_covers_offsets_and_reports_both_priors(self):
        cells = grid(self.settings, [0.0], [1.0], {"fixed_at_1": (1.0,)}, writing_offsets=[0.0, -1.0],
                     seed=2, trials=2, reference_trials=2, resamples=3)
        self.assertEqual([cell["writing_offset"] for cell in cells], [0.0, -1.0])
        for cell in cells:
            for name in ("after_feedback", "before_feedback",
                         "relative_after_feedback", "relative_before_feedback"):
                self.assertIn("effect", cell["reference"][name])
                self.assertTrue(0 <= cell[name]["harm_detection_rate"] <= 1)
                self.assertIsNotNone(cell[name]["false_positive_rate"])
            self.assertIn("relative_after_interval", cell["records"][0])
        # A gap shared by everyone leaves the relative prior's reference effect alone.
        self.assertAlmostEqual(cells[0]["reference"]["relative_after_feedback"]["effect"],
                               cells[1]["reference"]["relative_after_feedback"]["effect"], places=2)

    def test_prepared_drafts_are_used_as_stimuli(self):
        with tempfile.TemporaryDirectory() as folder:
            synthetic.write(folder, seed=3, participants=4)
            drafts = load_drafts(Path(folder) / "drafts.csv")
        study = generate(self.settings, np.random.default_rng(0), drafts)
        assert_allclose(study.ds.a, drafts.a)
        assert_allclose(study.ds.learn, drafts.learn)
        self.assertEqual(study.ds.pair_ids, drafts.pair_ids)

    def test_context_excess_loss_vanishes_without_context_effect(self):
        matched = context_diagnostic(count=1000, strength=0)
        mismatch = context_diagnostic(count=1000, strength=2)
        self.assertAlmostEqual(matched["representation_excess_log_loss"], 0, places=7)
        self.assertGreater(mismatch["representation_excess_log_loss"], 0.05)


if __name__ == "__main__":
    unittest.main()
