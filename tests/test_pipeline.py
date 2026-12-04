import contextlib
import copy
import csv
import io
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
from numpy.testing import assert_allclose

from writing_preferences import llm_rater, synthetic
from writing_preferences.analyze import run
from writing_preferences.data import DesignError, load
from writing_preferences.diagnostics import fit, model_design, repeat_agreement, representation
from writing_preferences.evaluation import bootstrap, evaluate
from writing_preferences.priors import Tuner, pooled_center


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        synthetic.write(cls.folder.name, seed=3, participants=6)
        cls.ds = load(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_loading_shapes_and_standardization(self):
        ds = self.ds
        self.assertTrue(ds.info["synthetic"])
        self.assertEqual((ds.learn.sum(), ds.test.sum()), (12, 20))
        self.assertEqual(ds.labels.shape, (6, 32))
        drafts = np.concatenate([ds.a, ds.b])
        assert_allclose(drafts.mean(axis=0), 0, atol=1e-12)
        assert_allclose(drafts.std(axis=0), 1, atol=1e-12)
        self.assertFalse(np.isnan(ds.labels).any())
        assert_allclose((~np.isnan(ds.repeats)).sum(axis=1), 4)
        self.assertFalse((~np.isnan(ds.repeats[:, ds.learn])).any())
        self.assertGreater(ds.info["rater_agreement"]["formality"]["pearson"], 0.5)

    def test_design_is_checked(self):
        self.assertEqual(self.ds.info["design_deviations"], [])
        with tempfile.TemporaryDirectory() as folder:
            synthetic.write(folder, seed=3, participants=4, emails=2)
            with self.assertRaises(DesignError):
                load(folder)
            deviations = load(folder, strict=False).info["design_deviations"]
            self.assertEqual(len(deviations), 4)
            self.assertIn("2 emails", deviations[0])

    def test_repeat_separation_is_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            synthetic.write(folder, seed=3, participants=4)
            path = Path(folder) / "choices.csv"
            with open(path, newline="") as handle:
                rows = list(csv.DictReader(handle))
            person = [row for row in rows if row["participant"] == "S01"]
            repeat = next(row for row in person if row["presentation"] == "2")
            first = next(row for row in person if row["pair_id"] == repeat["pair_id"]
                         and row["presentation"] == "1")
            close = next(row for row in person if int(row["position"]) == int(first["position"]) + 3)
            self.assertFalse(any(row["pair_id"] == close["pair_id"] and row["presentation"] == "2"
                                 for row in person))
            repeat["position"], close["position"] = close["position"], repeat["position"]
            with open(path, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(DesignError, "after 2 other questions"):
                load(folder)

    def test_learning_and_test_scenarios_must_differ(self):
        with tempfile.TemporaryDirectory() as folder:
            synthetic.write(folder, seed=3, participants=4)
            path = Path(folder) / "drafts.csv"
            path.write_text(path.read_text().replace("test_scenario_1", "learn_scenario_1"))
            with self.assertRaisesRegex(DesignError, "learning and test pairs share"):
                load(folder)

    def test_tuning_split_and_tie_preference(self):
        tuner = Tuner(self.ds, order=5)
        self.assertEqual((tuner.fit.sum(), tuner.validate.sum()), (8, 4))
        self.assertFalse((tuner.validate & self.ds.test).any())
        self.assertEqual(tuner.grid[0], (1.0, 1.0))

    def test_own_data_and_test_labels_cannot_affect_own_settings(self):
        tuner = Tuner(self.ds, order=5)
        weights = np.ones(6)
        tau, beta, scores = tuner.select(weights, 0)
        center = pooled_center(self.ds, np.array([0, 1, 1, 1, 1, 1.0]), beta)
        changed = copy.deepcopy(self.ds)
        changed.labels[0] = 1 - changed.labels[0]          # the evaluated person's answers
        changed.labels[:, changed.test] = 1 - changed.labels[:, changed.test]  # everyone's test answers
        changed.writing[0] += 5
        again = Tuner(changed, order=5)
        assert_allclose(again.select(weights, 0)[2], scores)
        assert_allclose(pooled_center(changed, np.array([0, 1, 1, 1, 1, 1.0]), beta), center)

    def test_evaluation_and_bootstrap(self):
        tuner = Tuner(self.ds, order=5)
        result = evaluate(self.ds, tuner)
        loss = result["per_participant"]["log_loss"]
        self.assertTrue(np.isfinite(loss).all())
        self.assertAlmostEqual(result["delta_after_feedback"], np.mean(loss[:, 3] - loss[:, 2]))
        # A duplicated participant counts twice, and an absent one is not scored.
        weighted = evaluate(self.ds, tuner, np.array([2, 1, 1, 1, 1, 0]))
        self.assertTrue(np.isnan(weighted["per_participant"]["log_loss"][5]).all())
        interval = bootstrap(self.ds, tuner, resamples=4, seed=1)["delta_after_feedback_interval"]
        self.assertLessEqual(interval[0], interval[1])

    def test_relative_prior_ignores_a_gap_shared_by_everyone(self):
        before = evaluate(self.ds, Tuner(self.ds, order=5))
        shifted = copy.deepcopy(self.ds)
        shifted.writing[:, 0] -= 1.5    # everyone writes shorter emails
        after = evaluate(shifted, Tuner(shifted, order=5))
        first, second = before["per_participant"], after["per_participant"]
        # The whole relative arm, tuning included, is unchanged.
        assert_allclose(first["log_loss"][:, 4:], second["log_loss"][:, 4:])
        assert_allclose(first["relative_tau_beta"], second["relative_tau_beta"])
        self.assertAlmostEqual(before["relative_delta_after_feedback"],
                               after["relative_delta_after_feedback"])
        # The proposal's writing prior does move.
        self.assertFalse(np.allclose(first["log_loss"][:, [1, 3]], second["log_loss"][:, [1, 3]]))

    def test_relative_tuning_leaves_the_proposal_selection_alone(self):
        tuner = Tuner(self.ds, order=5)
        alone = tuner.select(np.ones(6), 0)
        both = tuner.select_both(np.ones(6), 0)
        self.assertEqual(alone[:2], both["proposal"][:2])
        assert_allclose(alone[2], both["proposal"][2])
        self.assertEqual(len(both["relative"][2]), len(tuner.grid))

    def test_relative_prior_is_reported_with_intervals(self):
        tuner = Tuner(self.ds, order=5)
        result = evaluate(self.ds, tuner)
        loss = result["per_participant"]["log_loss"]
        self.assertEqual(loss.shape[1], 8)
        self.assertAlmostEqual(result["relative_delta_after_feedback"],
                               np.mean(loss[:, 7] - loss[:, 6]))
        self.assertAlmostEqual(result["relative_delta_before_feedback"],
                               np.mean(loss[:, 5] - loss[:, 4]))
        intervals = bootstrap(self.ds, tuner, resamples=4, seed=1)
        for key in ("delta_after_feedback", "relative_delta_after_feedback",
                    "delta_before_feedback", "relative_delta_before_feedback"):
            self.assertLessEqual(*intervals[f"{key}_interval"])

    def test_synthetic_writing_offset_shows_up_in_the_data_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            synthetic.write(folder, seed=3, participants=6, writing_offset=-1.5)
            shifted = load(folder).info["writing_centers_on_draft_scale"]["mean"]
        plain = self.ds.info["writing_centers_on_draft_scale"]["mean"]
        self.assertLess(shifted["log_words"], plain["log_words"] - 1)
        self.assertAlmostEqual(shifted["formality"], plain["formality"], delta=0.5)

    def test_flexible_model_contains_ideal_point_model(self):
        a, b = self.ds.a, self.ds.b
        ideal, _, _ = model_design(a, b, "ideal_point")
        flexible, _, _ = model_design(a, b, "flexible")
        w, s = np.array([0.4, -0.7, 0.2]), 1.3
        assert_allclose(np.einsum("ij,j->i", ideal, np.append(w, s)),
                        np.einsum("ij,j->i", flexible, np.append(w, [-s / 2] * 3)))

    def test_diagnostic_fit_recovers_known_ideal_point(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(2, 4000, 3))
        x, target, bounds = model_design(a, b, "ideal_point")
        truth = np.array([0.5, -0.4, 0.3, 1.0])
        y = rng.binomial(1, 1 / (1 + np.exp(-np.einsum("ij,j->i", x, truth))))
        assert_allclose(fit(x, y, target, bounds, penalty=1.0), truth, atol=0.1)

    def test_representation_and_repeat_reports(self):
        report = representation(self.ds)
        for model in ("ideal_point", "flexible"):
            inside = report[model]["in_sample_log_loss"]["mean"]
            outside = report[model]["excluded_pair_log_loss"]["mean"]
            self.assertLess(inside, outside)
        self.assertLess(report["ideal_point"]["excluded_pair_log_loss"]["mean"], np.log(2))
        self.assertEqual(sum(entry["pairs"] for entry in
                             report["ideal_point_by_scenario_exploratory"].values()), 32)
        repeats = repeat_agreement(self.ds, resamples=200)
        self.assertEqual(repeats["repeat_answers"], 24)
        self.assertGreaterEqual(repeats["assumption_dependent_match_probability"], repeats["agreement"])

    def test_repeat_agreement_counts(self):
        ds = copy.deepcopy(self.ds)
        ds.repeats[:] = np.nan
        ds.repeats[0, 12:16] = ds.labels[0, 12:16]
        ds.repeats[1, 12:14] = 1 - ds.labels[1, 12:14]
        self.assertAlmostEqual(repeat_agreement(ds, resamples=50)["agreement"], 4 / 6)

    def test_missing_table_is_named(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaisesRegex(FileNotFoundError, "drafts.csv not found"):
                load(empty)

    def test_rater_comparison_from_saved_tables(self):
        with tempfile.TemporaryDirectory() as copy_folder:
            for name in ("drafts.csv", "writing.csv"):
                (Path(copy_folder) / name).write_bytes((Path(self.folder.name) / name).read_bytes())
            report = llm_rater.agreement(llm_rater.compare(Path(self.folder.name), Path(copy_folder)))
            self.assertEqual(report["formality"]["texts"], 64 + 3 * 6)
            assert_allclose(report["warmth"]["model_mean_vs_human_mean_pearson"], 1)
            self.assertEqual(report["warmth"]["mean_absolute_difference"], 0)
            rows = (Path(copy_folder) / "drafts.csv").read_text().splitlines()
            (Path(copy_folder) / "drafts.csv").write_text("\n".join(rows[:1] + rows[2:] + rows[1:2]) + "\n")
            with self.assertRaisesRegex(ValueError, "different texts"):
                llm_rater.compare(Path(self.folder.name), Path(copy_folder))

    def test_missing_report_names_the_command(self):
        with warnings.catch_warnings():  # older matplotlib versions warn while importing
            warnings.simplefilter("ignore")
            from writing_preferences import plots
        missing = Path(self.folder.name) / "no_report.json"
        with self.assertRaisesRegex(SystemExit, "Create it with: make-it"):
            plots.read_report(missing, "make-it")
        with contextlib.redirect_stderr(io.StringIO()) as note:
            self.assertIsNone(plots.read_report(missing, "make-it", optional=True))
        self.assertIn("make-it", note.getvalue())

    def test_full_report_runs_and_is_labeled_synthetic(self):
        report = run(self.folder.name, order=5, check_order=7, resamples=3)
        self.assertTrue(report["data"]["synthetic"])
        self.assertEqual(len(report["primary"]["conditions"]), 4)
        self.assertEqual(len(report["settings"]["validation_pairs"]), 4)


if __name__ == "__main__":
    unittest.main()
