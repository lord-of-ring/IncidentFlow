"""Selection and isolation checks on invented fixtures, never the real holdout."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from incidentflow.compare import (
    CANDIDATE_ORDER, DEFAULT_MODEL_PATH, GROUPED_MODEL_PATH, STAGE2_REPORT_DIR,
    TIE_ORDER, candidate_declarations, make_cv_folds, run_comparison, select_candidate,
)
from incidentflow.data import extract_text_base, make_split


def training_fixture():
    rows = []
    for label in ("Alpha", "Beta"):
        for number in range(6):
            base = f"{label.lower()} familysentinel{label.lower()}{number} incident"
            for prefix, suffix in (("Issue: ", ". Reboot did not help"),
                                   ("After reboot, ", ". It worked yesterday"),
                                   ("Please help: ", ". Please investigate")):
                rows.append({"description": prefix + base + suffix, "category": label})
    return pd.DataFrame(rows)


def evaluation_fixtures():
    holdout = pd.DataFrame([
        {"case_id": "F1", "description": "A whollyunseenholdoutmarker alpha event", "category": "Alpha", "kind": "clean", "source": "fixture"},
        {"case_id": "F2", "description": "A whollyunseenholdoutmarker beta event", "category": "Beta", "kind": "clean", "source": "fixture"},
        {"case_id": "F3", "description": "A separate alpha event with a typoo", "category": "Alpha", "kind": "typo", "source": "fixture"},
        {"case_id": "F4", "description": "A separate beta event with an erorr", "category": "Beta", "kind": "typo", "source": "fixture"},
    ])
    diagnostics = pd.DataFrame([
        {"case_id": "D1", "description": "An ambiguousdiagnosticmarker event", "kind": "ambiguous", "candidate_categories": "Alpha|Beta", "note": "Two plausible categories", "source": "fixture"},
        {"case_id": "D2", "description": "Please compose a diagnosticmarker poem", "kind": "out_of_domain", "candidate_categories": "", "note": "Not an incident", "source": "fixture"},
    ])
    return holdout, diagnostics


def write_fixture_files(folder):
    frames = (training_fixture(), *evaluation_fixtures())
    paths = [folder / name for name in ("training.csv", "holdout.csv", "diagnostics.csv")]
    for frame, path in zip(frames, paths):
        frame.to_csv(path, index=False)
    return paths


def write_protocol(folder, paths):
    protocol = {
        "data_files": {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                       for name, path in zip(("training", "holdout", "diagnostics"), paths)},
        "primary_seed": 3, "test_size": 0.25, "n_splits": 2,
        "candidate_declarations": candidate_declarations(3), "tie_order": list(TIE_ORDER),
    }
    destination = folder / "protocol.json"
    destination.write_text(json.dumps(protocol), encoding="utf-8")
    return destination


class GroupedCVTests(unittest.TestCase):
    def test_cv_validates_every_outer_training_group_and_row_once(self):
        data = training_fixture()
        outer_train, outer_test, _ = make_split(data, "grouped", 0.25, 3)
        folds = make_cv_folds(outer_train, 2, 3)
        all_validation = []
        for train, validation, info in folds:
            self.assertFalse(set(train.index) & set(validation.index))
            self.assertFalse(set(train["description"].map(extract_text_base)) &
                             set(validation["description"].map(extract_text_base)))
            self.assertFalse((set(train.index) | set(validation.index)) & set(outer_test.index))
            self.assertEqual(set(train["category"]), {"Alpha", "Beta"})
            self.assertEqual(set(validation["category"]), {"Alpha", "Beta"})
            self.assertEqual(info["text_base_overlap"], 0)
            all_validation.extend(validation.index)
        self.assertEqual(sorted(all_validation), sorted(outer_train.index))
        self.assertEqual(len(all_validation), len(set(all_validation)))
        repeated = make_cv_folds(outer_train, 2, 3)
        self.assertEqual([list(validation.index) for _, validation, _ in folds],
                         [list(validation.index) for _, validation, _ in repeated])

    def test_cv_rejects_insufficient_groups_or_conflicting_group_labels(self):
        with self.assertRaisesRegex(ValueError, "at least n_splits"):
            make_cv_folds(training_fixture(), 7, 3)
        inconsistent = training_fixture()
        inconsistent.loc[1, "category"] = "Beta"
        with self.assertRaisesRegex(ValueError, "conflicting categories"):
            make_cv_folds(inconsistent, 2, 3)


class CandidateSelectionTests(unittest.TestCase):
    def scores(self):
        means = {"dummy": 0.1, "word_logreg": 0.6, "word_svc": 0.8, "char_svc": 0.7}
        return pd.DataFrame([{"model": model, "fold": fold, "f1_macro": means[model]}
                             for model in CANDIDATE_ORDER for fold in (1, 2)])

    def test_only_cv_scores_select_candidate(self):
        scores = self.scores()
        scores["outer_f1_macro"] = scores["model"].map(lambda model: 1.0 if model == "dummy" else 0.0)
        scores["holdout_f1_macro"] = scores["model"].map(lambda model: 1.0 if model == "char_svc" else 0.0)
        self.assertEqual(select_candidate(scores), "word_svc")
        scores["outer_f1_macro"] = 1 - scores["outer_f1_macro"]
        scores["holdout_f1_macro"] = 1 - scores["holdout_f1_macro"]
        self.assertEqual(select_candidate(scores), "word_svc")

    def test_equal_unrounded_cv_scores_follow_predeclared_tie_order(self):
        scores = self.scores()
        scores["f1_macro"] = 0.5
        self.assertEqual(select_candidate(scores), "word_logreg")

    def test_missing_or_duplicate_folds_cannot_enter_selection(self):
        scores = self.scores()
        with self.assertRaisesRegex(ValueError, "same two or more"):
            select_candidate(scores.drop(index=0))
        with self.assertRaisesRegex(ValueError, "Duplicate model/fold"):
            select_candidate(pd.concat([scores, scores.iloc[[0]]]))


class ComparisonProtocolTests(unittest.TestCase):
    def test_changed_frozen_input_is_rejected_before_model_factory(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            paths = write_fixture_files(folder)
            protocol = write_protocol(folder, paths)
            paths[1].write_text(paths[1].read_text() + "\n", encoding="utf-8")
            with patch("incidentflow.compare.build_candidates") as factory:
                with self.assertRaisesRegex(ValueError, "protocol hash mismatch"):
                    run_comparison(*paths, folder / "reports", folder / "selected.joblib",
                                   protocol, 3, 0.25, 2)
                factory.assert_not_called()

    def test_changed_selection_configuration_is_rejected_before_model_factory(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            paths = write_fixture_files(folder)
            protocol = write_protocol(folder, paths)
            with patch("incidentflow.compare.build_candidates") as factory:
                with self.assertRaisesRegex(ValueError, "configuration mismatch: n_splits"):
                    run_comparison(*paths, folder / "reports", folder / "selected.joblib",
                                   protocol, 3, 0.25, 3)
                factory.assert_not_called()

    def test_previous_models_and_reports_are_protected_before_any_input_read(self):
        for path in (DEFAULT_MODEL_PATH, GROUPED_MODEL_PATH):
            with self.assertRaisesRegex(ValueError, "cannot replace"):
                run_comparison(model_path=path)
        with self.assertRaisesRegex(ValueError, "stage-2"):
            run_comparison(report_dir=STAGE2_REPORT_DIR)


class ComparisonArtifactTests(unittest.TestCase):
    def test_fixture_workflow_uses_shared_folds_and_never_fits_holdout_or_outer_test_in_cv(self):
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (DEFAULT_MODEL_PATH, GROUPED_MODEL_PATH) if path.is_file()}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            paths = write_fixture_files(folder)
            protocol = write_protocol(folder, paths)
            input_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
            outer_train, outer_test, _ = make_split(training_fixture(), "grouped", 0.25, 3)
            holdout, diagnostics = evaluation_fixtures()
            fitted = []
            original_fit = Pipeline.fit

            def observed_fit(pipeline, descriptions, categories, **kwargs):
                result = original_fit(pipeline, descriptions, categories, **kwargs)
                fitted.append({"texts": set(descriptions),
                               "analyzer": pipeline.named_steps["tfidf"].analyzer,
                               "vocabulary": set(pipeline.named_steps["tfidf"].vocabulary_)})
                return result

            with patch.object(Pipeline, "fit", observed_fit):
                report = run_comparison(*paths, folder / "reports", folder / "selected.joblib",
                                        protocol, 3, 0.25, 2)
            for fit in fitted[:len(CANDIDATE_ORDER) * 2]:
                self.assertTrue(fit["texts"].issubset(set(outer_train["description"])))
                self.assertFalse(fit["texts"] & set(outer_test["description"]))
                self.assertFalse(fit["texts"] & set(holdout["description"]))
                self.assertFalse(fit["texts"] & set(diagnostics["description"]))
                if fit["analyzer"] == "word":
                    excluded = set(outer_train["description"]) - fit["texts"]
                    for text in excluded | set(outer_test["description"]):
                        self.assertNotIn(extract_text_base(text).split()[1], fit["vocabulary"])
            for fit in fitted:
                self.assertFalse(fit["texts"] & set(holdout["description"]))
                self.assertFalse(fit["texts"] & set(diagnostics["description"]))
                if fit["analyzer"] == "word":
                    self.assertNotIn("whollyunseenholdoutmarker", fit["vocabulary"])
                    self.assertNotIn("ambiguousdiagnosticmarker", fit["vocabulary"])
            self.assertEqual([hashlib.sha256(path.read_bytes()).hexdigest() for path in paths], input_hashes)
            self.assertTrue(report["selection"]["locked_before_outer_and_holdout"])
            self.assertTrue(report["data"]["protocol"]["applied"])
            self.assertEqual(report["holdout"]["selected"]["n"], len(holdout))
            self.assertFalse(report["diagnostics"]["included_in_accuracy_f1"])
            reports = folder / "reports"
            scores = pd.read_csv(reports / "cv_scores.csv")
            for model in CANDIDATE_ORDER:
                self.assertEqual(list(scores.loc[scores["model"].eq(model), "fold"]), [1, 2])
            assignments = pd.read_csv(reports / "split_assignments.csv")
            self.assertTrue(assignments.groupby("text_base")["outer_partition"].nunique().eq(1).all())
            train_assignments = assignments.loc[assignments["outer_partition"].eq("train")]
            self.assertTrue(train_assignments.groupby("text_base")["cv_fold"].nunique().eq(1).all())
            self.assertTrue(assignments.loc[assignments["outer_partition"].eq("test"), "cv_fold"].isna().all())
            predictions = pd.read_csv(reports / "cv_predictions.csv")
            self.assertEqual(len(predictions), len(outer_train))
            self.assertTrue(predictions[[f"{model}_prediction" for model in CANDIDATE_ORDER]].notna().all().all())
            final_model = joblib.load(folder / "selected.joblib")
            final_predictions = pd.read_csv(reports / "holdout_predictions.csv")
            self.assertEqual(final_model.predict(holdout["description"]).tolist(),
                             final_predictions["selected_prediction"].tolist())
            self.assertEqual(report["selection"]["model_id"], select_candidate(scores))
            for name in ("summary", "outer_predictions", "errors", "confusion_pairs", "diagnostics_predictions"):
                pd.read_csv(reports / f"{name}.csv")
            persisted = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["config"]["labels"], ["Alpha", "Beta"])
        self.assertEqual({path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before}, before)


if __name__ == "__main__":
    unittest.main()
