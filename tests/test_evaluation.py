"""Methodology checks using tiny invented fixtures, never the project holdout."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import pandas as pd

from incidentflow.data import extract_text_base, make_split, prepare_training_data, validate_evaluation_data
from incidentflow.evaluate import run_evaluation
from incidentflow.train import DEFAULT_MODEL_PATH


def training_fixture() -> pd.DataFrame:
    rows = []
    for label in ("Alpha", "Beta"):
        for number in range(4):
            base = f"{label.lower()} familytoken{label.lower()}{number} incident"
            for prefix, suffix in (("Issue: ", ". Reboot did not help"),
                                   ("After reboot, ", ". It worked yesterday"),
                                   ("Please help: ", ". Please investigate")):
                rows.append({"description": prefix + base + suffix, "category": label})
    return pd.DataFrame(rows)


def evaluation_fixtures() -> tuple[pd.DataFrame, pd.DataFrame]:
    holdout = pd.DataFrame([
        {"case_id": "H1", "description": "A novelholdoutsentinel alpha observation", "category": "Alpha", "kind": "clean", "source": "fixture"},
        {"case_id": "H2", "description": "A novelholdoutsentinel beta observation", "category": "Beta", "kind": "typo", "source": "fixture"},
    ])
    diagnostics = pd.DataFrame([
        {"case_id": "D1", "description": "An ambiguousdiagnosticsentinel observation", "kind": "ambiguous", "candidate_categories": "Alpha|Beta", "note": "Two plausible categories", "source": "fixture"},
        {"case_id": "D2", "description": "Please compose a diagnosticsentinel poem", "kind": "out_of_domain", "candidate_categories": "", "note": "Not an incident", "source": "fixture"},
    ])
    return holdout, diagnostics


class DataValidationTests(unittest.TestCase):
    def test_cleaning_drops_exact_duplicates_and_empty_rows(self):
        raw = training_fixture()
        duplicate = raw.iloc[[0]].copy()
        duplicate["description"] = "  " + duplicate["description"] + "  "
        raw = pd.concat([raw, duplicate, pd.DataFrame([{"description": " ", "category": "Alpha"}])], ignore_index=True)
        cleaned = prepare_training_data(raw)
        self.assertEqual(len(cleaned), len(training_fixture()))
        self.assertFalse(cleaned["description"].duplicated().any())

    def test_conflicting_category_for_same_description_is_rejected(self):
        raw = training_fixture()
        conflicting = raw.iloc[[0]].copy()
        conflicting["category"] = "Beta"
        with self.assertRaisesRegex(ValueError, "conflicting categories"):
            prepare_training_data(pd.concat([raw, conflicting], ignore_index=True))

    def test_grouped_split_keeps_every_variant_in_one_partition(self):
        data = prepare_training_data(training_fixture())
        train, test, info = make_split(data, "grouped", 0.5, 3)
        self.assertEqual(set(train["category"]), {"Alpha", "Beta"})
        self.assertEqual(set(test["category"]), {"Alpha", "Beta"})
        self.assertFalse(set(train["description"].map(extract_text_base)) & set(test["description"].map(extract_text_base)))
        self.assertEqual(info["text_base_overlap"], 0)
        self.assertEqual(len(train) + len(test), len(data))
        again, _, _ = make_split(data, "grouped", 0.5, 3)
        self.assertEqual(list(train.index), list(again.index))

    def test_group_cannot_have_multiple_categories(self):
        data = training_fixture()
        data.loc[1, "category"] = "Beta"
        with self.assertRaisesRegex(ValueError, "text base has conflicting"):
            make_split(data, "grouped", 0.5, 3)

    def test_holdout_normalized_exact_overlap_is_rejected(self):
        data = training_fixture()
        holdout, diagnostics = evaluation_fixtures()
        holdout.loc[0, "description"] = "   ".join(data.loc[0, "description"].upper().split())
        with self.assertRaisesRegex(ValueError, "Normalized exact text overlap"):
            validate_evaluation_data(data, holdout, diagnostics)

    def test_holdout_new_wrapper_of_existing_base_is_rejected(self):
        data = training_fixture()
        holdout, diagnostics = evaluation_fixtures()
        holdout.loc[0, "description"] = "On the company laptop, " + extract_text_base(data.loc[0, "description"]) + ". A new suffix"
        with self.assertRaisesRegex(ValueError, "text base already present"):
            validate_evaluation_data(data, holdout, diagnostics)

    def test_unknown_holdout_or_diagnostic_labels_are_rejected(self):
        data = training_fixture()
        holdout, diagnostics = evaluation_fixtures()
        holdout.loc[0, "category"] = "Unknown"
        with self.assertRaisesRegex(ValueError, "unknown category"):
            validate_evaluation_data(data, holdout, diagnostics)
        holdout, diagnostics = evaluation_fixtures()
        diagnostics.loc[0, "candidate_categories"] = "Alpha|Unknown"
        with self.assertRaisesRegex(ValueError, "unknown candidate"):
            validate_evaluation_data(data, holdout, diagnostics)

    def test_diagnostics_cannot_claim_single_gold_for_ambiguity_or_ood(self):
        data = training_fixture()
        holdout, diagnostics = evaluation_fixtures()
        diagnostics.loc[0, "candidate_categories"] = "Alpha"
        with self.assertRaisesRegex(ValueError, "two or three distinct"):
            validate_evaluation_data(data, holdout, diagnostics)
        _, diagnostics = evaluation_fixtures()
        diagnostics.loc[1, "candidate_categories"] = "Alpha"
        with self.assertRaisesRegex(ValueError, "empty candidate"):
            validate_evaluation_data(data, holdout, diagnostics)


class EvaluationArtifactTests(unittest.TestCase):
    def test_app_model_cannot_be_overwritten(self):
        with self.assertRaisesRegex(ValueError, "must not replace"):
            run_evaluation(model_path=DEFAULT_MODEL_PATH)

    def test_registered_protocol_rejects_changed_inputs_before_fit(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            frames = (training_fixture(), *evaluation_fixtures())
            paths = [folder / name for name in ("training.csv", "holdout.csv", "diagnostics.csv")]
            for frame, path in zip(frames, paths):
                frame.to_csv(path, index=False)
            protocol = {"data_files": {
                name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for name, path in zip(("training", "holdout", "diagnostics"), paths)
            }, "primary_seed": 3, "test_size": 0.5, "sensitivity_seeds": [3, 5]}
            protocol_path = folder / "protocol.json"
            protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
            paths[1].write_text(paths[1].read_text() + "\n", encoding="utf-8")
            with patch("incidentflow.evaluate.PROTOCOL_PATH", protocol_path), patch("incidentflow.evaluate.build_pipeline") as builder:
                with self.assertRaisesRegex(ValueError, "Registered protocol hash mismatch"):
                    run_evaluation(*paths, folder / "reports", folder / "model.joblib",
                                   random_state=3, test_size=0.5, seeds=(3, 5))
                builder.assert_not_called()

    def test_fixture_workflow_saves_auditable_reports_without_fit_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            raw, (holdout, diagnostics) = training_fixture(), evaluation_fixtures()
            paths = [folder / name for name in ("training.csv", "holdout.csv", "diagnostics.csv")]
            for frame, path in zip((raw, holdout, diagnostics), paths):
                frame.to_csv(path, index=False)
            original_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
            report_dir, model_path = folder / "reports", folder / "grouped.joblib"
            report = run_evaluation(*paths, report_dir, model_path, random_state=3, test_size=0.5, seeds=(3, 5))
            self.assertEqual([hashlib.sha256(path.read_bytes()).hexdigest() for path in paths], original_hashes)
            self.assertEqual(report["splits"]["grouped"]["text_base_overlap"], 0)
            self.assertFalse(report["diagnostics"]["included_in_accuracy_f1"])
            self.assertEqual(report["results"]["grouped"]["holdout"]["n"], len(holdout))
            self.assertEqual(report["config"]["primary_seed"], 3)
            self.assertEqual(report["config"]["sensitivity_seeds"], [3, 5])
            persisted = json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["config"]["labels"], ["Alpha", "Beta"])
            scores = pd.read_csv(report_dir / "scores.csv")
            self.assertEqual(set(zip(scores["regime"], scores["dataset"])),
                             {("random", "internal"), ("grouped", "internal"), ("random", "holdout"), ("grouped", "holdout")})
            self.assertNotIn("diagnostics", set(scores["dataset"]))
            assignments = pd.read_csv(report_dir / "split_assignments.csv")
            self.assertTrue(assignments.groupby("text_base")["grouped_partition"].nunique().eq(1).all())
            fitted = joblib.load(model_path)
            vocabulary = fitted.named_steps["tfidf"].vocabulary_
            self.assertNotIn("novelholdoutsentinel", vocabulary)
            self.assertNotIn("ambiguousdiagnosticsentinel", vocabulary)
            test_bases = assignments.loc[assignments["grouped_partition"].eq("test"), "text_base"]
            for base in test_bases:
                self.assertNotIn(base.split()[1], vocabulary)
            self.assertEqual(list(pd.read_csv(report_dir / "sensitivity.csv")["seed"]), [3, 5])


if __name__ == "__main__":
    unittest.main()
