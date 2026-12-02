"""Serving and source-only review checks using invented fixtures only."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from incidentflow.predict import load_model, predict_incident, validate_description
from incidentflow.prepare_demo import prepare_demo, register_review_protocol, select_review_threshold
from incidentflow.triage import (
    GATE_PARAMETERS, IT_CONTEXT_TERMS, POLICY_VERSION, RuntimeBundle,
    file_sha256, load_runtime, runtime_fingerprint, triage_incident,
)
from incidentflow.train import PROJECT_ROOT


SAMPLE = "My corporate VPN cannot establish a tunnel"


class FakeVectorizer:
    def __init__(self, empty=False):
        self.empty = empty

    def transform(self, texts):
        return csr_matrix(np.zeros((len(texts), 1)) if self.empty else np.ones((len(texts), 1)))


class FakeModel:
    def __init__(self, margin=1.0, empty=False, unknown=False):
        self.margin, self.calls = margin, 0
        self.classes_ = np.array(["Network", "Unknown" if unknown else "VPN"])
        self.named_steps = {"tfidf": FakeVectorizer(empty)}

    def predict(self, texts):
        self.calls += 1
        return np.array([self.classes_[1]] * len(texts))

    def decision_function(self, texts):
        return np.array([[0.1, 0.1 + self.margin]] * len(texts))


def fake_bundle(model=None, valid=True, enabled=True):
    return RuntimeBundle(
        model or FakeModel(),
        {"auto_recommendation_enabled": enabled, "margin_threshold": 0.5 if enabled else None},
        {"model_id": "fixture", "model_version": "fixture-v1"}, valid, [],
    )


def source_fixture():
    rows = []
    for label, core in (("VPN", "vpn tunnel"), ("Network", "network router")):
        for number in range(4):
            base = f"{core} familysentinel{label.lower()}{number} connection fails"
            for prefix, suffix in (("Issue: ", ". Reboot did not help"),
                                   ("After reboot, ", ". It worked yesterday")):
                rows.append({"description": prefix + base + suffix, "category": label, "source": "fixture"})
    return pd.DataFrame(rows)


def fitted_fixture():
    data = source_fixture()
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LinearSVC(random_state=3)),
    ]).fit(data["description"], data["category"])


def write_runtime_assets(folder):
    model_path, policy_path, metadata_path = [folder / name for name in ("model.joblib", "policy.json", "metadata.json")]
    model = fitted_fixture()
    joblib.dump(model, model_path)
    digest = file_sha256(model_path)
    policy = {
        "schema_version": 1, "policy_version": POLICY_VERSION, "model_id": "fixture",
        "model_sha256": digest, "auto_recommendation_enabled": True, "margin_threshold": 0.01,
        "gate_parameters": dict(GATE_PARAMETERS), "it_context_terms": list(IT_CONTEXT_TERMS),
    }
    metadata = {
        "schema_version": 1, "model_sha256": digest, "model_id": "fixture",
        "model_name": "Fixture SVM", "model_version": "fixture-v1",
        "classes": list(model.classes_), "training_rows": 16,
        "benchmark": {"n": 4, "accuracy": 0.5, "f1_macro": 0.5, "note": "Fixture only"},
    }
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return model_path, policy_path, metadata_path


def write_preparation_inputs(folder):
    data_path, model_path, comparison_path, protocol_path = [
        folder / name for name in ("source.csv", "model.joblib", "comparison.json", "protocol.json")
    ]
    source_fixture().to_csv(data_path, index=False)
    joblib.dump(fitted_fixture(), model_path)
    comparison = {
        "selected_model_sha256": file_sha256(model_path), "selection": {"model_id": "word_svc"},
        "data": {"inputs": {"training": {"sha256": file_sha256(data_path)}}},
        "holdout": {"selected": {"n": 4, "accuracy": 0.5, "f1_macro": 0.5}},
    }
    comparison_path.write_text(json.dumps(comparison), encoding="utf-8")
    return data_path, model_path, comparison_path, protocol_path


def register_fixture(paths):
    return register_review_protocol(*paths, random_state=3, n_splits=2, target_accuracy=0.9,
                                    min_accepted=2, min_accepted_bases=2)


class TriageDecisionTests(unittest.TestCase):
    def test_strong_verified_in_domain_case_gets_a_recommendation(self):
        result = triage_incident(SAMPLE, fake_bundle())
        self.assertEqual(result["status"], "recommended")
        self.assertEqual(result["category"], "VPN")
        self.assertEqual(result["assignment_group"], "Remote Access")
        self.assertEqual(result["review_reasons"], [])
        self.assertIsInstance(result["signals"]["margin"], float)

    def test_weak_margin_and_exact_tie_are_reviewed(self):
        for gap in (0.1, 0.0):
            with self.subTest(gap=gap):
                result = triage_incident(SAMPLE, fake_bundle(FakeModel(margin=gap)))
                self.assertEqual(result["status"], "needs_review")
                self.assertIsNone(result["category"])
                self.assertEqual(result["assignment_group"], "Service Desk")
                self.assertIn("close_categories", [item["code"] for item in result["review_reasons"]])

    def test_manual_override_keeps_only_a_provisional_suggestion(self):
        result = triage_incident(SAMPLE, fake_bundle(), force_review=True)
        self.assertEqual(result["status"], "needs_review")
        self.assertIsNone(result["category"])
        self.assertEqual(result["suggested_category"], "VPN")
        self.assertIn("manual_requested", [item["code"] for item in result["review_reasons"]])

    def test_invalid_or_disabled_profile_cannot_recommend(self):
        for bundle in (fake_bundle(valid=False), fake_bundle(enabled=False)):
            result = triage_incident(SAMPLE, bundle)
            self.assertEqual(result["status"], "needs_review")
            self.assertEqual(result["assignment_group"], "Service Desk")

    def test_input_gates_review_without_running_classifier(self):
        samples = ["qwerty asdfgh zxczxc", "Please revise my annual leave schedule",
                   "Не работает корпоративная почта", "VPN"]
        for text in samples:
            with self.subTest(text=text):
                model = FakeModel()
                result = triage_incident(text, fake_bundle(model))
                self.assertEqual(result["status"], "needs_review")
                self.assertIsNone(result["suggested_category"])
                self.assertEqual(result["alternatives"], [])
                self.assertEqual(model.calls, 0)

    def test_unknown_category_or_zero_vector_cannot_recommend(self):
        for model, reason in ((FakeModel(unknown=True), "unknown_category"),
                              (FakeModel(empty=True), "no_model_features")):
            result = triage_incident(SAMPLE, fake_bundle(model))
            self.assertEqual(result["status"], "needs_review")
            self.assertIn(reason, [item["code"] for item in result["review_reasons"]])

    def test_input_validation_rejects_empty_non_string_and_excessive_text(self):
        for text in (None, 42, "   ", "x" * 5001):
            with self.subTest(value=repr(text)[:40]):
                with self.assertRaises(ValueError):
                    validate_description(text)
                with self.assertRaises(ValueError):
                    triage_incident(text, fake_bundle())


class RuntimeAssetTests(unittest.TestCase):
    def test_loads_verified_model_bound_assets_and_raw_api_stays_compatible(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_runtime_assets(Path(temporary))
            bundle = load_runtime(*paths)
            self.assertTrue(bundle.policy_valid)
            self.assertEqual(bundle.metadata["model_id"], "fixture")
            raw = predict_incident(SAMPLE, bundle.model)
            self.assertEqual(set(raw), {"category", "assignment_group"})
            self.assertEqual(raw["category"], "VPN")

    def test_stale_policy_or_unverified_metadata_degrades_to_review(self):
        for broken in ("policy", "metadata"):
            with self.subTest(broken=broken), tempfile.TemporaryDirectory() as temporary:
                paths = write_runtime_assets(Path(temporary))
                index = 1 if broken == "policy" else 2
                data = json.loads(paths[index].read_text())
                data["model_sha256"] = "0" * 64
                paths[index].write_text(json.dumps(data), encoding="utf-8")
                bundle = load_runtime(*paths)
                self.assertFalse(bundle.policy_valid)
                self.assertTrue(bundle.warnings)
                if broken == "metadata":
                    self.assertEqual(bundle.metadata, {})
                self.assertEqual(triage_incident(SAMPLE, bundle)["status"], "needs_review")

    def test_missing_corrupt_or_nonfinite_policy_is_not_an_app_exception(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_runtime_assets(Path(temporary))
            policy_path = paths[1]
            for text in (None, "not-json", json.dumps({"schema_version": 1, "margin_threshold": float("nan")})):
                if text is None:
                    policy_path.unlink()
                else:
                    policy_path.write_text(text, encoding="utf-8")
                self.assertFalse(load_runtime(*paths).policy_valid)

    def test_malformed_display_metadata_disables_recommendations(self):
        malformed = [
            {"training_rows": "bad"}, {"training_rows": True}, {"training_source": ["source", 12]},
            {"benchmark": {"n": "bad"}}, {"benchmark": {"n": -2}},
            {"benchmark": {"f1_macro": "bad"}}, {"benchmark": {"accuracy": float("inf")}},
            {"benchmark": {"f1_macro": 1.5}},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_runtime_assets(Path(temporary))
            verified = json.loads(paths[2].read_text(encoding="utf-8"))
            for fields in malformed:
                with self.subTest(fields=fields):
                    paths[2].write_text(json.dumps({**verified, **fields}), encoding="utf-8")
                    bundle = load_runtime(*paths)
                    self.assertEqual(bundle.metadata, {})
                    self.assertFalse(bundle.policy_valid)
                    self.assertEqual(triage_incident(SAMPLE, bundle)["status"], "needs_review")

    def test_model_loading_reports_missing_corrupt_wrong_type_and_unfitted_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.joblib"
            with self.assertRaises(FileNotFoundError):
                load_model(path)
            path.write_bytes(b"not a fitted model")
            with self.assertRaisesRegex(ValueError, "Cannot load a fitted classifier"):
                load_model(path)
            for artifact in ({"model": "wrong"}, Pipeline([("tfidf", TfidfVectorizer()), ("classifier", LinearSVC())])):
                joblib.dump(artifact, path)
                with self.assertRaisesRegex(ValueError, "Cannot load a fitted classifier"):
                    load_model(path)

    def test_content_fingerprint_changes_when_same_path_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_runtime_assets(Path(temporary))
            initial = runtime_fingerprint(*paths)
            paths[1].write_text("{}", encoding="utf-8")
            self.assertNotEqual(initial, runtime_fingerprint(*paths))

    def test_cli_raw_and_triage_modes_use_the_requested_fixture_assets(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_runtime_assets(Path(temporary))
            command = [sys.executable, "-m", "incidentflow.predict", SAMPLE, "--model", str(paths[0])]
            environment = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1251"}
            raw = subprocess.run(command + ["--raw"], capture_output=True, text=True, encoding="utf-8", check=True, env=environment)
            self.assertEqual(set(json.loads(raw.stdout)), {"category", "assignment_group"})
            routed = subprocess.run(command + ["--policy", str(paths[1]), "--metadata", str(paths[2]), "--manual-review"],
                                    capture_output=True, text=True, encoding="utf-8", check=True, env=environment)
            result = json.loads(routed.stdout)
            self.assertEqual(result["status"], "needs_review")
            self.assertEqual(result["assignment_group"], "Service Desk")
            self.assertIn({"code": "manual_requested", "message": "Вы выбрали ручную проверку обращения."},
                          result["review_reasons"])


class ReviewThresholdTests(unittest.TestCase):
    def test_threshold_uses_complete_ties_and_lowest_feasible_candidate(self):
        data = pd.DataFrame({"margin": [1.0, 1.0, 0.8, 0.8, 0.7],
                             "correct": [True, True, True, True, False],
                             "eligible": [True] * 5, "text_base": list("abcde")})
        selected, curve = select_review_threshold(data, 0.9, 3, 2)
        self.assertEqual(selected["margin_threshold"], 0.8)
        self.assertEqual(selected["accepted_rows"], 4)
        self.assertEqual(selected["accepted_distinct_bases"], 4)
        self.assertEqual(curve.loc[curve["margin_threshold"].eq(0.8), "accepted_rows"].iloc[0], 4)

    def test_many_wrappers_of_one_base_do_not_meet_base_support(self):
        data = pd.DataFrame({"margin": [1.0] * 50, "correct": [True] * 50,
                             "eligible": [True] * 50, "text_base": ["one base"] * 50})
        selected, _ = select_review_threshold(data, 0.9, 40, 10)
        self.assertFalse(selected["auto_recommendation_enabled"])
        self.assertIsNone(selected["margin_threshold"])

    def test_no_feasible_positive_margin_is_explicitly_manual_only(self):
        data = pd.DataFrame({"margin": [0.0, 0.2, 0.3], "correct": [True, False, False],
                             "eligible": [True] * 3, "text_base": list("abc")})
        selected, _ = select_review_threshold(data, 1.0, 1, 1)
        self.assertFalse(selected["auto_recommendation_enabled"])
        self.assertEqual(selected["accepted_rows"], 0)
        self.assertIsNone(selected["accepted_accuracy"])


class PreparationTests(unittest.TestCase):
    def test_outputs_cannot_replace_frozen_data_or_prior_experiments(self):
        protected = [
            PROJECT_ROOT / "data/raw/holdout.csv", PROJECT_ROOT / "data/evaluation/holdout_v2.csv",
            PROJECT_ROOT / "data/evaluation/protocol_v1.json", PROJECT_ROOT / "notebooks/experiment.ipynb",
            PROJECT_ROOT / "reports/evaluation/metrics.json", PROJECT_ROOT / "reports/comparison/diagnostics.csv",
        ]
        for path in protected:
            with self.subTest(path=path), patch("incidentflow.prepare_demo.file_sha256") as hashing:
                with self.assertRaises(ValueError):
                    register_review_protocol(protocol_path=path)
                with self.assertRaises(ValueError):
                    prepare_demo(policy_path=path)
                with self.assertRaises(ValueError):
                    prepare_demo(metadata_path=path)
                with self.assertRaises(ValueError):
                    prepare_demo(report_dir=path.parent)
                hashing.assert_not_called()

    def test_explicit_registration_does_not_fit_and_strict_preparation_rejects_hash_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            paths = write_preparation_inputs(folder)
            with patch("incidentflow.prepare_demo.clone") as clone_model:
                register_fixture(paths)
                clone_model.assert_not_called()
                paths[0].write_bytes(paths[0].read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "protocol hash mismatch"):
                    prepare_demo(*paths, folder / "policy.json", folder / "metadata.json", folder / "reports",
                                 random_state=3, n_splits=2, min_accepted=2, min_accepted_bases=2)
                clone_model.assert_not_called()

    def test_registration_cannot_replace_previous_research_protocols(self):
        for name in ("protocol_v1.json", "protocol_v2.json"):
            with self.assertRaisesRegex(ValueError, "cannot replace"):
                register_review_protocol(protocol_path=PROJECT_ROOT / "data/evaluation" / name)

    def test_preparation_fits_only_source_folds_and_preserves_input_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            paths = write_preparation_inputs(folder)
            register_fixture(paths)
            before = {path: file_sha256(path) for path in paths}
            source = source_fixture()
            original_fit, observations = Pipeline.fit, []

            def observed_fit(pipeline, descriptions, categories, **kwargs):
                result = original_fit(pipeline, descriptions, categories, **kwargs)
                observations.append((set(descriptions), set(pipeline.named_steps["tfidf"].vocabulary_)))
                return result

            policy, metadata, report_dir = folder / "policy.json", folder / "metadata.json", folder / "reports"
            with patch.object(Pipeline, "fit", observed_fit):
                report = prepare_demo(*paths, policy, metadata, report_dir,
                                      random_state=3, n_splits=2, min_accepted=2, min_accepted_bases=2)
            self.assertEqual(len(observations), 2)
            for texts, vocabulary in observations:
                self.assertTrue(texts.issubset(set(source["description"])))
                for text in set(source["description"]) - texts:
                    self.assertNotIn(text.split(". ", 1)[0].split()[-3], vocabulary)
            self.assertEqual({path: file_sha256(path) for path in paths}, before)
            rows = pd.read_csv(report_dir / "review_validation.csv")
            self.assertEqual(len(rows), len(source))
            self.assertTrue(rows["source_row_index"].is_unique)
            self.assertTrue(rows.groupby("text_base")["fold"].nunique().eq(1).all())
            self.assertEqual(report["config"]["min_accepted_bases"], 2)
            self.assertTrue(load_runtime(paths[1], policy, metadata).policy_valid)
            self.assertEqual(report["selection"]["total_rows"], len(source))


if __name__ == "__main__":
    unittest.main()
