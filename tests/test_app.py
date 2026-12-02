"""Streamlit UI checks with controlled runtime responses, not evaluation cases."""

from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

from streamlit.testing.v1 import AppTest

from incidentflow.triage import RuntimeBundle


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
VPN_TEXT = "The corporate VPN tunnel cannot connect from my home internet connection."


def fixture_bundle(version="fixture-v1", policy_valid=True):
    return RuntimeBundle(
        model=None,
        policy={"auto_recommendation_enabled": True, "margin_threshold": 0.2} if policy_valid else None,
        metadata={
            "model_id": "fixture_char_svc", "model_name": "SVM для проверки интерфейса",
            "model_version": version, "training_rows": 18,
            "classes": ["Network", "Printing", "VPN"], "training_source": "invented_ui_fixture",
        },
        policy_valid=policy_valid,
        warnings=[] if policy_valid else ["Профиль недоступен."],
    )


def recommendation(text, bundle, force_review=False):
    review = force_review or not bundle.policy_valid
    return {
        "description": text.strip(),
        "status": "needs_review" if review else "recommended",
        "category": None if review else "VPN", "suggested_category": "VPN",
        "assignment_group": "Service Desk" if review else "Remote Access",
        "alternatives": ["VPN", "Network", "Printing"],
        "review_reasons": [{"code": "manual_requested", "message": "Проверьте обращение с оператором."}] if review else [],
        "model_id": bundle.metadata.get("model_id"),
        "model_version": bundle.metadata.get("model_version"),
        "signals": {"margin": 1.5, "threshold": 0.2},
    }


class StreamlitDemoTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.bundle = fixture_bundle()
        self.loader = self.stack.enter_context(patch("incidentflow.triage.load_runtime", return_value=self.bundle))
        self.fingerprint = self.stack.enter_context(
            patch("incidentflow.triage.runtime_fingerprint", return_value=f"fixture-{uuid4().hex}")
        )
        self.triage = self.stack.enter_context(patch("incidentflow.triage.triage_incident", side_effect=recommendation))

    def open_app(self):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
        self.assertFalse(app.exception)
        return app

    def analyze(self, app, text=VPN_TEXT):
        app.text_area[0].set_value(text).run(timeout=20)
        app.button(key="analyze").click().run(timeout=20)
        self.assertFalse(app.exception)
        return app

    def last_submission(self, app):
        try:
            return app.session_state["last_submission"]
        except KeyError:
            return None

    def test_initial_state_waits_for_description(self):
        app = self.open_app()
        self.assertEqual(app.text_area[0].value, "")
        self.assertTrue(any("Результат появится" in item.value for item in app.info))
        self.triage.assert_not_called()

    def test_empty_submission_warns_without_classification(self):
        app = self.open_app()
        app.button(key="analyze").click().run(timeout=20)
        self.assertFalse(app.exception)
        self.assertTrue(any("Введите описание" in item.value for item in app.warning))
        self.assertFalse(app.success)
        self.assertIsNone(self.last_submission(app))
        self.triage.assert_not_called()

    def test_recommendation_shows_category_group_and_local_export(self):
        app = self.analyze(self.open_app())
        self.assertTrue(any("Рекомендация подготовлена" in item.value for item in app.success))
        self.assertTrue(any("Remote Access" in item.value for item in app.markdown))
        self.assertTrue(any("VPN" in item.value for item in app.markdown))
        self.assertEqual(self.last_submission(app)["description"], VPN_TEXT)
        self.assertEqual(self.last_submission(app)["result"]["status"], "recommended")
        self.assertEqual(len(app.get("download_button")), 1)
        self.assertFalse(any("90%" in item.value for item in app.markdown))
        self.assertFalse(self.triage.call_args.kwargs["force_review"])

    def test_explicit_manual_review_never_shows_green_recommendation(self):
        app = self.open_app()
        app.text_area[0].set_value(VPN_TEXT).run(timeout=20)
        app.checkbox[0].check().run(timeout=20)
        app.button(key="analyze").click().run(timeout=20)
        self.assertFalse(app.exception)
        self.assertFalse(app.success)
        self.assertTrue(any("Нужна ручная проверка" in item.value for item in app.warning))
        self.assertTrue(any("Service Desk" in item.value for item in app.markdown))
        self.assertTrue(self.triage.call_args.kwargs["force_review"])
        self.assertIsNone(self.last_submission(app)["result"]["category"])

    def test_automatic_manual_result_explains_the_reason(self):
        def needs_review(text, bundle, force_review=False):
            result = recommendation(text, bundle, True)
            result.update(suggested_category=None, alternatives=[], review_reasons=[
                {"code": "no_it_context", "message": "Уточните IT-сервис или устройство."}
            ])
            return result

        self.triage.side_effect = needs_review
        app = self.analyze(self.open_app(), "Please check the weather for tomorrow.")
        self.assertFalse(app.success)
        self.assertTrue(any("Уточните IT-сервис" in item.value for item in app.markdown))
        self.assertEqual(self.last_submission(app)["result"]["assignment_group"], "Service Desk")

    def test_example_fills_input_and_clear_removes_previous_result(self):
        app = self.open_app()
        app.button(key="example_VPN").click().run(timeout=20)
        self.assertIn("VPN", app.text_area[0].value)
        self.triage.assert_not_called()
        app.button(key="analyze").click().run(timeout=20)
        self.assertIsNotNone(self.last_submission(app))
        app.button(key="clear").click().run(timeout=20)
        self.assertFalse(app.exception)
        self.assertEqual(app.text_area[0].value, "")
        self.assertFalse(app.checkbox[0].value)
        self.assertIsNone(self.last_submission(app))
        self.assertFalse(app.success)

    def test_editing_text_or_review_option_clears_stale_result(self):
        app = self.analyze(self.open_app())
        app.text_area[0].set_value("The mail client does not receive messages.").run(timeout=20)
        self.assertIsNone(self.last_submission(app))
        self.assertFalse(app.success)
        app.button(key="analyze").click().run(timeout=20)
        self.assertIsNotNone(self.last_submission(app))
        app.checkbox[0].check().run(timeout=20)
        self.assertIsNone(self.last_submission(app))
        self.assertFalse(app.success)

    def test_missing_or_corrupt_model_has_actionable_recovery(self):
        for error in (FileNotFoundError("fixture missing"), ValueError("fixture corrupt")):
            with self.subTest(error=type(error).__name__):
                self.loader.side_effect = error
                self.fingerprint.return_value = f"missing-{uuid4().hex}"
                app = self.open_app()
                self.assertTrue(any("Модель недоступна" in item.value for item in app.error))
                commands = "\n".join(item.value for item in app.code)
                self.assertIn("incidentflow.compare", commands)
                self.assertIn("incidentflow.prepare_demo", commands)
                self.assertIn("--register-protocol", commands)
                self.assertNotIn("PYTHONPATH", commands)
                self.assertFalse(app.text_area)

    def test_unavailable_review_profile_routes_to_operator(self):
        self.loader.return_value = fixture_bundle(policy_valid=False)
        app = self.analyze(self.open_app())
        self.assertFalse(app.success)
        self.assertTrue(any("профиль проверки не подтверждён" in item.value for item in app.warning))
        self.assertTrue(any("Нужна ручная проверка" in item.value for item in app.warning))
        self.assertEqual(self.last_submission(app)["result"]["assignment_group"], "Service Desk")

    def test_inference_failure_is_reported_without_traceback_or_stale_result(self):
        self.triage.side_effect = RuntimeError("controlled fixture inference error")
        app = self.analyze(self.open_app())
        self.assertFalse(app.success)
        self.assertIsNone(self.last_submission(app))
        self.assertTrue(any("Не удалось подготовить рекомендацию" in item.value for item in app.error))

    def test_content_fingerprint_refreshes_cached_artifacts(self):
        app = self.analyze(self.open_app())
        self.assertEqual(self.loader.call_count, 1)
        self.assertIsNotNone(self.last_submission(app))
        app.run(timeout=20)
        self.assertEqual(self.loader.call_count, 1)
        self.loader.return_value = fixture_bundle(version="fixture-v2")
        self.fingerprint.return_value = f"changed-{uuid4().hex}"
        app.run(timeout=20)
        self.assertFalse(app.exception)
        self.assertEqual(self.loader.call_count, 2)
        self.assertTrue(any("fixture-v2" in item.value for item in app.caption))
        self.assertIsNone(self.last_submission(app))
        self.assertFalse(app.success)


if __name__ == "__main__":
    unittest.main()
