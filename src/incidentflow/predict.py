"""Load a trusted local model and classify or triage an incident description."""

import argparse
import json
from pathlib import Path
import sys

import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .routing import route_incident
from .train import PROJECT_ROOT


DEFAULT_PREDICTION_MODEL_PATH = PROJECT_ROOT / "models/incident_classifier_selected.joblib"
MAX_DESCRIPTION_LENGTH = 5000


def load_model(path: str | Path = DEFAULT_PREDICTION_MODEL_PATH) -> Pipeline:
    """Load a fitted pipeline. Joblib files must come from a trusted source."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found: {path}. Run python -m incidentflow.compare first."
        )
    try:
        model = joblib.load(path)
        if not isinstance(model, Pipeline):
            raise TypeError("The artifact does not contain a scikit-learn Pipeline.")
        check_is_fitted(model)
        if not callable(getattr(model, "predict", None)) or not hasattr(model, "classes_"):
            raise TypeError("The fitted pipeline has no classification interface.")
    except Exception as error:
        raise ValueError(
            f"Cannot load a fitted classifier from {path}. "
            "Rebuild the selected model with python -m incidentflow.compare."
        ) from error
    return model


def validate_description(description: str) -> str:
    """Validate API input before any vectorization or classification."""
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Incident description must be a non-empty string.")
    text = description.strip()
    if len(text) > MAX_DESCRIPTION_LENGTH:
        raise ValueError(f"Incident description must not exceed {MAX_DESCRIPTION_LENGTH} characters.")
    return text


def predict_incident(description: str, model: Pipeline) -> dict[str, str]:
    """Classify a non-empty description; do not claim to predict priority."""
    text = validate_description(description)
    category = str(model.predict([text])[0])
    return {"category": category, "assignment_group": route_incident(category)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", help="Incident description in English")
    from .triage import DEFAULT_MODEL_METADATA_PATH, DEFAULT_REVIEW_POLICY_PATH

    parser.add_argument("--model", type=Path, default=DEFAULT_PREDICTION_MODEL_PATH)
    parser.add_argument("--policy", type=Path, default=DEFAULT_REVIEW_POLICY_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_MODEL_METADATA_PATH)
    parser.add_argument("--manual-review", action="store_true", help="Request operator review")
    parser.add_argument("--raw", action="store_true", help="Return research classification without triage gates")
    args = parser.parse_args()
    try:
        if args.raw:
            result = predict_incident(args.description, load_model(args.model))
        else:
            from .triage import load_runtime, triage_incident

            bundle = load_runtime(args.model, args.policy, args.metadata)
            result = triage_incident(args.description, bundle, force_review=args.manual_review)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
    # JSON consumers use a stable encoding, including redirected Windows output.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
