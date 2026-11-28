"""Predict a category and apply a simple support-group routing rule."""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from .routing import route_incident
from .train import DEFAULT_MODEL_PATH


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the locally trained pipeline. Only use trusted joblib files."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found: {path}. Run python -m incidentflow.train first."
        )
    return joblib.load(path)


def predict_incident(description: str, model: Pipeline) -> dict[str, str]:
    """Classify a non-empty description; do not claim to predict priority."""
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Incident description must be a non-empty string.")
    category = str(model.predict([description.strip()])[0])
    return {"category": category, "assignment_group": route_incident(category)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", help="Incident description in English")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    try:
        result = predict_incident(args.description, load_model(args.model))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
