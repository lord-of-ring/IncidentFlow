"""Train a small text classifier using the existing IncidentFlow CSV."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data/raw/incidentflow_starter_dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models/incident_classifier.joblib"


def train_model(
    data_path: str | Path = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, dict]:
    """Evaluate on a held-out split; leave the source CSV unchanged."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    data = pd.read_csv(data_path)
    rows_read = len(data)
    required_columns = {"description", "category"}
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")

    data = data[["description", "category"]].dropna().copy()
    for column in ("description", "category"):
        data[column] = data[column].astype(str).str.strip()
    data = data.loc[(data["description"] != "") & (data["category"] != "")]
    if data.groupby("description")["category"].nunique().gt(1).any():
        raise ValueError("The same description has conflicting categories in the CSV.")

    # Identical descriptions must not occur on both sides of the evaluation split.
    data = data.drop_duplicates(subset="description")
    counts = data["category"].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("Training needs at least two categories with two unique texts each.")

    x_train, x_test, y_train, y_test = train_test_split(
        data["description"],
        data["category"],
        test_size=test_size,
        random_state=random_state,
        stratify=data["category"],
    )
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "f1_macro": float(f1_score(y_test, predicted, average="macro")),
        "classification_report": classification_report(
            y_test, predicted, output_dict=True, zero_division=0
        ),
        "rows_read": rows_read,
        "rows_used": len(data),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
    }
    return model, metrics


def save_model(model: Pipeline, output_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Save the pipeline fitted on the training split, including its vocabulary."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    try:
        model, metrics = train_model(args.data, args.test_size, args.random_state)
        output_path = save_model(model, args.model)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Model saved to: {output_path}")


if __name__ == "__main__":
    main()
