"""Prepare model-bound review assets using source-only grouped validation.

This selects a descriptive score-gap threshold. It does not calibrate
probabilities, establish OOD performance or estimate unbiased policy accuracy.
"""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from sklearn.base import clone

from .compare import make_cv_folds
from .data import extract_text_base, load_training_data
from .predict import DEFAULT_PREDICTION_MODEL_PATH, load_model
from .train import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH, PROJECT_ROOT
from .triage import (
    DEFAULT_MODEL_METADATA_PATH, DEFAULT_REVIEW_POLICY_PATH,
    GATE_PARAMETERS, IT_CONTEXT_TERMS, POLICY_VERSION,
    decision_scores, file_sha256, input_eligibility,
)


DEFAULT_COMPARISON_REPORT_PATH = PROJECT_ROOT / "reports/comparison/metrics.json"
DEFAULT_REVIEW_PROTOCOL_PATH = PROJECT_ROOT / "data/evaluation/review_protocol_v1.json"
DEFAULT_DEMO_REPORT_DIR = PROJECT_ROOT / "reports/demo"
_MODEL_NAMES = {
    "char_svc": "Символьный TF-IDF + LinearSVC",
    "word_svc": "Словесный TF-IDF + LinearSVC",
    "word_logreg": "Словесный TF-IDF + Logistic Regression",
    "dummy": "Константная стратегия",
}


def _guard_output_paths(paths, *, allow_review_protocol=False):
    """Protect prior data/experiments by path, without opening holdout files."""
    protected_directories = [PROJECT_ROOT / folder for folder in ("data/raw", "data/evaluation", "notebooks")]
    reports = (PROJECT_ROOT / "reports").resolve()
    demo_reports = DEFAULT_DEMO_REPORT_DIR.resolve()
    for path in map(Path, paths):
        resolved = path.resolve()
        if allow_review_protocol and resolved == DEFAULT_REVIEW_PROTOCOL_PATH.resolve():
            continue
        if any(resolved.is_relative_to(folder.resolve()) for folder in protected_directories):
            raise ValueError("Demo outputs cannot replace protected source/evaluation data or notebooks.")
        if resolved.is_relative_to(reports) and not resolved.is_relative_to(demo_reports):
            raise ValueError("Demo outputs cannot replace previous experiment reports.")


def _read_object(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Review/comparison metadata must be a JSON object.")
    return value


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def select_review_threshold(
    validation: pd.DataFrame, target_accuracy: float = 0.90,
    min_accepted: int = 40, min_accepted_bases: int = 10,
) -> tuple[dict, pd.DataFrame]:
    """Use all exact score ties and choose the lowest feasible positive gap.

    Accuracy of prefixes is not monotone: every distinct candidate threshold
    is inspected. Minimum row/base support prevents one wrapped text base
    alone from determining the empirical acceptance criterion.
    """
    required = {"eligible", "margin", "correct", "text_base"}
    if not required.issubset(validation) or validation.empty:
        raise ValueError("Threshold selection requires non-empty eligible/margin/correct/text_base validation rows.")
    if not 0 < target_accuracy <= 1:
        raise ValueError("target_accuracy must be between zero and one.")
    if min_accepted < 1 or min_accepted_bases < 1:
        raise ValueError("Minimum accepted row/base support must be positive.")
    eligible = validation.loc[validation["eligible"].astype(bool)].copy()
    eligible["margin"] = pd.to_numeric(eligible["margin"], errors="raise")
    if not np.isfinite(eligible["margin"]).all() or eligible["margin"].lt(0).any():
        raise ValueError("Eligible validation rows require finite nonnegative margins.")
    candidates = eligible.loc[eligible["margin"].gt(0)]
    total, eligible_count = len(validation), len(eligible)
    accepted_count, correct_count, bases, rows, chosen = 0, 0, set(), [], None
    # Sorting the grouped keys keeps complete equal-margin groups together.
    grouped = {float(margin): group for margin, group in candidates.groupby("margin", sort=False)}
    for margin in sorted(grouped, reverse=True):
        group = grouped[margin]
        accepted_count += len(group)
        correct_count += int(group["correct"].astype(bool).sum())
        bases.update(group["text_base"])
        accuracy = correct_count / accepted_count
        feasible = (accepted_count >= min_accepted and len(bases) >= min_accepted_bases
                    and accuracy >= target_accuracy)
        record = {
            "margin_threshold": margin, "accepted_rows": accepted_count,
            "accepted_distinct_bases": len(bases), "accepted_accuracy": accuracy,
            "coverage_total": accepted_count / total,
            "coverage_eligible": accepted_count / eligible_count if eligible_count else 0.0,
            "meets_criterion": feasible,
        }
        rows.append(record)
        if feasible:
            chosen = record
    selection = {
        "auto_recommendation_enabled": chosen is not None,
        "margin_threshold": chosen["margin_threshold"] if chosen else None,
        "accepted_rows": chosen["accepted_rows"] if chosen else 0,
        "accepted_distinct_bases": chosen["accepted_distinct_bases"] if chosen else 0,
        "accepted_accuracy": chosen["accepted_accuracy"] if chosen else None,
        "coverage_total": chosen["coverage_total"] if chosen else 0.0,
        "coverage_eligible": chosen["coverage_eligible"] if chosen else 0.0,
        "eligible_rows": eligible_count, "total_rows": total,
    }
    columns = ["margin_threshold", "accepted_rows", "accepted_distinct_bases", "accepted_accuracy",
               "coverage_total", "coverage_eligible", "meets_criterion"]
    return selection, pd.DataFrame(rows, columns=columns)


def _configuration(random_state, n_splits, target_accuracy, min_accepted, min_accepted_bases):
    return {
        "primary_seed": int(random_state), "n_splits": int(n_splits),
        "target_accuracy": float(target_accuracy), "min_accepted": int(min_accepted),
        "min_accepted_bases": int(min_accepted_bases),
        "max_description_length": GATE_PARAMETERS["max_description_length"],
        "min_words": GATE_PARAMETERS["min_words"], "policy_version": POLICY_VERSION,
        "gate_parameters": dict(GATE_PARAMETERS), "it_context_terms": list(IT_CONTEXT_TERMS),
    }


def register_review_protocol(
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_path: str | Path = DEFAULT_PREDICTION_MODEL_PATH,
    comparison_report_path: str | Path = DEFAULT_COMPARISON_REPORT_PATH,
    protocol_path: str | Path = DEFAULT_REVIEW_PROTOCOL_PATH,
    random_state: int = 42, n_splits: int = 4, target_accuracy: float = 0.90,
    min_accepted: int = 40, min_accepted_bases: int = 10,
) -> dict:
    """Explicitly register fixed review settings and current inputs, without fit.

    This is needed after regenerating a comparison report whose timestamp
    changes its bytes even if model weights and scores remain unchanged.
    Ordinary preparation remains strict and never silently updates hashes.
    """
    inputs = {name: Path(path) for name, path in (
        ("training", data_path), ("model", model_path), ("comparison", comparison_report_path)
    )}
    protocol_path = Path(protocol_path)
    _guard_output_paths([protocol_path], allow_review_protocol=True)
    protected = {path.resolve() for path in inputs.values()} | {
        (PROJECT_ROOT / "data/evaluation/protocol_v1.json").resolve(),
        (PROJECT_ROOT / "data/evaluation/protocol_v2.json").resolve(),
        DEFAULT_MODEL_PATH.resolve(),
        (PROJECT_ROOT / "models/incident_classifier_grouped.joblib").resolve(),
    }
    if protocol_path.resolve() in protected:
        raise ValueError("Review registration cannot replace an input, prior protocol or model.")
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    comparison = _read_object(inputs["comparison"])
    if comparison.get("selected_model_sha256") != hashes["model"]:
        raise ValueError("The selected model does not match the comparison report.")
    recorded_source = comparison.get("data", {}).get("inputs", {}).get("training", {})
    if recorded_source and recorded_source.get("sha256") != hashes["training"]:
        raise ValueError("The comparison report uses a different training source.")
    result = {
        "protocol_version": POLICY_VERSION,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_files": {name: {"path": path.resolve().relative_to(PROJECT_ROOT).as_posix()
                              if path.resolve().is_relative_to(PROJECT_ROOT) else str(path.resolve()),
                              "sha256": hashes[name]} for name, path in inputs.items()},
        **_configuration(random_state, n_splits, target_accuracy, min_accepted, min_accepted_bases),
        "method": "Source-only grouped OOF decision gaps; no holdout data used for score-threshold selection.",
        "selection_rule": "Lowest strictly positive exact margin with complete ties, target empirical accuracy and minimum row/base support; otherwise manual only.",
        "limitations": [
            "The selected validation accuracy is descriptive on the same observations used to pick the threshold.",
            "The gap is not a calibrated probability; full-fit margins can differ from fold-fit margins.",
            "Language/context gates are heuristics, not an OOD detector.",
        ],
    }
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return result


def prepare_demo(
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_path: str | Path = DEFAULT_PREDICTION_MODEL_PATH,
    comparison_report_path: str | Path = DEFAULT_COMPARISON_REPORT_PATH,
    protocol_path: str | Path = DEFAULT_REVIEW_PROTOCOL_PATH,
    policy_path: str | Path = DEFAULT_REVIEW_POLICY_PATH,
    metadata_path: str | Path = DEFAULT_MODEL_METADATA_PATH,
    report_dir: str | Path = DEFAULT_DEMO_REPORT_DIR,
    random_state: int = 42, n_splits: int = 4, target_accuracy: float = 0.90,
    min_accepted: int = 40, min_accepted_bases: int = 10,
) -> dict:
    """Create serving metadata and review policy; never change model weights."""
    inputs = {name: Path(path) for name, path in (
        ("training", data_path), ("model", model_path), ("comparison", comparison_report_path)
    )}
    protocol_path, policy_path, metadata_path, report_dir = map(
        Path, (protocol_path, policy_path, metadata_path, report_dir)
    )
    outputs = [policy_path.resolve(), metadata_path.resolve()] + [
        (report_dir / name).resolve() for name in ("review_validation.csv", "review_thresholds.csv", "review_summary.json")
    ]
    _guard_output_paths(outputs)
    protected = {path.resolve() for path in inputs.values()} | {
        protocol_path.resolve(), DEFAULT_MODEL_PATH.resolve(),
        (PROJECT_ROOT / "models/incident_classifier_grouped.joblib").resolve(),
    }
    if len(set(outputs)) != len(outputs) or set(outputs) & protected:
        raise ValueError("Demo assets must be distinct and cannot replace source files, protocols or model weights.")
    if not protocol_path.is_file():
        raise ValueError(f"Review protocol not found: {protocol_path}.")
    protocol = _read_object(protocol_path)
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    declarations = protocol.get("data_files", {})
    for name, path in inputs.items():
        declaration = declarations.get(name, {})
        if (PROJECT_ROOT / declaration.get("path", "")).resolve() != path.resolve():
            raise ValueError(f"Review protocol path mismatch: {name}.")
        if declaration.get("sha256") != hashes[name]:
            raise ValueError(f"Review protocol hash mismatch: {name}.")
    configuration = _configuration(random_state, n_splits, target_accuracy, min_accepted, min_accepted_bases)
    for name, value in configuration.items():
        if protocol.get(name) != value:
            raise ValueError(f"Review protocol configuration mismatch: {name}.")
    protocol_hash = file_sha256(protocol_path)
    comparison = _read_object(inputs["comparison"])
    if comparison.get("selected_model_sha256") != hashes["model"]:
        raise ValueError("The selected model does not match the registered comparison report.")
    model_id = comparison.get("selection", {}).get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("Comparison metadata has no selected model identity.")
    source, cleaning = load_training_data(inputs["training"])
    raw_source = pd.read_csv(inputs["training"])
    source_names = sorted(raw_source["source"].dropna().astype(str).unique()) if "source" in raw_source else []
    model = load_model(inputs["model"])
    labels = [str(label) for label in model.classes_]
    if labels != sorted(source["category"].unique().tolist()):
        raise ValueError("Selected model categories differ from the source corpus.")
    if not hasattr(model, "decision_function") or "tfidf" not in model.named_steps:
        raise ValueError("Review preparation requires a TF-IDF pipeline with decision_function.")
    comparison_source = comparison.get("data", {}).get("inputs", {}).get("training", {})
    if comparison_source and comparison_source.get("sha256") != hashes["training"]:
        raise ValueError("The comparison report uses a different training source.")

    folds = make_cv_folds(source, n_splits=n_splits, random_state=random_state)
    validation_rows = []
    for train, validation, info in folds:
        fitted = clone(model)
        fitted.fit(train["description"], train["category"])
        texts = validation["description"]
        predicted = fitted.predict(texts)
        scores = decision_scores(fitted, texts)
        order = np.argsort(-scores, axis=1, kind="stable")
        margins = scores[np.arange(len(scores)), order[:, 0]] - scores[np.arange(len(scores)), order[:, 1]]
        score_labels = np.asarray(fitted.classes_)[order[:, 0]]
        margins[np.asarray(predicted) != score_labels] = 0.0
        vectors = fitted.named_steps["tfidf"].transform(texts)
        has_features = np.asarray(vectors.getnnz(axis=1)).ravel() > 0
        for offset, (index, row) in enumerate(validation.iterrows()):
            _, reasons, _ = input_eligibility(row["description"])
            validation_rows.append({
                "source_row_index": int(index),
                "description_sha256": hashlib.sha256(row["description"].encode("utf-8")).hexdigest(),
                "text_base": extract_text_base(row["description"]), "fold": info["fold"],
                "expected": row["category"], "predicted": str(predicted[offset]),
                "correct": bool(row["category"] == predicted[offset]),
                "margin": float(margins[offset]), "eligible": bool(not reasons and has_features[offset]),
            })
    validation_table = pd.DataFrame(validation_rows).sort_values("source_row_index").reset_index(drop=True)
    if len(validation_table) != len(source) or not validation_table["source_row_index"].is_unique:
        raise ValueError("Review validation must cover every source row exactly once.")
    selection, curve = select_review_threshold(validation_table, target_accuracy, min_accepted, min_accepted_bases)
    threshold = selection["margin_threshold"]
    validation_table["accepted"] = (
        validation_table["eligible"] & validation_table["margin"].ge(threshold) & validation_table["margin"].gt(0)
        if threshold is not None else False
    )
    per_class = []
    for label, frame in validation_table.groupby("expected", sort=True):
        accepted = frame.loc[frame["accepted"]]
        per_class.append({
            "category": label, "rows": len(frame), "eligible_rows": int(frame["eligible"].sum()),
            "accepted_rows": len(accepted), "accepted_distinct_bases": accepted["text_base"].nunique(),
            "accepted_accuracy": float(accepted["correct"].mean()) if len(accepted) else None,
            "coverage_total": len(accepted) / len(frame),
        })
    for name, path in inputs.items():
        if file_sha256(path) != hashes[name]:
            raise ValueError(f"Review-preparation input changed: {name}.")
    if file_sha256(protocol_path) != protocol_hash:
        raise ValueError("Review protocol changed during preparation.")
    created = datetime.now(timezone.utc).isoformat()
    limits = [
        "The score gap is not a calibrated probability of correctness.",
        "The threshold was selected on these same source-only OOF observations; selective accuracy is descriptive, not an unbiased test estimate.",
        "Source rows contain repeated variants of few bases. Minimum accepted base support does not establish semantic independence.",
        "The full-data model can have differently scaled margins from fold-fitted models; coverage may shift at serving time.",
        "The input language/context rules are heuristics, not language detection or an OOD detector; rejection of every unrelated request is not guaranteed.",
        "No heldout v1/v2 descriptions or predictions were used to select this threshold.",
    ]
    policy = {
        "schema_version": 1, "policy_version": POLICY_VERSION, "model_id": model_id,
        "model_sha256": hashes["model"], "source_sha256": hashes["training"],
        "created_at_utc": created, "gate_parameters": dict(GATE_PARAMETERS),
        "it_context_terms": list(IT_CONTEXT_TERMS),
        "auto_recommendation_enabled": selection["auto_recommendation_enabled"],
        "margin_threshold": threshold, "target_validation_accuracy": target_accuracy,
        "min_accepted": min_accepted, "min_accepted_bases": min_accepted_bases,
        "validation": selection, "limitations": limits,
    }
    benchmark = comparison.get("holdout", {}).get("selected", {})
    metadata = {
        "schema_version": 1, "model_id": model_id,
        "model_name": _MODEL_NAMES.get(model_id, model_id),
        "model_version": f"{model_id}-v2-{hashes['model'][:8]}",
        "model_sha256": hashes["model"], "training_rows": len(source), "classes": labels,
        "training_source": ", ".join(source_names) or "local_training_data",
        "training_source_sha256": hashes["training"],
        "comparison_report_sha256": hashes["comparison"], "created_at_utc": created,
        "benchmark": {
            "n": benchmark.get("n"), "accuracy": benchmark.get("accuracy"), "f1_macro": benchmark.get("f1_macro"),
            "note": "Контрольный синтетический набор v2: метрики исходной классификации до фильтра ручной проверки.",
        },
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    validation_path, curve_path = report_dir / "review_validation.csv", report_dir / "review_thresholds.csv"
    validation_table.to_csv(validation_path, index=False, encoding="utf-8")
    curve.to_csv(curve_path, index=False, encoding="utf-8")
    summary = {
        "created_at_utc": created, "status": "ready" if threshold is not None else "manual_only",
        "config": configuration, "inputs": {name: {"path": _display_path(path), "sha256": hashes[name]} for name, path in inputs.items()},
        "protocol": {"path": _display_path(protocol_path), "sha256": protocol_hash},
        "model_id": model_id, "training": cleaning,
        "folds": [info for _, _, info in folds], "selection": selection, "per_class": per_class,
        "environment": {"python": platform.python_version(), "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib")}},
        "artifacts": {"policy": _display_path(policy_path), "metadata": _display_path(metadata_path),
                      "validation": _display_path(validation_path), "thresholds": _display_path(curve_path),
                      "summary": _display_path(report_dir / "review_summary.json")},
        "limitations": limits,
    }
    for path, content in ((policy_path, policy), (metadata_path, metadata), (report_dir / "review_summary.json", summary)):
        path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_PREDICTION_MODEL_PATH)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON_REPORT_PATH)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_REVIEW_PROTOCOL_PATH)
    parser.add_argument("--policy", type=Path, default=DEFAULT_REVIEW_POLICY_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_MODEL_METADATA_PATH)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_DEMO_REPORT_DIR)
    parser.add_argument("--register-protocol", action="store_true", help="Explicitly register the fixed review settings and current input hashes before preparing")
    args = parser.parse_args()
    try:
        if args.register_protocol:
            register_review_protocol(args.data, args.model, args.comparison, args.protocol)
        summary = prepare_demo(args.data, args.model, args.comparison, args.protocol,
                               args.policy, args.metadata, args.report_dir)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Demo preparation failed: {error}\n")
    print(f"Review profile: {summary['status']}")
    print(f"Accepted source OOF rows: {summary['selection']['accepted_rows']} / {summary['selection']['total_rows']}")
    print(f"Accepted distinct bases: {summary['selection']['accepted_distinct_bases']}")
    print(f"Policy: {summary['artifacts']['policy']}")
    print(f"Report: {summary['artifacts']['summary']}")


if __name__ == "__main__":
    main()
