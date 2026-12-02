"""Select fixed text classifiers by grouped CV, then evaluate a fresh holdout.

The outer split was already inspected in stage 2. It is retained as historical
diagnostics, never as a selection criterion or an independent final test.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data import (
    extract_text_base, load_training_data, make_split,
    normalize_description, validate_evaluation_data,
)
from .train import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH, PROJECT_ROOT, build_pipeline


CANDIDATE_ORDER = ("dummy", "word_logreg", "word_svc", "char_svc")
TIE_ORDER = ("word_logreg", "word_svc", "char_svc", "dummy")
DEFAULT_HOLDOUT_PATH = PROJECT_ROOT / "data/evaluation/incidentflow_holdout_v2.csv"
DEFAULT_DIAGNOSTICS_PATH = PROJECT_ROOT / "data/evaluation/incidentflow_diagnostics_v1.csv"
DEFAULT_PROTOCOL_PATH = PROJECT_ROOT / "data/evaluation/protocol_v2.json"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports/comparison"
DEFAULT_SELECTED_MODEL_PATH = PROJECT_ROOT / "models/incident_classifier_selected.joblib"
VIEWED_HOLDOUT_PATH = PROJECT_ROOT / "data/evaluation/incidentflow_holdout_v1.csv"
GROUPED_MODEL_PATH = PROJECT_ROOT / "models/incident_classifier_grouped.joblib"
STAGE2_REPORT_DIR = PROJECT_ROOT / "reports/evaluation"
OUTPUT_NAMES = (
    "cv_scores", "summary", "split_assignments", "cv_predictions",
    "outer_predictions", "holdout_predictions", "diagnostics_predictions",
    "errors", "confusion_pairs",
)


def candidate_declarations(random_state: int = 42) -> dict:
    """Readable, predeclared configurations used by the frozen protocol."""
    word = {"type": "TfidfVectorizer", "analyzer": "word", "ngram_range": [1, 2]}
    svc = {"type": "LinearSVC", "C": 1.0, "max_iter": 5000, "random_state": int(random_state)}
    return {
        "dummy": {"vectorizer": dict(word),
                  "classifier": {"type": "DummyClassifier", "strategy": "most_frequent"}},
        "word_logreg": {"vectorizer": dict(word),
                        "classifier": {"type": "LogisticRegression", "max_iter": 1000,
                                       "random_state": int(random_state)}},
        "word_svc": {"vectorizer": dict(word), "classifier": dict(svc)},
        "char_svc": {
            "vectorizer": {"type": "TfidfVectorizer", "analyzer": "char_wb",
                           "ngram_range": [3, 5], "min_df": 2, "sublinear_tf": True},
            "classifier": dict(svc),
        },
    }


def build_candidates(random_state: int = 42) -> dict[str, Pipeline]:
    """Return unfitted pipelines; all fitting happens inside the declared split."""
    return {
        "dummy": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ]),
        "word_logreg": build_pipeline(random_state),
        "word_svc": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("classifier", LinearSVC(C=1.0, max_iter=5000, random_state=random_state)),
        ]),
        "char_svc": Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                      min_df=2, sublinear_tf=True)),
            ("classifier", LinearSVC(C=1.0, max_iter=5000, random_state=random_state)),
        ]),
    }


def make_cv_folds(
    outer_train: pd.DataFrame, n_splits: int = 4, random_state: int = 42,
) -> list[tuple[pd.DataFrame, pd.DataFrame, dict]]:
    """Stratify a table of text bases, then map its folds to original rows.

    Every base and row is validated exactly once. Input contains only the outer
    training partition; the caller must keep the historical outer test apart.
    """
    if not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("CV needs an integer n_splits of at least two.")
    if not outer_train.index.is_unique or outer_train["description"].duplicated().any():
        raise ValueError("CV needs unique row indexes and deduplicated descriptions.")
    bases = outer_train["description"].map(extract_text_base)
    groups = outer_train.assign(text_base=bases)[["text_base", "category"]].drop_duplicates()
    if groups.groupby("text_base")["category"].nunique().gt(1).any():
        raise ValueError("CV text bases have conflicting categories.")
    if groups["category"].nunique() < 2 or groups["category"].value_counts().min() < n_splits:
        raise ValueError("Every category needs at least n_splits distinct text bases for CV.")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    expected_classes = set(outer_train["category"])
    validation_counts = pd.Series(0, index=outer_train.index)
    folds = []
    for number, (train_positions, validation_positions) in enumerate(
        splitter.split(groups["text_base"], groups["category"]), start=1
    ):
        train_bases = set(groups.iloc[train_positions]["text_base"])
        validation_bases = set(groups.iloc[validation_positions]["text_base"])
        train = outer_train.loc[bases.isin(train_bases)].copy()
        validation = outer_train.loc[bases.isin(validation_bases)].copy()
        if train_bases & validation_bases or set(train.index) & set(validation.index):
            raise ValueError("CV contains overlapping bases or rows.")
        if set(train["category"]) != expected_classes or set(validation["category"]) != expected_classes:
            raise ValueError("Each CV training and validation partition must cover every category.")
        validation_counts.loc[validation.index] += 1
        info = {
            "fold": number, "n_train": len(train), "n_validation": len(validation),
            "train_groups": len(train_bases), "validation_groups": len(validation_bases),
            "text_base_overlap": 0, "exact_text_overlap": 0,
            "train_class_counts": {str(k): int(v) for k, v in train["category"].value_counts().sort_index().items()},
            "validation_class_counts": {str(k): int(v) for k, v in validation["category"].value_counts().sort_index().items()},
        }
        folds.append((train, validation, info))
    if not validation_counts.eq(1).all():
        raise ValueError("CV must validate every outer-training row exactly once.")
    return folds


def select_candidate(cv_scores: pd.DataFrame) -> str:
    """Use only mean CV macro F1; exact ties follow the predeclared order."""
    if not {"model", "fold", "f1_macro"}.issubset(cv_scores.columns) or cv_scores.empty:
        raise ValueError("Candidate selection needs model/fold/f1_macro CV scores.")
    if set(cv_scores["model"]) != set(CANDIDATE_ORDER):
        raise ValueError("CV scores must include all four predeclared candidates.")
    if cv_scores.duplicated(["model", "fold"]).any():
        raise ValueError("Duplicate model/fold scores cannot enter candidate selection.")
    reference_folds = set(cv_scores.loc[cv_scores["model"].eq(CANDIDATE_ORDER[0]), "fold"])
    if len(reference_folds) < 2 or any(
        set(frame["fold"]) != reference_folds for _, frame in cv_scores.groupby("model")
    ):
        raise ValueError("All candidates must use the same two or more validation folds.")
    values = pd.to_numeric(cv_scores["f1_macro"], errors="raise")
    if not np.isfinite(values).all() or not values.between(0, 1).all():
        raise ValueError("CV F1 scores must be finite values between zero and one.")
    means = cv_scores.assign(f1_macro=values).groupby("model")["f1_macro"].mean()
    return min(TIE_ORDER, key=lambda model: (-float(means[model]), TIE_ORDER.index(model)))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def _json_value(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return str(value)


def _validate_protocol(protocol_path, input_paths, fingerprints, random_state, test_size, n_splits):
    if protocol_path is None:
        defaults = {DEFAULT_DATA_PATH.resolve(), DEFAULT_HOLDOUT_PATH.resolve(), DEFAULT_DIAGNOSTICS_PATH.resolve()}
        if any(path.resolve() in defaults for path in input_paths.values()):
            raise ValueError("The registered default-data experiment requires its frozen protocol.")
        return {"applied": False, "reason": "Explicitly unregistered custom fixture inputs."}
    protocol_path = Path(protocol_path)
    if not protocol_path.is_file():
        raise ValueError(f"Frozen comparison protocol is missing: {protocol_path}.")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    registered = protocol.get("data_files", {})
    if not {"training", "holdout", "diagnostics"}.issubset(registered):
        raise ValueError("Comparison protocol must declare training, holdout and diagnostics.")
    for name, path in input_paths.items():
        entry = registered.get(name)
        if entry is None or (PROJECT_ROOT / entry["path"]).resolve() != path.resolve():
            raise ValueError(f"Comparison protocol path mismatch: {name}.")
        if entry["sha256"] != fingerprints[name]:
            raise ValueError(f"Comparison protocol hash mismatch: {name}.")
    expected = {
        "primary_seed": int(random_state), "test_size": float(test_size),
        "n_splits": int(n_splits), "candidate_declarations": candidate_declarations(random_state),
        "tie_order": list(TIE_ORDER),
    }
    for name, value in expected.items():
        if protocol.get(name) != value:
            raise ValueError(f"Comparison protocol configuration mismatch: {name}.")
    return {"applied": True, "path": _display_path(protocol_path),
            "sha256": _sha256(protocol_path), "configuration_matches": True}


def _score(expected, predicted, labels) -> dict:
    return {
        "n": len(expected), "accuracy": float(accuracy_score(expected, predicted)),
        "f1_macro": float(f1_score(expected, predicted, labels=labels, average="macro", zero_division=0)),
        "classification_report": classification_report(expected, predicted, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
    }


def _prediction_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "source_row_index": frame.index,
        "description_sha256": frame["description"].map(lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()),
        "category": frame["category"], "text_base": frame["description"].map(extract_text_base),
    }, index=frame.index)


def _append_errors(errors, frame, predicted, model_id, dataset, case_ids=None):
    identifiers = case_ids if case_ids is not None else [f"RAW:{index}" for index in frame.index]
    for case_id, row, prediction in zip(identifiers, frame.itertuples(), predicted):
        if row.category != prediction:
            errors.append({"dataset": dataset, "model": model_id, "case_id": str(case_id),
                           "expected": row.category, "predicted": str(prediction), "description": row.description})


def run_comparison(
    data_path: str | Path = DEFAULT_DATA_PATH,
    holdout_path: str | Path = DEFAULT_HOLDOUT_PATH,
    diagnostics_path: str | Path = DEFAULT_DIAGNOSTICS_PATH,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    model_path: str | Path = DEFAULT_SELECTED_MODEL_PATH,
    protocol_path: str | Path | None = DEFAULT_PROTOCOL_PATH,
    random_state: int = 42, test_size: float = 0.2, n_splits: int = 4,
) -> dict:
    """Run fixed model selection without consulting the viewed or fresh holdout.

    CV uses the outer training partition only. The chosen candidate is locked
    before the historical outer test is scored. Selected and baseline pipelines
    are then refitted on the same full source corpus for one fresh-holdout check.
    """
    input_paths = {name: Path(path) for name, path in (
        ("training", data_path), ("holdout", holdout_path), ("diagnostics", diagnostics_path)
    )}
    protocol_path = Path(protocol_path) if protocol_path is not None else None
    if input_paths["training"].resolve() == DEFAULT_DATA_PATH.resolve() and VIEWED_HOLDOUT_PATH.is_file():
        input_paths["viewed_holdout"] = VIEWED_HOLDOUT_PATH
    report_dir, model_path = Path(report_dir), Path(model_path)
    output_paths = [(report_dir / f"{name}.csv").resolve() for name in OUTPUT_NAMES]
    output_paths += [(report_dir / "metrics.json").resolve(), model_path.resolve()]
    protected = {path.resolve() for path in input_paths.values()} | {
        DEFAULT_MODEL_PATH.resolve(), GROUPED_MODEL_PATH.resolve(),
        (PROJECT_ROOT / "data/evaluation/protocol_v1.json").resolve(),
    }
    if protocol_path is not None:
        protected.add(protocol_path.resolve())
    if set(output_paths) & protected or len(set(output_paths)) != len(output_paths):
        raise ValueError("Comparison outputs must be distinct and cannot replace inputs, protocols or previous models.")
    if any(path.is_relative_to(STAGE2_REPORT_DIR.resolve()) for path in output_paths):
        raise ValueError("Comparison must not overwrite the stage-2 evaluation reports.")
    fingerprints = {name: _sha256(path) for name, path in input_paths.items()}
    frozen_at = datetime.now(timezone.utc).isoformat()
    protocol_info = _validate_protocol(protocol_path, input_paths, fingerprints, random_state, test_size, n_splits)
    data, cleaning = load_training_data(input_paths["training"])
    raw = pd.read_csv(input_paths["training"])
    holdout = pd.read_csv(input_paths["holdout"], keep_default_na=False)
    diagnostics = pd.read_csv(input_paths["diagnostics"], keep_default_na=False)
    validation = validate_evaluation_data(data, holdout, diagnostics)
    raw_keys = set(raw["description"].dropna().astype(str).map(normalize_description))
    if raw_keys & set(holdout["description"].map(normalize_description)):
        raise ValueError("The fresh holdout overlaps a raw source description.")
    if "viewed_holdout" in input_paths:
        viewed = pd.read_csv(input_paths["viewed_holdout"], keep_default_na=False)
        if set(viewed["description"].map(normalize_description)) & set(holdout["description"].map(normalize_description)):
            raise ValueError("The fresh holdout overlaps a viewed v1 holdout description.")
        validation["viewed_holdout_normalized_exact_overlap"] = 0
    labels = sorted(data["category"].unique().tolist())
    outer_train, outer_test, outer_info = make_split(data, "grouped", test_size, random_state)
    folds = make_cv_folds(outer_train, n_splits, random_state)
    candidates = build_candidates(random_state)
    cv_predictions = _prediction_rows(outer_train)
    cv_predictions["cv_fold"] = pd.Series(pd.NA, index=outer_train.index, dtype="Int64")
    cv_scores, cv_results, errors = [], {}, []
    for _, validation_frame, info in folds:
        cv_predictions.loc[validation_frame.index, "cv_fold"] = info["fold"]
    for model_id in CANDIDATE_ORDER:
        predictions = pd.Series(index=outer_train.index, dtype="str")
        cv_results[model_id] = []
        for train, validation_frame, info in folds:
            model = clone(candidates[model_id])
            model.fit(train["description"], train["category"])
            predicted = model.predict(validation_frame["description"])
            predictions.loc[validation_frame.index] = predicted
            score = _score(validation_frame["category"], predicted, labels)
            cv_scores.append({"model": model_id, **{key: info[key] for key in (
                "fold", "n_train", "n_validation", "train_groups", "validation_groups"
            )}, **{key: score[key] for key in ("accuracy", "f1_macro")}})
            cv_results[model_id].append({"fold": info["fold"], **score})
            _append_errors(errors, validation_frame, predicted, model_id, "cv")
        if predictions.isna().any():
            raise ValueError("CV has incomplete out-of-fold predictions.")
        cv_predictions[f"{model_id}_prediction"] = predictions
    cv_scores = pd.DataFrame(cv_scores)
    selected_id = select_candidate(cv_scores)
    cv_means = cv_scores.groupby("model")["f1_macro"].mean()
    selection = {
        "model_id": selected_id, "criterion": "largest mean grouped-CV macro F1 on outer train only",
        "cv_f1_macro_mean": float(cv_means[selected_id]),
        "tie_order": list(TIE_ORDER), "tie_definition": "exact equality of unrounded CV means",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_before_outer_and_holdout": True,
    }

    outer_predictions = _prediction_rows(outer_test)
    outer_results = {}
    for model_id in CANDIDATE_ORDER:
        model = clone(candidates[model_id])
        model.fit(outer_train["description"], outer_train["category"])
        predicted = model.predict(outer_test["description"])
        outer_predictions[f"{model_id}_prediction"] = predicted
        outer_results[model_id] = _score(outer_test["category"], predicted, labels)
        _append_errors(errors, outer_test, predicted, model_id, "outer")

    # Selection is finished. These two refits use the same full source corpus;
    # the fresh holdout and qualitative diagnostics are never fitting inputs.
    full_selected = clone(candidates[selected_id])
    full_selected.fit(data["description"], data["category"])
    if selected_id == "word_logreg":
        full_baseline = full_selected
    else:
        full_baseline = clone(candidates["word_logreg"])
        full_baseline.fit(data["description"], data["category"])
    selected_prediction = full_selected.predict(holdout["description"])
    baseline_prediction = (selected_prediction if full_baseline is full_selected
                           else full_baseline.predict(holdout["description"]))
    holdout_predictions = holdout.assign(baseline_prediction=baseline_prediction,
                                         selected_prediction=selected_prediction)
    holdout_results = {"baseline": _score(holdout["category"], baseline_prediction, labels),
                       "selected": _score(holdout["category"], selected_prediction, labels)}
    _append_errors(errors, holdout, baseline_prediction, "word_logreg", "holdout", holdout["case_id"])
    if selected_id != "word_logreg":
        _append_errors(errors, holdout, selected_prediction, selected_id, "holdout", holdout["case_id"])
    selected_diagnostic = full_selected.predict(diagnostics["description"])
    baseline_diagnostic = (selected_diagnostic if full_baseline is full_selected
                           else full_baseline.predict(diagnostics["description"]))
    diagnostic_predictions = diagnostics.assign(baseline_prediction=baseline_diagnostic,
                                                 selected_prediction=selected_diagnostic)

    assignments = _prediction_rows(data)
    assignments["outer_partition"] = np.where(assignments.index.isin(outer_train.index), "train", "test")
    assignments["cv_fold"] = cv_predictions["cv_fold"].reindex(assignments.index).astype("Int64")
    summary_rows = []
    for model_id in CANDIDATE_ORDER:
        scores = cv_scores.loc[cv_scores["model"].eq(model_id)]
        summary_rows.append({
            "model": model_id, "cv_f1_macro_mean": float(scores["f1_macro"].mean()),
            "cv_f1_macro_std": float(scores["f1_macro"].std(ddof=0)),
            "cv_accuracy_mean": float(scores["accuracy"].mean()),
            "outer_accuracy": outer_results[model_id]["accuracy"],
            "outer_f1_macro": outer_results[model_id]["f1_macro"], "selected": model_id == selected_id,
        })
    error_table = pd.DataFrame(errors, columns=["dataset", "model", "case_id", "expected", "predicted", "description"])
    confusion_pairs = (error_table.groupby(["dataset", "model", "expected", "predicted"])
                        .size().rename("count").reset_index())
    if confusion_pairs.empty:
        confusion_pairs = pd.DataFrame(columns=["dataset", "model", "expected", "predicted", "count"])
    for name, path in input_paths.items():
        if _sha256(path) != fingerprints[name]:
            raise ValueError(f"Comparison input changed during fitting: {name}.")
    if protocol_info["applied"] and _sha256(protocol_path) != protocol_info["sha256"]:
        raise ValueError("Comparison protocol changed during fitting.")

    report_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tables = {
        "cv_scores": cv_scores, "summary": pd.DataFrame(summary_rows),
        "split_assignments": assignments, "cv_predictions": cv_predictions,
        "outer_predictions": outer_predictions, "holdout_predictions": holdout_predictions,
        "diagnostics_predictions": diagnostic_predictions, "errors": error_table,
        "confusion_pairs": confusion_pairs,
    }
    artifact_paths = {name: report_dir / f"{name}.csv" for name in tables}
    for name, table in tables.items():
        table.to_csv(artifact_paths[name], index=False, encoding="utf-8")
    joblib.dump(full_selected, model_path)
    artifact_paths.update({"model": model_path, "metrics": report_dir / "metrics.json"})
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_frozen_before_fit_at_utc": frozen_at,
        "config": {
            "labels": labels, "primary_seed": int(random_state), "test_size": float(test_size),
            "n_splits": int(n_splits), "candidate_specs": candidate_declarations(random_state),
            "tie_order": list(TIE_ORDER), "candidate_order": list(CANDIDATE_ORDER),
            "pipeline_params": {model_id: {name: _json_value(step.get_params())
                                           for name, step in model.named_steps.items()}
                                for model_id, model in candidates.items()},
            "cv_policy": "StratifiedKFold on unique outer-training text bases, mapped to all variants",
            "cv_std_definition": "population standard deviation (ddof=0), descriptive, not a confidence interval",
            "final_refit_policy": "selected and fixed word_logreg baseline refitted on the same full source data",
            "holdout_policy": "fresh v2 scored after selection, never used for fitting, model choice or threshold tuning",
        },
        "environment": {"python": platform.python_version(),
                        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib")}},
        "data": {
            **cleaning, "text_bases": data["description"].map(extract_text_base).nunique(),
            "inputs": {name: {"path": _display_path(path), "sha256": fingerprints[name]}
                       for name, path in input_paths.items()},
            "protocol": protocol_info, "validation": validation,
            "outer_split": outer_info, "final_training_rows": len(data),
            "holdout_sources": sorted(holdout["source"].unique()),
            "viewed_holdout_role": "overlap validation and provenance only; never fitted or predicted",
        },
        "selection": selection,
        "cv": {"folds": [info for _, _, info in folds], "results": cv_results,
               "all_outer_training_rows_validated_once": True},
        "outer": outer_results,
        "holdout": holdout_results,
        "diagnostics": {"n": len(diagnostics), "included_in_accuracy_f1": False,
                        "abstention_supported": False, "scores": "labels only; no probability or threshold comparison"},
        "artifacts": {name: _display_path(path) for name, path in artifact_paths.items()},
        "selected_model_sha256": _sha256(model_path),
        "limitations": [
            "The outer test was already inspected in stage 2; it is historical diagnostics, not an independent final test.",
            "Selection uses only mean grouped CV on the outer training partition; no outer or holdout score selects a model.",
            "Text bases are corpus-specific wrapper heuristics, not semantic-independent ground truth.",
            "Source and assistant-authored holdout data are synthetic, balanced and small; scores do not estimate operational quality.",
            "Final baseline and selected models use all source rows, so their fresh-holdout scores are not paired with outer-test scores of smaller-training models.",
            "The viewed v1 holdout is used only for overlap validation and provenance.",
            "Ambiguous and out-of-domain diagnostics have no single gold label and no aggregate accuracy or F1.",
            "The current prediction API always assigns a category; rejection and confidence calibration are outside this comparison.",
            "The application model and previous stage-2 model and reports remain separate from this selected full-data model.",
        ],
    }
    artifact_paths["metrics"].write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT_PATH)
    parser.add_argument("--diagnostics", type=Path, default=DEFAULT_DIAGNOSTICS_PATH)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_SELECTED_MODEL_PATH)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=4)
    args = parser.parse_args()
    try:
        report = run_comparison(args.data, args.holdout, args.diagnostics, args.report_dir,
                                args.model, args.protocol, args.random_state, args.test_size, args.folds)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Comparison failed: {error}\n")
    selected = report["selection"]
    print(f"Selected by grouped CV: {selected['model_id']}  macro F1={selected['cv_f1_macro_mean']:.4f}")
    for name, score in report["holdout"].items():
        print(f"Fresh holdout {name:8s} n={score['n']:4d} accuracy={score['accuracy']:.4f} macro F1={score['f1_macro']:.4f}")
    print(f"Report: {report['artifacts']['metrics']}")
    print(f"Selected full-data model: {report['artifacts']['model']}")


if __name__ == "__main__":
    main()
