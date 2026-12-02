"""Compare a fixed classifier on row splits, text-base splits and frozen cases."""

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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .data import extract_text_base, make_split, normalize_description, prepare_training_data, validate_evaluation_data
from .train import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH, PROJECT_ROOT, build_pipeline


DEFAULT_HOLDOUT_PATH = PROJECT_ROOT / "data/evaluation/incidentflow_holdout_v1.csv"
DEFAULT_DIAGNOSTICS_PATH = PROJECT_ROOT / "data/evaluation/incidentflow_diagnostics_v1.csv"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports/evaluation"
DEFAULT_GROUPED_MODEL_PATH = PROJECT_ROOT / "models/incident_classifier_grouped.joblib"
DEFAULT_SEEDS = (7, 21, 42, 84, 123)
PROTOCOL_PATH = PROJECT_ROOT / "data/evaluation/protocol_v1.json"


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


def _registered_protocol(input_paths, fingerprints, random_state, test_size, seeds) -> dict:
    if not PROTOCOL_PATH.is_file():
        return {"applied": False, "reason": "No registered protocol file exists."}
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    registered_files = protocol.get("data_files", {})
    if set(input_paths) - set(registered_files):
        raise ValueError("Registered protocol is missing input-file declarations.")
    matching_paths = all(
        (PROJECT_ROOT / registered_files[name]["path"]).resolve() == path.resolve()
        for name, path in input_paths.items()
    )
    if not matching_paths:
        return {"applied": False, "reason": "Custom input paths; the registered default-data protocol does not apply."}
    for name in input_paths:
        if fingerprints[name] != registered_files[name]["sha256"]:
            raise ValueError(f"Registered protocol hash mismatch: {name}. Restore the frozen input or register a new protocol.")
    registered_config = {key: protocol.get(key) for key in ("primary_seed", "test_size", "sensitivity_seeds")}
    matching_config = (
        registered_config["primary_seed"] == random_state
        and registered_config["test_size"] == test_size
        and registered_config["sensitivity_seeds"] == seeds
    )
    return {"applied": True, "path": _display_path(PROTOCOL_PATH), "sha256": _sha256(PROTOCOL_PATH),
            "configuration_matches": matching_config, "registered_config": registered_config}


def _score(expected, predicted, labels: list[str]) -> dict:
    return {
        "n": len(expected),
        "accuracy": float(accuracy_score(expected, predicted)),
        "f1_macro": float(f1_score(expected, predicted, labels=labels, average="macro", zero_division=0)),
        "classification_report": classification_report(
            expected, predicted, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
    }


def _predictions(model, descriptions: pd.Series, regime: str) -> pd.DataFrame:
    probabilities = model.predict_proba(descriptions)
    classes = model.classes_
    top_indexes = np.argsort(-probabilities, axis=1, kind="stable")[:, :3]
    top3 = [
        json.dumps([
            {"category": str(classes[index]), "probability": round(float(row[index]), 6)}
            for index in indexes
        ])
        for row, indexes in zip(probabilities, top_indexes)
    ]
    return pd.DataFrame({
        f"{regime}_prediction": model.predict(descriptions),
        f"{regime}_confidence": probabilities.max(axis=1),
        f"{regime}_top3": top3,
    }, index=descriptions.index)


def run_evaluation(
    data_path: str | Path = DEFAULT_DATA_PATH,
    holdout_path: str | Path = DEFAULT_HOLDOUT_PATH,
    diagnostics_path: str | Path = DEFAULT_DIAGNOSTICS_PATH,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    model_path: str | Path = DEFAULT_GROUPED_MODEL_PATH,
    random_state: int = 42,
    test_size: float = 0.2,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> dict:
    """Run the predeclared experiment without tuning on the holdout.

    The primary seed is fixed before scoring. Other seeds quantify descriptive
    sensitivity of internal grouped evaluation; they never select a model or
    receive holdout scores. The existing app model is not replaced.
    """
    data_path, holdout_path, diagnostics_path = map(Path, (data_path, holdout_path, diagnostics_path))
    report_dir, model_path = Path(report_dir), Path(model_path)
    evaluation_seeds = list(dict.fromkeys([*(int(seed) for seed in seeds), int(random_state)]))
    if model_path.resolve() == DEFAULT_MODEL_PATH.resolve():
        raise ValueError("Evaluation must not replace the baseline app model; choose a different --model path.")
    input_paths = {"training": data_path, "holdout": holdout_path, "diagnostics": diagnostics_path}
    output_names = ["scores.csv", "sensitivity.csv", "split_assignments.csv", "holdout_predictions.csv",
                    "diagnostics_predictions.csv", "errors.csv", "metrics.json"]
    output_paths = [(report_dir / name).resolve() for name in output_names] + [model_path.resolve()]
    protected_paths = {path.resolve() for path in input_paths.values()} | {PROTOCOL_PATH.resolve(), DEFAULT_MODEL_PATH.resolve()}
    if set(output_paths) & protected_paths or len(set(output_paths)) != len(output_paths):
        raise ValueError("Evaluation outputs must be distinct and must not overwrite input CSVs, protocol or the app model.")
    frozen_at = datetime.now(timezone.utc).isoformat()
    fingerprints = {name: _sha256(path) for name, path in input_paths.items()}
    protocol = _registered_protocol(input_paths, fingerprints, random_state, test_size, evaluation_seeds)

    raw = pd.read_csv(data_path)
    data = prepare_training_data(raw)
    holdout = pd.read_csv(holdout_path, keep_default_na=False)
    diagnostics = pd.read_csv(diagnostics_path, keep_default_na=False)
    checks = validate_evaluation_data(data, holdout, diagnostics)
    # Also include valid descriptions removed because their training label was
    # empty: no raw source text may be reused as a separate evaluation case.
    raw_keys = set(raw["description"].dropna().astype(str).map(normalize_description))
    for label, frame in (("holdout", holdout), ("diagnostics", diagnostics)):
        if raw_keys & set(frame["description"].map(normalize_description)):
            raise ValueError(f"Normalized exact text overlap between raw training CSV and {label}.")
    labels = sorted(data["category"].unique().tolist())
    partitions, split_info = {}, {}
    for regime in ("random", "grouped"):
        train, test, info = make_split(data, regime, test_size, random_state)
        partitions[regime] = (train, test)
        split_info[regime] = info

    models, results, errors = {}, {}, []
    holdout_predictions = holdout.copy()
    diagnostic_predictions = diagnostics.copy()
    score_rows = []
    for regime, (train, test) in partitions.items():
        model = build_pipeline(random_state)
        model.fit(train["description"], train["category"])
        models[regime] = model
        internal_predictions = model.predict(test["description"])
        hp = _predictions(model, holdout["description"], regime)
        dp = _predictions(model, diagnostics["description"], regime)
        holdout_predictions = holdout_predictions.join(hp)
        diagnostic_predictions = diagnostic_predictions.join(dp)
        results[regime] = {
            "internal": _score(test["category"], internal_predictions, labels),
            "holdout": _score(holdout["category"], hp[f"{regime}_prediction"], labels),
            "holdout_by_kind": {},
        }
        for kind in sorted(holdout["kind"].unique()):
            selected = holdout["kind"].eq(kind)
            results[regime]["holdout_by_kind"][kind] = _score(
                holdout.loc[selected, "category"], hp.loc[selected, f"{regime}_prediction"], labels
            )
        for dataset_name in ("internal", "holdout"):
            metric = results[regime][dataset_name]
            score_rows.append({"regime": regime, "dataset": dataset_name,
                               **{key: metric[key] for key in ("n", "accuracy", "f1_macro")}})
        for index, row, prediction in zip(test.index, test.itertuples(), internal_predictions):
            if row.category != prediction:
                errors.append({"regime": regime, "dataset": "internal", "case_id": f"RAW:{index}",
                               "expected": row.category, "predicted": str(prediction), "description": row.description})
        for row, prediction in zip(holdout.itertuples(), hp[f"{regime}_prediction"]):
            if row.category != prediction:
                errors.append({"regime": regime, "dataset": "holdout", "case_id": row.case_id,
                               "expected": row.category, "predicted": str(prediction), "description": row.description})

    # Each ambiguous case can have several plausible interpretations. Expose a
    # per-case observation without treating these as single-label accuracy.
    for regime in models:
        diagnostic_predictions[f"{regime}_in_candidate_set"] = [
            prediction in row.candidate_categories.split("|") if row.kind == "ambiguous" else None
            for row, prediction in zip(diagnostics.itertuples(), diagnostic_predictions[f"{regime}_prediction"])
        ]

    sensitivity_rows = []
    for seed in evaluation_seeds:
        if seed == random_state:
            info = split_info["grouped"]
            metric = results["grouped"]["internal"]
        else:
            train, test, info = make_split(data, "grouped", test_size, seed)
            model = build_pipeline(seed)
            model.fit(train["description"], train["category"])
            metric = _score(test["category"], model.predict(test["description"]), labels)
        sensitivity_rows.append({
            "seed": seed,
            **{key: info[key] for key in ("train_rows", "test_rows", "train_groups", "test_groups")},
            **{key: metric[key] for key in ("accuracy", "f1_macro")},
        })
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity_summary = {
        name: {"mean": float(sensitivity[name].mean()), "std": float(sensitivity[name].std(ddof=0)),
               "min": float(sensitivity[name].min()), "max": float(sensitivity[name].max())}
        for name in ("accuracy", "f1_macro")
    }

    assignments = pd.DataFrame({
        "source_row_index": data.index,
        "description_sha256": data["description"].map(lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()),
        "category": data["category"],
        "text_base": data["description"].map(extract_text_base),
    }, index=data.index)
    for regime, (train, test) in partitions.items():
        assignments[f"{regime}_partition"] = np.where(assignments.index.isin(train.index), "train", "test")
    for name, path in input_paths.items():
        if _sha256(path) != fingerprints[name]:
            raise ValueError(f"Input CSV changed during evaluation: {name}.")
    if protocol["applied"] and _sha256(PROTOCOL_PATH) != protocol["sha256"]:
        raise ValueError("Registered protocol changed during evaluation.")

    report_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    csv_tables = {
        "scores": pd.DataFrame(score_rows),
        "sensitivity": sensitivity,
        "split_assignments": assignments,
        "holdout_predictions": holdout_predictions,
        "diagnostics_predictions": diagnostic_predictions,
        "errors": pd.DataFrame(errors, columns=["regime", "dataset", "case_id", "expected", "predicted", "description"]),
    }
    artifact_paths = {name: report_dir / f"{name}.csv" for name in csv_tables}
    for name, table in csv_tables.items():
        table.to_csv(artifact_paths[name], index=False, encoding="utf-8")
    joblib.dump(models["grouped"], model_path)
    artifact_paths.update({"model": model_path, "metrics": report_dir / "metrics.json"})
    reference = build_pipeline(random_state)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_frozen_before_fit_at_utc": frozen_at,
        "config": {
            "labels": labels, "primary_seed": int(random_state), "sensitivity_seeds": evaluation_seeds,
            "test_size": float(test_size), "algorithm": "TF-IDF (1, 2) + LogisticRegression",
            "pipeline_params": {name: _json_value(step.get_params()) for name, step in reference.named_steps.items()},
            "grouping_rule": "synthetic_incidentflow_v1 wrappers; EDA extract_text_base, version 1",
            "group_split_policy": "stratified train_test_split on one row per text base; all variants stay together",
            "model_selection": "fixed primary seed; no hyperparameter or threshold tuning; other seeds are descriptive",
            "holdout_role": "same frozen cases scored once per predeclared primary model; excluded from fitting and seed selection",
        },
        "environment": {
            "python": platform.python_version(),
            "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib")},
        },
        "data": {
            "inputs": {name: {"path": _display_path(path), "sha256": fingerprints[name]} for name, path in input_paths.items()},
            "protocol": protocol,
            "rows_read": len(raw), "rows_used": len(data), "text_bases": data["description"].map(extract_text_base).nunique(),
            "training_sources": sorted(raw["source"].astype(str).unique()) if "source" in raw else [],
            "holdout_sources": sorted(holdout["source"].unique()),
            "diagnostic_sources": sorted(diagnostics["source"].unique()),
            "validation": checks,
        },
        "splits": split_info,
        "results": results,
        "sensitivity": {"summary": sensitivity_summary, "std_definition": "population standard deviation (ddof=0), not a confidence interval"},
        "diagnostics": {"n": len(diagnostics), "included_in_accuracy_f1": False, "abstention_supported": False,
                        "probabilities": "raw LogisticRegression probabilities, not independently calibrated"},
        "artifacts": {name: _display_path(path) for name, path in artifact_paths.items()},
        "grouped_model_sha256": _sha256(model_path),
        "limitations": [
            "The source corpus is synthetic; a text base is a formal wrapper heuristic, not a semantic ground truth.",
            "The holdout is assistant-authored with predefined labels, not real incidents or an independent external organization dataset.",
            "Primary seed and classifier settings were fixed before scoring; no best seed was selected.",
            "Only eight source text bases per category make grouped scores sensitive to the selected bases.",
            "Holdout size is small; repeated use for later tuning would invalidate its test-only role.",
            "Ambiguous and out-of-domain diagnostics have no single gold category and are excluded from accuracy and F1.",
            "The current prediction API always assigns a category; confidence is uncalibrated and no rejection threshold was tuned.",
            "The original baseline app model remains separate from the grouped evaluation model.",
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
    parser.add_argument("--model", type=Path, default=DEFAULT_GROUPED_MODEL_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    try:
        report = run_evaluation(args.data, args.holdout, args.diagnostics, args.report_dir,
                                args.model, args.random_state, args.test_size)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    for regime in ("random", "grouped"):
        for dataset in ("internal", "holdout"):
            metric = report["results"][regime][dataset]
            print(f"{regime:7s} {dataset:8s} n={metric['n']:4d}  accuracy={metric['accuracy']:.4f}  macro F1={metric['f1_macro']:.4f}")
    print(f"Report: {report['artifacts']['metrics']}")
    print(f"Grouped model: {report['artifacts']['model']}")


if __name__ == "__main__":
    main()
