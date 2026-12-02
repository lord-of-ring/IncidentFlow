"""Shared cleaning and evaluation splits for the IncidentFlow coursework data.

``extract_text_base`` diagnoses the known wrappers in the v1 synthetic corpus.
It is a corpus-specific grouping rule, not semantic clustering or model input.
"""

from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import train_test_split


_PREFIX = re.compile(
    r"^(?:Since this morning, |Issue: |After the latest update, |After reboot, |"
    r"User reports that |Please help: |On the company laptop, )"
)
_SUFFIX = re.compile(
    r" (?:User is working remotely|Issue affects only one device|"
    r"No recent hardware changes were made|Problem occurs both before and after reboot|"
    r"Error appears intermittently)\.$"
)


def extract_text_base(text: str) -> str:
    """Remove the explicitly listed v1 wrappers, exactly as in the EDA notebook."""
    core = _PREFIX.sub("", text).split(". ", 1)[0]
    return _SUFFIX.sub("", core)


def normalize_description(text: str) -> str:
    """Conservative comparison key used to reject evaluation-set overlaps."""
    return " ".join(text.casefold().split())


def prepare_training_data(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the original train.py cleaning; preserve the CSV row indexes."""
    missing = {"description", "category"} - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")
    data = data[["description", "category"]].dropna().copy()
    for column in ("description", "category"):
        data[column] = data[column].astype(str).str.strip()
    data = data.loc[(data["description"] != "") & (data["category"] != "")]
    if data.groupby("description")["category"].nunique().gt(1).any():
        raise ValueError("The same description has conflicting categories in the CSV.")
    data = data.drop_duplicates(subset="description")
    counts = data["category"].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("Training needs at least two categories with two unique texts each.")
    return data


def load_training_data(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Read and clean without writing to the source file."""
    raw = pd.read_csv(path)
    data = prepare_training_data(raw)
    return data, {
        "rows_read": len(raw),
        "rows_used": len(data),
        "rows_removed": len(raw) - len(data),
    }


def make_split(
    data: pd.DataFrame,
    strategy: str = "random",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Stratify either rows or unique text bases, then audit the partition.

    A group-stratified split samples bases within categories. The requested
    fraction therefore applies to bases; its fraction of rows may differ.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if strategy not in {"random", "grouped"}:
        raise ValueError("strategy must be 'random' or 'grouped'.")
    if not data.index.is_unique or data["description"].duplicated().any():
        raise ValueError("Splitting requires unique row indexes and deduplicated descriptions.")
    bases = data["description"].map(extract_text_base)
    if strategy == "random":
        train, test = train_test_split(
            data, test_size=test_size, random_state=random_state, stratify=data["category"]
        )
    else:
        groups = data.assign(text_base=bases)[["text_base", "category"]].drop_duplicates()
        if groups.groupby("text_base")["category"].nunique().gt(1).any():
            raise ValueError("A text base has conflicting categories; grouping needs review.")
        if groups["category"].value_counts().min() < 2:
            raise ValueError("Grouped evaluation needs two or more bases in every category.")
        train_groups, test_groups = train_test_split(
            groups, test_size=test_size, random_state=random_state, stratify=groups["category"]
        )
        train = data.loc[bases.isin(train_groups["text_base"])].copy()
        test = data.loc[bases.isin(test_groups["text_base"])].copy()
    train_bases = set(train["description"].map(extract_text_base))
    test_bases = set(test["description"].map(extract_text_base))
    exact_overlap = set(train["description"]) & set(test["description"])
    group_overlap = train_bases & test_bases
    classes = set(data["category"])
    if set(train["category"]) != classes or set(test["category"]) != classes:
        raise ValueError("Every category must occur in both training and test partitions.")
    if exact_overlap or (strategy == "grouped" and group_overlap):
        raise ValueError("Evaluation split contains prohibited overlapping texts or bases.")
    seen = test["description"].map(extract_text_base).isin(train_bases)
    info = {
        "strategy": strategy,
        "random_state": int(random_state),
        "requested_test_size": float(test_size),
        "test_size_unit": "text_bases" if strategy == "grouped" else "rows",
        "train_rows": len(train),
        "test_rows": len(test),
        "test_row_fraction": len(test) / len(data),
        "train_groups": len(train_bases),
        "test_groups": len(test_bases),
        "exact_text_overlap": len(exact_overlap),
        "text_base_overlap": len(group_overlap),
        "test_rows_with_seen_base": int(seen.sum()),
        "train_class_counts": {str(k): int(v) for k, v in train["category"].value_counts().sort_index().items()},
        "test_class_counts": {str(k): int(v) for k, v in test["category"].value_counts().sort_index().items()},
    }
    return train, test, info


def _validate_table(frame: pd.DataFrame, required: set[str], label: str, allow_empty=()) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError(f"{label} must contain at least one case.")
    for column in required - set(allow_empty):
        values = frame[column]
        if values.isna().any() or values.astype(str).str.strip().eq("").any():
            raise ValueError(f"{label} has an empty required field: {column}.")
        if values.astype(str).ne(values.astype(str).str.strip()).any():
            raise ValueError(f"{label} has surrounding whitespace in {column}.")
    for column in ("case_id", "description"):
        values = frame[column].astype(str)
        keys = values.map(normalize_description) if column == "description" else values
        if keys.duplicated().any():
            raise ValueError(f"{label} has duplicate {column} values.")


def validate_evaluation_data(
    training: pd.DataFrame, holdout: pd.DataFrame, diagnostics: pd.DataFrame
) -> dict:
    """Reject overlap and invalid gold labels before fitting any classifier.

    Diagnostics deliberately have no single gold category and are never
    included in accuracy/F1. No cases are silently removed or relabelled.
    """
    _validate_table(holdout, {"case_id", "description", "category", "kind", "source"}, "Holdout")
    _validate_table(
        diagnostics,
        {"case_id", "description", "kind", "candidate_categories", "note", "source"},
        "Diagnostics", allow_empty={"candidate_categories"},
    )
    classes = set(training["category"])
    if not set(holdout["category"]).issubset(classes):
        raise ValueError("Holdout contains unknown category labels.")
    if set(holdout["category"]) != classes:
        raise ValueError("Holdout must cover every training category.")
    if not set(holdout["kind"]).issubset({"clean", "typo"}):
        raise ValueError("Holdout kind must be 'clean' or 'typo'.")
    if not set(diagnostics["kind"]).issubset({"ambiguous", "out_of_domain"}):
        raise ValueError("Diagnostics kind must be 'ambiguous' or 'out_of_domain'.")
    for row in diagnostics.itertuples(index=False):
        value = row.candidate_categories
        if not isinstance(value, str):
            raise ValueError("Diagnostic candidate_categories must be a string (empty for OOD).")
        candidates = value.split("|") if value else []
        if row.kind == "ambiguous":
            if not 2 <= len(set(candidates)) <= 3 or len(candidates) != len(set(candidates)):
                raise ValueError("Ambiguous cases need two or three distinct candidate categories.")
            if not set(candidates).issubset(classes):
                raise ValueError("Diagnostics contains unknown candidate category labels.")
        elif candidates:
            raise ValueError("Out-of-domain cases must have empty candidate_categories.")
    if set(holdout["case_id"]) & set(diagnostics["case_id"]):
        raise ValueError("Holdout and diagnostics must have distinct case IDs.")

    keys = {
        "training": set(training["description"].map(normalize_description)),
        "holdout": set(holdout["description"].map(normalize_description)),
        "diagnostics": set(diagnostics["description"].map(normalize_description)),
    }
    for first, second in (("training", "holdout"), ("training", "diagnostics"), ("holdout", "diagnostics")):
        if keys[first] & keys[second]:
            raise ValueError(f"Normalized exact text overlap between {first} and {second}.")
    training_bases = set(training["description"].map(extract_text_base).map(normalize_description))
    holdout_bases = set(holdout["description"].map(extract_text_base).map(normalize_description))
    if training_bases & holdout_bases:
        raise ValueError("Holdout contains a text base already present in training data.")
    return {
        "normalized_exact_overlaps": 0,
        "holdout_text_base_overlap": 0,
        "holdout_rows": len(holdout),
        "diagnostic_rows": len(diagnostics),
        "holdout_class_counts": {str(k): int(v) for k, v in holdout["category"].value_counts().sort_index().items()},
        "holdout_kind_counts": {str(k): int(v) for k, v in holdout["kind"].value_counts().sort_index().items()},
        "diagnostic_kind_counts": {str(k): int(v) for k, v in diagnostics["kind"].value_counts().sort_index().items()},
    }
