"""Conservative demo routing with model-specific review gates.

The margin is an uncalibrated difference of linear decision scores. Context and
language checks are heuristics, not language identification or an OOD detector.
"""

from dataclasses import dataclass
from difflib import get_close_matches
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from sklearn.pipeline import Pipeline

from .predict import DEFAULT_PREDICTION_MODEL_PATH, MAX_DESCRIPTION_LENGTH, load_model, validate_description
from .routing import CATEGORY_TO_GROUP, DEFAULT_GROUP, route_incident
from .train import PROJECT_ROOT


DEFAULT_REVIEW_POLICY_PATH = PROJECT_ROOT / "models/incident_review_policy.json"
DEFAULT_MODEL_METADATA_PATH = PROJECT_ROOT / "models/incident_model_metadata.json"
POLICY_VERSION = "incidentflow-review-v1"
GATE_PARAMETERS = {
    "max_description_length": MAX_DESCRIPTION_LENGTH,
    "min_words": 3,
    "min_letters": 6,
    "min_ascii_letter_ratio": 0.8,
    "fuzzy_cutoff": 0.85,
}
IT_CONTEXT_TERMS = tuple(sorted({
    "access", "account", "adapter", "antivirus", "app", "application", "audio",
    "authentication", "authenticator", "backup", "battery", "bluetooth", "browser",
    "camera", "certificate", "chat", "client", "computer", "connection", "copier",
    "credential", "desktop", "device", "dhcp", "disk", "display", "dns", "dock",
    "document", "download", "drive", "email", "ethernet", "file", "firewall",
    "folder", "hardware", "headset", "inbox", "install", "internet", "keyboard",
    "laptop", "license", "login", "mail", "mailbox", "malware", "meeting",
    "memory", "mfa", "microphone", "monitor", "mouse", "network", "outbox",
    "outlook", "password", "permission", "phishing", "port", "print", "printer",
    "queue", "ransomware", "reboot", "router", "scan", "scanner", "screen",
    "security", "server", "signin", "software", "speaker", "spreadsheet", "sync",
    "teams", "toner", "tunnel", "usb", "video", "vpn", "webmail", "wifi",
    "windows", "wireless", "workstation",
}))
_WORDS = re.compile(r"[a-z]+")
_MESSAGES = {
    "insufficient_text": "Добавьте подробности: какой сервис или устройство не работает и что происходит.",
    "unsupported_language": "Модель обучена на английских описаниях. Опишите проблему на английском или передайте её оператору.",
    "no_it_context": "Не удалось выделить IT-контекст. Уточните сервис или устройство либо передайте обращение оператору.",
    "no_model_features": "Текст не содержит признаков из словаря модели; требуется ручная проверка.",
    "review_profile_unavailable": "Профиль проверки отсутствует или не соответствует модели. Требуется проверка оператора.",
    "automatic_recommendation_disabled": "Для этой версии не подготовлен подходящий порог рекомендации. Нужна ручная проверка.",
    "close_categories": "Оценки нескольких категорий близки. Уточните проблему или передайте обращение оператору.",
    "manual_requested": "Вы выбрали ручную проверку обращения.",
    "unknown_category": "Модель вернула категорию вне настроенного справочника; требуется проверка оператора.",
}


@dataclass
class RuntimeBundle:
    model: Pipeline
    policy: dict | None
    metadata: dict
    policy_valid: bool
    warnings: list[str]


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_fingerprint(
    model_path: str | Path = DEFAULT_PREDICTION_MODEL_PATH,
    policy_path: str | Path = DEFAULT_REVIEW_POLICY_PATH,
    metadata_path: str | Path = DEFAULT_MODEL_METADATA_PATH,
) -> str:
    """Content key for app caching; changed, absent and unreadable files differ."""
    values = []
    for path in map(Path, (model_path, policy_path, metadata_path)):
        try:
            value = file_sha256(path) if path.is_file() else "missing"
        except OSError as error:
            value = f"unreadable:{type(error).__name__}"
        values.append(f"{path.resolve()}:{value}")
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("The artifact must be a JSON object.")
    return value


def load_runtime(
    model_path: str | Path = DEFAULT_PREDICTION_MODEL_PATH,
    policy_path: str | Path = DEFAULT_REVIEW_POLICY_PATH,
    metadata_path: str | Path = DEFAULT_MODEL_METADATA_PATH,
) -> RuntimeBundle:
    """Load a model and validate the advisory profile against its exact bytes.

    Missing/invalid review assets disable recommendations. They do not prevent
    an operator from inspecting a provisional prediction from a fitted model.
    """
    model_path, policy_path, metadata_path = map(Path, (model_path, policy_path, metadata_path))
    model = load_model(model_path)
    digest = file_sha256(model_path)
    classes = [str(value) for value in model.classes_]
    warnings, metadata, policy = [], {}, None
    metadata_valid = False
    try:
        candidate = _read_json(metadata_path)
        if candidate.get("schema_version") != 1 or candidate.get("model_sha256") != digest:
            raise ValueError("Model metadata hash/schema mismatch.")
        if candidate.get("classes") != classes:
            raise ValueError("Model metadata class mismatch.")
        for field in ("model_id", "model_name", "model_version"):
            if not isinstance(candidate.get(field), str) or not candidate[field].strip():
                raise ValueError("Model metadata identity is missing.")
        if "benchmark" in candidate and not isinstance(candidate["benchmark"], dict):
            raise ValueError("Model benchmark metadata must be an object.")
        rows = candidate.get("training_rows")
        if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0):
            raise ValueError("Training row count must be a positive integer.")
        source = candidate.get("training_source")
        if source is not None and not (isinstance(source, str) or (
            isinstance(source, list) and all(isinstance(item, str) for item in source)
        )):
            raise ValueError("Training source must be text or a list of text values.")
        benchmark = candidate.get("benchmark", {})
        count = benchmark.get("n")
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count <= 0):
            raise ValueError("Benchmark size must be a positive integer.")
        for field in ("accuracy", "f1_macro"):
            value = benchmark.get(field)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError("Benchmark metrics must be finite values between zero and one.")
        metadata, metadata_valid = candidate, True
    except (OSError, ValueError, TypeError, KeyError):
        warnings.append("Описание версии модели недоступно или не соответствует её файлу.")
    policy_valid = False
    try:
        candidate = _read_json(policy_path)
        threshold = candidate.get("margin_threshold")
        enabled = candidate.get("auto_recommendation_enabled")
        if candidate.get("schema_version") != 1 or candidate.get("policy_version") != POLICY_VERSION:
            raise ValueError("Unknown review-policy version.")
        if candidate.get("model_sha256") != digest or not isinstance(enabled, bool):
            raise ValueError("Review policy is not bound to this model.")
        if candidate.get("gate_parameters") != GATE_PARAMETERS:
            raise ValueError("Input gates differ from the registered profile.")
        if candidate.get("it_context_terms") != list(IT_CONTEXT_TERMS):
            raise ValueError("Context vocabulary differs from the profile.")
        if enabled:
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise ValueError("A finite review margin is required.")
            if not math.isfinite(threshold) or threshold < 0:
                raise ValueError("A nonnegative finite review margin is required.")
        elif threshold is not None:
            raise ValueError("A disabled policy must have no recommendation threshold.")
        if not metadata_valid or candidate.get("model_id") != metadata["model_id"]:
            raise ValueError("Verified model metadata is required for recommendations.")
        policy, policy_valid = candidate, True
    except (OSError, ValueError, TypeError, KeyError):
        warnings.append("Профиль ручной проверки отсутствует или устарел. Обращения направляются оператору.")
    return RuntimeBundle(model, policy, metadata, policy_valid, warnings)


def _reason(code: str) -> dict[str, str]:
    return {"code": code, "message": _MESSAGES[code]}


@lru_cache(maxsize=4096)
def _context_match(word: str) -> str | None:
    if word in IT_CONTEXT_TERMS:
        return word
    if len(word) >= 5:
        close = get_close_matches(word, IT_CONTEXT_TERMS, n=1, cutoff=GATE_PARAMETERS["fuzzy_cutoff"])
        return close[0] if close else None
    return None


def input_eligibility(description: str) -> tuple[str, list[dict], dict]:
    """Apply the same fixed input heuristics during preparation and serving."""
    text = validate_description(description)
    letters = [character for character in text if character.isalpha()]
    ascii_letters = sum(character.isascii() for character in letters)
    ratio = ascii_letters / len(letters) if letters else 0.0
    words = [word for word in _WORDS.findall(text.casefold()) if len(word) >= 2]
    reasons = []
    if len(letters) < GATE_PARAMETERS["min_letters"] or len(words) < GATE_PARAMETERS["min_words"]:
        reasons.append(_reason("insufficient_text"))
    if letters and ratio < GATE_PARAMETERS["min_ascii_letter_ratio"]:
        reasons.append(_reason("unsupported_language"))
    recognized = set()
    for word in words:
        match = _context_match(word)
        if match:
            recognized.add(match)
    if not recognized:
        reasons.append(_reason("no_it_context"))
    signals = {"word_count": len(words), "ascii_letter_ratio": ratio,
               "matched_context_terms": sorted(recognized)}
    return text, reasons, signals


def decision_scores(model: Pipeline, descriptions) -> np.ndarray:
    """Return one score per class, including the binary SVC convention."""
    classes = [str(value) for value in model.classes_]
    scores = np.asarray(model.decision_function(descriptions), dtype=float)
    if scores.ndim == 1 and len(classes) == 2 and scores.size == len(descriptions):
        scores = np.column_stack([-scores, scores])
    if scores.ndim != 2 or scores.shape != (len(descriptions), len(classes)):
        raise ValueError("The classifier returned an unsupported decision-score shape.")
    if len(classes) < 2 or not np.isfinite(scores).all():
        raise ValueError("The classifier returned invalid decision scores.")
    return scores


def decision_details(model: Pipeline, text: str) -> tuple[str, list[str], float | None, bool]:
    """Return label order and top-two score gap; never convert it to percent."""
    vectorizer = model.named_steps.get("tfidf")
    if vectorizer is not None:
        vector = vectorizer.transform([text])
        if hasattr(vector, "nnz") and vector.nnz == 0:
            return "", [], None, False
    prediction = str(model.predict([text])[0])
    classes = [str(value) for value in model.classes_]
    row = decision_scores(model, [text])[0]
    order = np.argsort(-row, kind="stable")
    alternatives = [classes[index] for index in order[:3]]
    margin = float(row[order[0]] - row[order[1]])
    if prediction != alternatives[0]:
        # A tie-breaking inconsistency is handled conservatively as a review.
        margin = 0.0
        alternatives = ([prediction] + [label for label in alternatives if label != prediction])[:3]
    return prediction, alternatives, margin, True


def triage_incident(description: str, bundle: RuntimeBundle, force_review: bool = False) -> dict:
    """Make a preliminary recommendation or route the case to an operator."""
    text, reasons, signals = input_eligibility(description)
    result = {
        "description": text, "status": "needs_review", "category": None,
        "suggested_category": None, "assignment_group": DEFAULT_GROUP,
        "alternatives": [], "review_reasons": reasons,
        "model_id": bundle.metadata.get("model_id", "unverified"),
        "model_version": bundle.metadata.get("model_version", "unverified"),
        "signals": {**signals, "margin": None, "threshold": None},
    }
    if force_review:
        reasons.append(_reason("manual_requested"))
    if any(item["code"] != "manual_requested" for item in reasons):
        return result
    try:
        prediction, alternatives, margin, has_features = decision_details(bundle.model, text)
    except Exception as error:
        raise ValueError("Не удалось обработать описание выбранной моделью. Проверьте файлы модели и профиля.") from error
    if not has_features:
        reasons.append(_reason("no_model_features"))
        return result
    if prediction not in CATEGORY_TO_GROUP or any(label not in CATEGORY_TO_GROUP for label in alternatives):
        reasons.append(_reason("unknown_category"))
        return result
    result.update(suggested_category=prediction, alternatives=alternatives)
    result["signals"]["margin"] = margin
    if not bundle.policy_valid or bundle.policy is None:
        reasons.append(_reason("review_profile_unavailable"))
    elif not bundle.policy["auto_recommendation_enabled"]:
        reasons.append(_reason("automatic_recommendation_disabled"))
    else:
        threshold = float(bundle.policy["margin_threshold"])
        result["signals"]["threshold"] = threshold
        if margin is None or margin <= 0 or margin < threshold:
            reasons.append(_reason("close_categories"))
    if not reasons:
        result.update(status="recommended", category=prediction,
                      assignment_group=route_incident(prediction))
    return result
