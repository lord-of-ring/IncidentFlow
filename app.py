"""Local demo: python -m streamlit run app.py."""

import json
import logging
import os
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from incidentflow.predict import DEFAULT_PREDICTION_MODEL_PATH
from incidentflow.triage import (
    DEFAULT_MODEL_METADATA_PATH,
    DEFAULT_REVIEW_POLICY_PATH,
    load_runtime,
    runtime_fingerprint,
    triage_incident,
)

LOGGER = logging.getLogger(__name__)
MAX_DESCRIPTION_LENGTH = 5000
EXAMPLES = {
    "VPN": "I cannot establish the corporate VPN tunnel from my home connection.",
    "Печать": "The office printer queue is stuck and no documents are printing.",
    "Нужен оператор": "Something is not working, please help me understand what to do.",
}
CATEGORY_NAMES = {
    "Access": "Учётные записи и доступ",
    "Collaboration": "Совместная работа",
    "Email": "Электронная почта",
    "Hardware": "Оборудование",
    "Network": "Сеть",
    "Printing": "Печать",
    "Security": "Информационная безопасность",
    "Software": "Приложения",
    "VPN": "Удалённый доступ",
}


@st.cache_resource(show_spinner=False)
def cached_runtime(model_path: str, policy_path: str, metadata_path: str, fingerprint: str):
    """The content fingerprint invalidates cached artifacts after replacement."""
    return load_runtime(model_path, policy_path, metadata_path)


def clear_result() -> None:
    for key in ("last_submission", "input_notice", "input_error"):
        st.session_state.pop(key, None)


def use_example(text: str) -> None:
    st.session_state["description"] = text
    st.session_state["force_review"] = False
    clear_result()


def reset_form() -> None:
    st.session_state["description"] = ""
    st.session_state["force_review"] = False
    clear_result()


def category_label(category: str) -> str:
    translated = CATEGORY_NAMES.get(category)
    return f"{category} · {translated}" if translated else category


st.set_page_config(page_title="IncidentFlow", page_icon="🎫", layout="wide")
st.title("IncidentFlow")
st.write("Категория IT-обращения и рекомендуемая группа поддержки.")
st.caption("Опишите проблему на английском языке. Результат — предварительная рекомендация для проверки оператором.")

model_path = str(Path(os.environ.get("INCIDENTFLOW_MODEL_PATH", DEFAULT_PREDICTION_MODEL_PATH)))
policy_path = str(Path(os.environ.get("INCIDENTFLOW_POLICY_PATH", DEFAULT_REVIEW_POLICY_PATH)))
metadata_path = str(Path(os.environ.get("INCIDENTFLOW_METADATA_PATH", DEFAULT_MODEL_METADATA_PATH)))
try:
    fingerprint = runtime_fingerprint(model_path, policy_path, metadata_path)
    bundle = cached_runtime(model_path, policy_path, metadata_path, fingerprint)
except Exception:
    LOGGER.warning("The demo model could not be loaded.", exc_info=True)
    st.error("Модель недоступна. Подготовьте выбранную модель и профиль проверки, затем обновите страницу.")
    st.code(
        ".\\.venv\\Scripts\\python.exe -m incidentflow.compare\n"
        ".\\.venv\\Scripts\\python.exe -m incidentflow.prepare_demo --register-protocol",
        language="powershell",
    )
    st.stop()

metadata = bundle.metadata or {}
model_name = metadata.get("model_name", "Выбранная модель IncidentFlow")
model_version = metadata.get("model_version", "профиль не подтверждён")
st.caption(f"Модель: {model_name} · {model_version}")

if not bundle.policy_valid:
    st.warning("Автоматическая рекомендация недоступна: профиль проверки не подтверждён. Все обращения потребуют ручной проверки в Service Desk.")
    with st.expander("Как восстановить профиль проверки"):
        st.write("Подготовьте профиль для текущей версии модели и обновите страницу.")
        st.code(".\\.venv\\Scripts\\python.exe -m incidentflow.prepare_demo --register-protocol", language="powershell")

st.session_state.setdefault("description", "")
st.session_state.setdefault("force_review", False)
input_column, result_column = st.columns([1.35, 1], gap="large")

with input_column:
    with st.container(border=True):
        st.subheader("Описание обращения")
        st.caption("Можно начать с примера и заменить текст своим описанием.")
        example_columns = st.columns(3)
        for column, (label, text) in zip(example_columns, EXAMPLES.items()):
            column.button(label, key=f"example_{label}", on_click=use_example, args=(text,), width="stretch")
        description = st.text_area(
            "Что произошло? Опишите на английском языке",
            key="description", height=180, max_chars=MAX_DESCRIPTION_LENGTH,
            placeholder="What stopped working, where does it happen, and what have you tried?",
            on_change=clear_result,
        )
        force_review = st.checkbox(
            "Передать на ручную проверку", key="force_review",
            help="Выберите, если в обращении несколько проблем или требуется уточнение оператором.",
            on_change=clear_result,
        )
        actions = st.columns([2, 1])
        analyze = actions[0].button("Проанализировать", key="analyze", type="primary", width="stretch")
        actions[1].button("Очистить", key="clear", on_click=reset_form, width="stretch")

        previous = st.session_state.get("last_submission")
        if previous and (
            previous["description"] != description.strip()
            or previous["force_review"] != force_review
            or previous.get("runtime_fingerprint") != fingerprint
        ):
            clear_result()

        if analyze:
            clear_result()
            if not description.strip():
                st.session_state["input_notice"] = "Введите описание обращения на английском языке."
            else:
                try:
                    with st.spinner("Проверяем описание…"):
                        result = triage_incident(description, bundle, force_review=force_review)
                except ValueError:
                    st.session_state["input_notice"] = "Не удалось обработать описание. Попробуйте ещё раз или передайте обращение оператору."
                except Exception:
                    LOGGER.warning("The demo could not prepare a recommendation.", exc_info=True)
                    st.session_state["input_error"] = (
                        "Не удалось подготовить рекомендацию. Попробуйте ещё раз или передайте обращение оператору."
                    )
                else:
                    st.session_state["last_submission"] = {
                        "description": description.strip(), "force_review": force_review, "result": result,
                        "runtime_fingerprint": fingerprint,
                    }
        if st.session_state.get("input_notice"):
            st.warning(st.session_state["input_notice"])
        if st.session_state.get("input_error"):
            st.error(st.session_state["input_error"])

with result_column:
    with st.container(border=True):
        st.subheader("Результат проверки")
        submission = st.session_state.get("last_submission")
        if not submission:
            st.info("Результат появится после анализа описания.")
            st.write("1. Опишите проблему и её контекст.")
            st.write("2. Проверьте предложенную категорию и группу.")
            st.write("3. При необходимости передайте обращение оператору.")
        else:
            result = submission["result"]
            if result.get("status") == "recommended":
                st.success("Рекомендация подготовлена")
                st.caption("Предварительная категория")
                st.markdown(f"**{category_label(result['category'])}**")
                st.caption("Рекомендуемая группа поддержки")
                st.markdown(f"**{result['assignment_group']}**")
            else:
                st.warning("Нужна ручная проверка")
                st.caption("Группа для первичного разбора")
                st.markdown("**Service Desk**")
                for reason in result.get("review_reasons", []):
                    message = reason.get("message", "") if isinstance(reason, dict) else str(reason)
                    if message:
                        st.write(f"• {message}")
                if result.get("suggested_category"):
                    st.caption(f"Возможная категория для уточнения: {category_label(result['suggested_category'])}")
            alternatives = result.get("alternatives", [])
            if alternatives:
                with st.expander("Возможные категории"):
                    for category in alternatives:
                        st.write(category_label(category))
                    st.caption("Это варианты классификации, а не проценты уверенности.")
            with st.expander("Проанализированное описание"):
                st.text(submission["description"])
            export = {
                "description": submission["description"], "result": result,
                "note": "Предварительная рекомендация. Обращение не отправлено в сервис поддержки.",
            }
            st.download_button(
                "Скачать результат JSON", data=json.dumps(export, ensure_ascii=False, indent=2),
                file_name="incidentflow_result.json", mime="application/json", key="download_result",
                width="stretch", on_click="ignore",
            )
            st.caption("JSON можно сохранить локально и передать оператору. Приложение не создаёт заявку в сервисе поддержки.")

with st.expander("О модели и границах демо"):
    st.write("Модель обучена на синтетических англоязычных описаниях IT-обращений.")
    if metadata:
        training_rows = metadata.get("training_rows")
        classes = metadata.get("classes", [])
        training_source = metadata.get("training_source")
        if training_rows:
            st.write(f"Уникальных обучающих описаний: {int(training_rows):,}.".replace(",", " "))
        if classes:
            st.write(f"Категорий: {len(classes)} — {', '.join(classes)}.")
        if training_source:
            if isinstance(training_source, list):
                training_source = ", ".join(training_source)
            st.caption(f"Источник данных: {training_source}")
        benchmark = metadata.get("benchmark", {})
        if isinstance(benchmark, dict) and benchmark.get("n") and benchmark.get("f1_macro") is not None:
            st.write(f"Macro F1 до фильтра ручной проверки: {float(benchmark['f1_macro']):.3f} на {int(benchmark['n'])} синтетических контрольных обращениях.")
            st.caption("Это результат отдельного эксперимента, а не уверенность в текущем ответе и не оценка реального потока заявок.")
    st.write("Группа поддержки выбирается правилом для категории. Приоритет обращения модель не определяет.")
    st.write("Проверки ввода и близости оценок помогают выделять случаи для оператора, но не гарантируют обнаружение всех посторонних или ошибочно классифицированных запросов.")
