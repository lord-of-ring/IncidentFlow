"""Run with: python -m streamlit run app.py"""

import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from incidentflow.predict import load_model, predict_incident
from incidentflow.train import DEFAULT_MODEL_PATH


st.set_page_config(page_title="IncidentFlow", page_icon="🎫")
st.title("IncidentFlow")
st.write("Учебная классификация IT-заявок и выбор группы поддержки.")
st.caption(
    "Модель обучается на исходном синтетическом датасете. "
    "Группа поддержки выбирается по простому правилу для категории."
)

if not DEFAULT_MODEL_PATH.is_file():
    st.warning("Сначала обучите модель из корня проекта:")
    st.code("python -m incidentflow.train", language="bash")
    st.info("Для этой команды установите PYTHONPATH=src, как описано в README.")
    st.stop()

description = st.text_area(
    "Описание заявки на английском языке",
    placeholder="Cannot connect to corporate VPN from home",
)
if st.button("Определить категорию и группу"):
    if not description.strip():
        st.warning("Введите описание заявки.")
    else:
        try:
            result = predict_incident(description, load_model())
        except (OSError, ValueError) as error:
            st.error(f"Не удалось обработать заявку: {error}")
        else:
            st.success(f"Категория: {result['category']}")
            st.write(f"Группа поддержки: **{result['assignment_group']}**")
