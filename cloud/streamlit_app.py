"""Standalone Streamlit demo backed by the same model service as FastAPI."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path

import streamlit as st

# The deployment installs only inference dependencies. Joblib also needs the
# original import path of the fitted pipeline's OrderedColumnSelector.
ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from app.config import METADATA_PATH, MODEL_PATH
from app.model_service import ModelServiceError, QRTModelService
from cloud.panels import (
    render_methodology,
    render_overview,
    render_performance,
    render_prediction,
    render_returns_chart,
)
from cloud.scenarios import (
    CUSTOM_SCENARIO,
    DEFAULT_SCENARIO,
    MIXED_RETURNS,
    PRESETS,
    parse_returns,
)


TITLE = "Asset Allocation Predictive Signal"
SUBTITLE = "Machine Learning for Return Direction Prediction"
LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner="Loading the fitted model…")
def load_service() -> QRTModelService:
    """Verify the repository artifact against its manifest before loading it."""
    manifest = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    with MODEL_PATH.open("rb") as artifact:
        digest = hashlib.file_digest(artifact, "sha256").hexdigest()
    if not isinstance(manifest, dict) or digest != manifest.get("artifact_sha256"):
        raise ModelServiceError("Model and manifest do not match.")
    return QRTModelService.load(model_path=MODEL_PATH, metadata_path=METADATA_PATH)


def _custom_key(feature: str) -> str:
    return f"custom_{feature}"


def _reset_custom_returns(features: tuple[str, ...]) -> None:
    for feature, value in zip(features, MIXED_RETURNS, strict=True):
        st.session_state[_custom_key(feature)] = f"{value:.4f}"


def _custom_returns(features: tuple[str, ...]) -> tuple[float, ...]:
    st.button(
        "Reset to example",
        on_click=_reset_custom_returns,
        args=(features,),
    )
    fields = []
    for start in range(0, len(features), 2):
        columns = st.columns(2)
        for offset, column in enumerate(columns):
            index = start + offset
            feature = features[index]
            key = _custom_key(feature)
            if key not in st.session_state:
                st.session_state[key] = f"{MIXED_RETURNS[index]:.4f}"
            fields.append(column.text_input(feature, key=key, max_chars=32))
    return parse_returns(fields)


def _prediction_tab(service: QRTModelService) -> None:
    st.subheader("Interactive Prediction")
    st.caption(
        "Presets contain 20 synthetic returns. Enter decimal returns in Custom "
        "Returns (0.01 means 1%). Values go to the model in the same units."
    )
    scenario = st.selectbox("Return scenario", (*PRESETS, CUSTOM_SCENARIO))
    if scenario == CUSTOM_SCENARIO:
        with st.expander("Edit the 20 returns", expanded=True):
            try:
                values = _custom_returns(service.feature_columns)
            except ValueError as error:
                st.warning(str(error))
                return
    else:
        values = PRESETS[scenario]

    payload = dict(zip(service.feature_columns, values, strict=True))
    try:
        result = service.predict(payload)
    except ModelServiceError:
        LOGGER.exception("Prediction failed")
        st.error("Prediction unavailable. Check your inputs or try a preset.")
        return

    render_prediction(result)
    render_returns_chart(service.feature_columns, values)


def main() -> None:
    """Render the Cloud demo and run inference on the selected inputs."""
    st.set_page_config(page_title=TITLE, layout="centered")
    st.html("""
        <style>
          @media (max-width: 600px) {
            .st-key-demo_header h1 { font-size: 2rem; line-height: 1.15; }
          }
        </style>
    """)
    with st.container(key="demo_header"):
        st.title(TITLE)
        st.markdown(f"**{SUBTITLE}**")
        st.caption(
            "Independent portfolio research for the QRT Challenge Data competition."
        )
    try:
        service = load_service()
    except (OSError, ValueError, ModelServiceError):
        LOGGER.exception("Could not load the QRT deployment artifact")
        st.error("Model unavailable. The maintainer can check the deployment logs.")
        return

    info = service.get_model_info()
    overview, prediction, performance, methodology = st.tabs(
        [
            "Overview",
            "Interactive Prediction",
            "Model Performance",
            "Methodology and Architecture",
        ],
        default="Interactive Prediction",
    )
    with overview:
        render_overview(info)
    with prediction:
        _prediction_tab(service)
    with performance:
        render_performance(info)
    with methodology:
        render_methodology(info, service.metadata)


if __name__ == "__main__":
    main()
