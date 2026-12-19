"""Standalone portfolio demo. The Docker frontend remains a FastAPI client."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Community Cloud starts in the repository. Joblib also needs the custom
# OrderedColumnSelector in src/qrt_forecasting to unpickle the fitted pipeline.
ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from app.config import METADATA_PATH, MODEL_PATH
from app.model_service import ModelServiceError, QRTModelService


SOURCE = "https://github.com/phillipe-BAGUEKA/QRT-Asset-Allocation-Forecasting"
# Synthetic values in feature order, never taken from the challenge data.
EXAMPLE = (
    0.0024, -0.0031, 0.0083, 0.0016, -0.0025, 0.0058, 0.0036, -0.0018,
    -0.0040, 0.0062, 0.0037, -0.0028, 0.0049, 0.0011, 0.0068, -0.0026,
    0.0054, -0.0033, 0.0014, 0.0041,
)


@st.cache_resource(show_spinner="Loading the fitted model…")
def load_service() -> QRTModelService:
    """Check the repository artifact against its manifest before loading it."""
    manifest = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    if not isinstance(manifest, dict) or digest != manifest.get("artifact_sha256"):
        raise ModelServiceError("Model and manifest do not match.")
    return QRTModelService.load()


def parse_returns(raw: str) -> list[float]:
    fields = raw.split(",")
    if len(fields) != len(EXAMPLE):
        raise ValueError(f"Expected 20 comma-separated returns. Found {len(fields)}.")
    values = []
    for index, field in enumerate(fields, 1):
        try:
            value = float(field)
        except ValueError:
            raise ValueError(f"Enter a decimal number for RET_{index}.") from None
        if not math.isfinite(value) or abs(value) > float(np.finfo(np.float32).max):
            raise ValueError(f"RET_{index} is outside the model’s numeric range.")
        values.append(value)
    return values


def scenario() -> list[float]:
    choice = st.segmented_control(
        "Return scenario", ["Example", "Invert signs", "All zeros", "Custom"],
        default="Example", required=True, label_visibility="collapsed",
    )
    if choice == "Custom":
        raw = st.text_area(
            "Enter RET_1 through RET_20 in order, separated by commas. Use 0.01 for 1%.",
            value=", ".join(f"{r:.4f}" for r in EXAMPLE), max_chars=1200,
        )
        try:
            return parse_returns(raw)
        except ValueError as exc:
            st.warning(str(exc))
            st.stop()
    factor = {"Example": 1, "Invert signs": -1, "All zeros": 0}[choice]
    return [factor * r for r in EXAMPLE]


def return_chart(values: list[float]) -> None:
    data = pd.DataFrame({"Lag": range(1, 21), "Return": values})
    scale = alt.Scale(zero=True) if any(values) else alt.Scale(domain=[-0.01, 0.01])
    chart = alt.Chart(data).mark_bar(cornerRadius=3).encode(
        x=alt.X("Lag:O", title=None, axis=alt.Axis(labelAngle=0, labelPadding=7)),
        y=alt.Y("Return:Q", title=None, axis=alt.Axis(format=".2~%", tickCount=5),
                scale=scale),
        color=alt.condition(alt.datum.Return >= 0, alt.value("#119982"), alt.value("#db7759")),
        tooltip=[alt.Tooltip("Lag:O"), alt.Tooltip("Return:Q", format=".4~%")],
    )
    st.altair_chart(chart.properties(height=194), width="stretch")


def forecast_panel(result: dict) -> None:
    probability = result["positive_probability"]
    threshold = result["threshold"]
    positive = result["predicted_class"] == 1
    direction = "Positive" if positive else "Zero or negative"
    color = "#82ebcc" if positive else "#ffb69e"
    st.html(f"""
        <section style="background:#103733;color:white;border-radius:16px;padding:22px">
          <div style="font-size:15px;color:#ceebe3">Probability of a positive return</div>
          <div style="font-weight:650;font-size:clamp(40px,5vw,56px);line-height:1.55;letter-spacing:-.04em">
            {probability:.2%}
          </div>
          <div style="position:relative;background:#41605b;border-radius:9px;margin:12px 0;height:8px">
            <div style="height:100%;width:{probability:.5%};background:{color};border-radius:9px"></div>
            <div style="position:absolute;top:-5px;height:18px;left:{threshold:.5%};border-left:2px solid white"></div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:13px;color:#ceebe3">
            <span>0%</span><span>{threshold:.0%} threshold</span><span>100%</span>
          </div>
          <div style="border-top:1px solid #41605b;margin-top:18px;padding-top:14px;display:flex;
                      justify-content:space-between;gap:8px;flex-wrap:wrap">
            <span>Predicted sign</span><strong style="color:{color}">{direction}</strong>
          </div>
        </section>
    """)


def validation(info: dict) -> None:
    metrics = info["lockbox_metrics"]
    st.subheader("Held-out performance")
    st.caption(
        f"Evaluated on {metrics['n_rows']:,} rows from {metrics['n_groups']} separate "
        "anonymized TS groups before refitting. These scores stay fixed across scenarios."
    )
    cols = st.columns(3)
    cols[0].metric("Model accuracy", f"{metrics['accuracy']:.2%}")
    cols[1].metric("Always-positive baseline", f"{metrics['true_positive_rate']:.2%}")
    cols[2].metric("ROC AUC", f"{metrics['roc_auc']:.4f}")
    with st.expander("How to interpret these numbers"):
        st.write(
            "The classifier estimates the sign of the next return. A result of 51% "
            "means a model probability of 0.51 for a positive return. It says nothing "
            "about the size of that return. A score at or above the threshold maps to class 1."
        )
        st.write(
            "The 20 inputs are raw lagged returns. The examples are synthetic. "
            "The reference rule predicts a positive return on every row, so its "
            "accuracy equals the share of positive labels in the held-out set."
        )
        st.write(
            "All rows with the same anonymized TS identifier stay in one group. "
            "The split does not establish chronological order. The model was chosen "
            "using five grouped folds, evaluated once on held-out groups and then "
            f"refitted on all {info['training_observations']:,} rows for this demo."
        )


def main() -> None:
    st.set_page_config(page_title="QRT · Asset allocation forecast", layout="wide")
    st.html("""<style>
        .stMainBlockContainer {max-width:1080px;padding-top:4.15rem;padding-bottom:2rem}
        .st-key-masthead {border-bottom:1px solid #859c9a50;padding-bottom:14px}
        .stMainBlockContainer h1 {padding-top:.6rem;letter-spacing:-.03em}
        .stMainBlockContainer button[data-variant="segmented_control"][aria-checked="true"] {
            background:#103733;color:white;border-color:#103733}
        @media (max-width:640px) {
          .stMainBlockContainer h1 {font-size:1.8rem}
          .stMainBlockContainer button[data-variant="segmented_control"] {padding-inline:.55rem}
          .stMainBlockContainer {padding-inline:1.1rem}
        }
    </style>""")
    with st.container(horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center", key="masthead"):
        st.html("""
            <div style="display:flex;align-items:center;gap:12px;font-weight:650;font-size:14px">
              <span aria-hidden="true" style="background:#103733;border-radius:8px;
                    height:30px;width:30px;display:flex;align-items:end;gap:3px;padding:7px">
                <span style="height:60%;width:4px;background:#82ebcc"></span>
                <span style="height:100%;width:4px;background:#82ebcc"></span>
                <span style="height:80%;width:4px;background:#82ebcc"></span>
              </span>
              QRT &nbsp; / &nbsp; Challenge Data
            </div>""", width="content")
        st.link_button("GitHub", SOURCE, icon=":material/open_in_new:")
    st.title("Asset allocation forecast")
    st.write("Explore how 20 lagged returns change the predicted sign of the next day's return.")
    try:
        service = load_service()
    except (OSError, ValueError, ModelServiceError):
        logging.exception("Could not load the QRT deployment artifact")
        st.error("Model unavailable. The maintainer can check the deployment logs.")
        st.stop()

    values = scenario()
    try:
        result = service.predict(dict(zip(service.feature_columns, values, strict=True)))
    except ModelServiceError:
        logging.exception("Prediction failed")
        st.error("Prediction unavailable. Check your inputs or try a preset.")
        st.stop()

    left, right = st.columns([1.7, 1], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**Lagged returns** &nbsp; · &nbsp; RET_1 to RET_20")
            return_chart(values)
    with right:
        forecast_panel(result)

    st.caption(
        f"Gradient Boosting v{service.model_version}  ·  Presets use synthetic returns. "
        "The model estimates direction only."
    )
    st.html('<div style="border-top:1px solid #859c9a50;margin-top:.7rem"></div>')
    validation(service.get_model_info())
    st.caption(
        "Independent educational project by Phillipe BAGUEKA. The signal is weak. "
        "These results do not establish trading profitability."
    )


if __name__ == "__main__":
    main()
