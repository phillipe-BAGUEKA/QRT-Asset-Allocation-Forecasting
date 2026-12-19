"""Presentation of inference outputs and archived evaluation results."""

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st


REPOSITORY_URL = "https://github.com/phillipe-BAGUEKA/QRT-Asset-Allocation-Forecasting"
CHALLENGE_URL = "https://challengedata.ens.fr/challenges/167"


def render_overview(info: dict[str, Any]) -> None:
    """Explain the prediction task and summarize the frozen model's results."""
    held_out = info["lockbox_metrics"]
    st.subheader("What the model predicts")
    st.write(
        "Will an asset allocation earn a positive return in the next trading session? "
        "The model estimates that probability from 20 lagged returns for one allocation."
    )
    st.write(
        f"The QRT challenge dataset contains {info['training_observations']:,} labelled "
        "observations, with lagged returns, weighted volumes, turnover and anonymized "
        "group identifiers. The final scikit-learn Gradient Boosting model uses only returns."
    )
    st.write(
        f"Held-out accuracy was **{held_out['accuracy']:.2%}**, against "
        f"**{held_out['true_positive_rate']:.2%}** for the always-positive baseline. "
        "The signal is weak."
    )
    st.caption("Personal, unofficial research. No affiliation with QRT or Challenge Data.")
    st.link_button("View the GitHub repository", REPOSITORY_URL)
    st.markdown(f"[Read the official challenge description]({CHALLENGE_URL})")


def render_prediction(result: dict[str, Any]) -> None:
    """Display the service's prediction and compare it with its threshold."""
    probability = result["positive_probability"]
    threshold = result["threshold"]
    predicted_class = result["predicted_class"]
    direction = "Positive" if predicted_class == 1 else "Non-positive"

    with st.container(border=True):
        positive, non_positive = st.columns(2)
        positive.metric("Probability of Positive Return", f"{probability:.2%}")
        non_positive.metric(
            "Probability of Non-Positive Return", f"{1 - probability:.2%}"
        )
        # The service validates the probabilities used in this markup.
        st.html(f"""
            <div role="img" aria-label="Positive probability {probability:.2%},
                decision threshold {threshold:.2%}" style="position:relative;
                height:10px;background:#64748b55;border-radius:6px;margin:.5rem 0">
              <div style="width:{probability:.6%};height:100%;
                  background:#0f9f80;border-radius:6px"></div>
              <div style="position:absolute;top:-4px;left:{threshold:.6%};
                  height:18px;border-left:2px solid currentColor"></div>
            </div>
            <div aria-hidden="true" style="display:flex;justify-content:space-between;
                font-size:.8rem;margin-bottom:.65rem">
              <span>0%</span><span>100%</span>
            </div>
        """)
        st.markdown(
            f"**Predicted Class** · {predicted_class} — {direction}  \n"
            f"**Decision Threshold** · {threshold:.1%} (marker)  \n"
            f"**Model Version** · {result['model_version']}"
        )
        st.caption(
            "The probability describes the sign of the return. It provides no estimate "
            "of its size and carries no certainty about future performance."
        )


def render_returns_chart(features: tuple[str, ...], values: tuple[float, ...]) -> None:
    """Plot signed returns in feature order with exact values in tooltips."""
    data = pd.DataFrame({
        "Feature": features,
        "Index": range(1, len(features) + 1),
        "Return": values,
    })
    data["Sign"] = "Zero"
    data.loc[data["Return"] > 0, "Sign"] = "Positive"
    data.loc[data["Return"] < 0, "Sign"] = "Negative"
    scale = alt.Scale(zero=True) if any(values) else alt.Scale(domain=[-0.01, 0.01])
    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X(
            "Index:O", title="Feature index",
            axis=alt.Axis(labelAngle=0, values=[1, 5, 10, 15, 20]),
        ),
        y=alt.Y("Return:Q", scale=scale, axis=alt.Axis(format=".2~%", tickCount=5)),
        color=alt.Color(
            "Sign:N", title=None,
            scale=alt.Scale(
                domain=["Positive", "Negative", "Zero"],
                range=["#0f9f80", "#c66d3a", "#64748b"],
            ),
            legend=alt.Legend(orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip("Feature:N"),
            alt.Tooltip("Return:Q", title="Decimal return", format=".8~g"),
            alt.Tooltip("Sign:N"),
        ],
    )
    st.subheader("Lagged Returns")
    st.altair_chart(chart.properties(height=220), width="stretch")
    st.caption(
        "The chart follows RET_1 through RET_20 in input order. The feature labels "
        "are not calendar dates."
    )


def render_performance(info: dict[str, Any]) -> None:
    """Compare persisted OOF and held-out metrics without loading evaluation data."""
    development = info["development_oof_metrics"]
    held_out = info["lockbox_metrics"]
    baseline = held_out["true_positive_rate"]
    lift = (held_out["accuracy"] - baseline) * 100

    st.subheader("Model Performance")
    st.write(
        f"**{info['training_observations']:,}** labelled observations · "
        f"**{development['n_rows']:,}** development · **{held_out['n_rows']:,}** held out"
    )
    st.caption(
        "Held-out scores were recorded before refitting on all labelled observations."
    )
    st.metric(
        "Held-out Accuracy Lift vs Always Positive", f"{lift:+.2f} percentage points"
    )
    accuracy = pd.DataFrame({
        "Rule": ["Final model", "Always positive"],
        "Accuracy": [held_out["accuracy"], baseline],
    })
    chart = alt.Chart(accuracy).mark_bar(size=18).encode(
        x=alt.X(
            "Accuracy:Q", scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format=".0%", tickCount=5),
        ),
        y=alt.Y("Rule:N", title=None, sort=["Final model", "Always positive"]),
        color=alt.Color(
            "Rule:N",
            scale=alt.Scale(
                domain=["Final model", "Always positive"], range=["#0f9f80", "#64748b"]
            ),
            legend=None,
        ),
        tooltip=["Rule:N", alt.Tooltip("Accuracy:Q", format=".4%")],
    )
    st.altair_chart(chart.properties(height=165), width="stretch")
    st.table(pd.DataFrame({
        "Metric": ["Accuracy", "ROC-AUC", "Log-loss"],
        "Development OOF": [
            f"{development['accuracy']:.2%}",
            f"{development['roc_auc']:.4f}",
            f"{development['log_loss']:.4f}",
        ],
        "Held Out": [
            f"{held_out['accuracy']:.2%}",
            f"{held_out['roc_auc']:.4f}",
            f"{held_out['log_loss']:.4f}",
        ],
    }).set_index("Metric"))
    with st.expander("Held-out confusion matrix and metric definitions"):
        st.caption("Rows are actual classes. Columns are predicted classes.")
        st.table(pd.DataFrame(
            {
                "Predicted 0": [held_out["true_negative"], held_out["false_negative"]],
                "Predicted 1": [held_out["false_positive"], held_out["true_positive"]],
            },
            index=["Actual 0", "Actual 1"],
        ))
        st.write(
            "Accuracy measures the share of correct classifications. ROC-AUC measures "
            "how well the model ranks positive outcomes above non-positive ones. "
            "Log-loss penalizes inaccurate probabilities, especially confident errors. "
            "The baseline accuracy equals the positive-label share on the held-out set."
        )
    st.info(
        "The predictive signal is weak. These results do not establish trading profitability."
    )


def render_methodology(info: dict[str, Any], manifest: dict[str, Any]) -> None:
    """Summarize development, the frozen pipeline and the two serving paths."""
    st.subheader("Methodology and Architecture")
    st.markdown(
        "**Target.** Class 1 means a positive next-session return. "
        "Class 0 means a zero or negative return.\n\n"
        "**Features.** The pipeline selects the ordered RET_1 through RET_20 columns. "
        "Its constant imputer replaces missing values with zero.\n\n"
        "**Validation and selection.** All rows sharing an anonymized TS value stay "
        "together. TS is an opaque group identifier, so no reliable chronology is "
        "inferred. Feature and model choices use development out-of-fold results from "
        "five StratifiedGroupKFold folds. The independent group holdout is reserved for "
        "assessment after the model is frozen.\n\n"
        f"**Final fit.** The GradientBoostingClassifier was refitted on all "
        f"{info['training_observations']:,} labelled rows after the held-out assessment."
    )
    with st.expander("Frozen model settings"):
        parameters = {
            **manifest["model_parameters"],
            "decision_threshold": info["threshold"],
        }
        st.table(pd.DataFrame(
            [(key, str(value)) for key, value in parameters.items()],
            columns=["Parameter", "Value"],
        ).set_index("Parameter"))
    st.markdown(
        "**Community Cloud** runs Streamlit and QRTModelService in one Python process. "
        "The app checks the committed artifact against its SHA-256 manifest and caches "
        "the loaded model.\n\n"
        "**Local Docker Compose** runs Streamlit and FastAPI in separate containers. "
        "Streamlit calls FastAPI over HTTP. FastAPI uses the same QRTModelService and artifact."
    )
