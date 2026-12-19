"""Verify the standalone Streamlit demo against the persisted model and API."""

import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.main import app as fastapi_app
from app.model_service import ModelServiceError
from cloud import scenarios, streamlit_app
from cloud.scenarios import CUSTOM_SCENARIO, DEFAULT_SCENARIO, MIXED_RETURNS, PRESETS


ENTRYPOINT = Path(__file__).resolve().parents[1] / "cloud" / "streamlit_app.py"


def _run_demo() -> AppTest:
    return AppTest.from_file(str(ENTRYPOINT), default_timeout=30).run()


def _metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


def test_synthetic_presets_are_reproducible_and_have_twenty_values() -> None:
    before = dict(PRESETS)
    assert importlib.reload(scenarios).PRESETS == before
    assert PRESETS["Invert Signs"] == tuple(-value for value in MIXED_RETURNS)
    assert PRESETS["All Zeros"] == (0.0,) * 20
    for values in PRESETS.values():
        assert len(values) == 20
        assert scenarios.parse_returns(tuple(map(str, values))) == values


def test_default_and_all_presets_match_real_service_and_fastapi() -> None:
    service = streamlit_app.load_service()
    app = _run_demo()
    assert app.title[0].value == "Asset Allocation Predictive Signal"
    assert app.selectbox[0].value == DEFAULT_SCENARIO
    assert [tab.label for tab in app.tabs] == [
        "Overview", "Interactive Prediction", "Model Performance", "Methodology and Architecture",
    ]
    assert "Probability of Positive Return" in _metrics(app)

    with TestClient(fastapi_app) as client:
        for name, values in PRESETS.items():
            app.selectbox[0].select(name).run()
            payload = dict(zip(service.feature_columns, values, strict=True))
            expected = service.predict(payload)
            response = client.post("/predict", json=payload)

            assert response.status_code == 200
            assert response.json() == expected
            assert not app.exception and not app.error
            probability = expected["positive_probability"]
            threshold = expected["threshold"]
            predicted_class = expected["predicted_class"]
            assert 0.0 <= probability <= 1.0
            assert threshold == service.metadata["prediction_threshold"] == 0.5
            assert predicted_class == int(probability >= threshold)
            metrics = _metrics(app)
            assert metrics["Probability of Positive Return"] == f"{probability:.2%}"
            assert metrics["Probability of Non-Positive Return"] == f"{1 - probability:.2%}"
            prediction_text = "\n".join(element.value for element in app.tabs[1].markdown)
            assert f"**Predicted Class** · {predicted_class}" in prediction_text
            assert f"**Decision Threshold** · {threshold:.1%}" in prediction_text
            assert f"**Model Version** · {expected['model_version']}" in prediction_text


def test_displayed_performance_matches_manifest_and_stays_fixed() -> None:
    manifest = streamlit_app.load_service().metadata
    development = manifest["development_oof_metrics"]
    held_out = manifest["lockbox_metrics"]
    app = _run_demo()

    for name in (DEFAULT_SCENARIO, "All Zeros"):
        app.selectbox[0].select(name).run()
        assert not app.exception
        table, confusion = (element.value for element in app.tabs[2].table)
        for label, metrics in (("Development OOF", development), ("Held Out", held_out)):
            assert table.loc["Accuracy", label] == f"{metrics['accuracy']:.2%}"
            assert table.loc["ROC-AUC", label] == f"{metrics['roc_auc']:.4f}"
            assert table.loc["Log-loss", label] == f"{metrics['log_loss']:.4f}"
        assert confusion.to_numpy().tolist() == [
            [held_out["true_negative"], held_out["false_positive"]],
            [held_out["false_negative"], held_out["true_positive"]],
        ]
        lift = (held_out["accuracy"] - held_out["true_positive_rate"]) * 100
        assert _metrics(app)["Held-out Accuracy Lift vs Always Positive"] == (
            f"{lift:+.2f} percentage points"
        )
        overview_text = "\n".join(element.value for element in app.tabs[0].markdown)
        assert f"{held_out['true_positive_rate']:.2%}" in overview_text
        performance_text = "\n".join(element.value for element in app.tabs[2].markdown)
        for count in (manifest["training_row_count"], development["n_rows"], held_out["n_rows"]):
            assert f"{count:,}" in performance_text


def test_custom_edit_blocks_invalid_values_and_reset_restores_example() -> None:
    service = streamlit_app.load_service()
    app = _run_demo()
    app.selectbox[0].select(CUSTOM_SCENARIO).run()
    assert [widget.label for widget in app.text_input] == list(service.feature_columns)
    assert [float(widget.value) for widget in app.text_input] == list(MIXED_RETURNS)

    app.text_input(key="custom_RET_1").set_value("invalid").run()
    assert app.warning[0].value == "Enter a decimal number for RET_1."
    assert not app.exception
    assert "Probability of Positive Return" not in _metrics(app)

    app.text_input(key="custom_RET_1").set_value("-0.026").run()
    edited = (-0.026, *MIXED_RETURNS[1:])
    payload = dict(zip(service.feature_columns, edited, strict=True))
    expected = service.predict(payload)["positive_probability"]
    assert not app.warning and not app.exception and not app.error
    assert _metrics(app)["Probability of Positive Return"] == f"{expected:.2%}"

    app.button[0].click().run()
    assert [float(widget.value) for widget in app.text_input] == list(MIXED_RETURNS)
    original = dict(zip(service.feature_columns, MIXED_RETURNS, strict=True))
    expected = service.predict(original)["positive_probability"]
    assert _metrics(app)["Probability of Positive Return"] == f"{expected:.2%}"


@pytest.mark.parametrize("bad", ["", "NaN", "inf", "-inf", "1e55", "invalid", "3%"])
def test_invalid_numbers(bad: str) -> None:
    with pytest.raises(ValueError, match="RET_20"):
        scenarios.parse_returns(("0",) * 19 + (bad,))


def test_wrong_number_of_inputs() -> None:
    with pytest.raises(ValueError, match="Expected 20 returns. Found 19"):
        scenarios.parse_returns(("0",) * 19)


def test_checksum_mismatch_is_rejected_before_loading_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid_model = tmp_path / "model.joblib"
    invalid_model.write_bytes(b"invalid model")
    monkeypatch.setattr(streamlit_app, "MODEL_PATH", invalid_model)

    def unexpected_load(*args: object, **kwargs: object) -> None:
        pytest.fail("The model must not be deserialized when its checksum fails.")

    monkeypatch.setattr(streamlit_app.QRTModelService, "load", unexpected_load)
    streamlit_app.load_service.clear()
    try:
        with pytest.raises(ModelServiceError, match="Model and manifest do not match"):
            streamlit_app.load_service()
    finally:
        streamlit_app.load_service.clear()
