"""Smoke tests for the standalone Streamlit deployment using the real pipeline."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.model_service import QRTModelService
from cloud.streamlit_app import EXAMPLE, parse_returns


ENTRYPOINT = Path(__file__).resolve().parents[1] / "cloud" / "streamlit_app.py"


def rendered_html(app):
    return "".join(element.proto.body for element in app.get("html"))


def test_presets_match_model_service_and_keep_benchmark_fixed():
    service = QRTModelService.load()
    app = AppTest.from_file(str(ENTRYPOINT), default_timeout=30).run()
    for name, factor in [("Example", 1), ("Invert signs", -1), ("All zeros", 0)]:
        app.get("button_group")[0].set_value(name).run()
        payload = dict(zip(service.feature_columns, [factor * v for v in EXAMPLE], strict=True))
        expected = service.predict(payload)
        assert not app.exception and not app.error
        assert f"{expected['positive_probability']:.2%}" in rendered_html(app)
        label = "Positive" if expected["predicted_class"] else "Zero or negative"
        assert f">{label}</strong>" in rendered_html(app)
        assert [metric.value for metric in app.metric] == ["52.01%", "50.73%", "0.5279"]


def test_bad_input_hides_old_prediction_then_recovers():
    app = AppTest.from_file(str(ENTRYPOINT), default_timeout=30).run()
    app.get("button_group")[0].set_value("Custom").run()
    app.text_area[0].set_value("0,0").run()
    assert app.warning and not app.exception
    assert "Predicted sign" not in rendered_html(app)
    app.text_area[0].set_value(",".join(["0.01"] * 20)).run()
    assert not app.warning and not app.exception and not app.error
    assert "53.58%" in rendered_html(app)


@pytest.mark.parametrize("bad", ["", "NaN", "inf", "-inf", "1e55", "invalid", "3%"])
def test_invalid_numbers(bad):
    with pytest.raises(ValueError, match="RET_20"):
        parse_returns(",".join(["0"] * 19 + [bad]))
