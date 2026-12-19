"""Reproducible, synthetic input scenarios for the standalone demo."""

import math
from collections.abc import Sequence

import numpy as np


MIXED_RETURNS = (
    0.0024, -0.0031, 0.0083, 0.0016, -0.0025, 0.0058, 0.0036, -0.0018,
    -0.0040, 0.0062, 0.0037, -0.0028, 0.0049, 0.0011, 0.0068, -0.0026,
    0.0054, -0.0033, 0.0014, 0.0041,
)
RETURN_COUNT = len(MIXED_RETURNS)
MAX_MODEL_INPUT = float(np.finfo(np.float32).max)
DEFAULT_SCENARIO = "Mixed Returns"
CUSTOM_SCENARIO = "Custom Returns"

PRESETS = {
    DEFAULT_SCENARIO: MIXED_RETURNS,
    "Invert Signs": tuple(-value for value in MIXED_RETURNS),
    "Positive Trend": tuple((index + 2) / 4000 for index in range(RETURN_COUNT)),
    "Negative Trend": tuple(-(index + 2) / 4000 for index in range(RETURN_COUNT)),
    "High Volatility": tuple(value * 4 for value in MIXED_RETURNS),
    "Low Volatility": tuple(value / 4 for value in MIXED_RETURNS),
    "Alternating Returns": tuple(
        0.004 if index % 2 == 0 else -0.004 for index in range(RETURN_COUNT)
    ),
    "All Zeros": (0.0,) * RETURN_COUNT,
}


def parse_returns(fields: Sequence[str]) -> tuple[float, ...]:
    """Validate ordered decimal returns within the classifier's numeric range."""
    if len(fields) != RETURN_COUNT:
        raise ValueError(f"Expected {RETURN_COUNT} returns. Found {len(fields)}.")

    values = []
    for index, field in enumerate(fields, start=1):
        try:
            value = float(field)
        except ValueError:
            raise ValueError(f"Enter a decimal number for RET_{index}.") from None
        if not math.isfinite(value) or abs(value) > MAX_MODEL_INPUT:
            raise ValueError(f"RET_{index} is outside the model's numeric range.")
        values.append(value)
    return tuple(values)
