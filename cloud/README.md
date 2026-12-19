# Streamlit Community Cloud

This entrypoint runs the same `QRTModelService` as FastAPI inside the Streamlit
process. It checks the bundled model against the manifest and caches the fitted
pipeline. It needs no separate API, credentials, training job or raw CSVs.
The existing Docker Compose setup and `frontend/streamlit_app.py` still use HTTP.

## Deploy

Use [Streamlit Community Cloud](https://share.streamlit.io/) with these settings.

| Setting | Value |
|---|---|
| Repository | `phillipe-BAGUEKA/QRT-Asset-Allocation-Forecasting` |
| Branch | `streamlit-cloud` |
| Main file | `cloud/streamlit_app.py` |
| Python | 3.13 |
| Secrets | Leave empty |

Community Cloud uses `cloud/requirements.txt` next to the entrypoint. Keep
the inference versions aligned with the model manifest when upgrading.
Only load trusted model files committed by the maintainer. The checksum
detects a mismatch between the artifact and its manifest.

## Local check

From the repository root in a fresh Python 3.13 virtual environment, run

```bash
python -m pip install -r cloud/requirements.txt
python -m streamlit run cloud/streamlit_app.py
```

For the deployment tests, install pytest and run

```bash
python -m pip install pytest
python -m pytest -q tests/test_cloud_app.py
```

## Acceptance checks

- **Example** shows 51.78% and **Invert signs** shows 49.33% for model v2.0.0.
- **Custom** expects 20 comma-separated decimal returns in column order. Enter
  `0.01` for one percent. Invalid input hides the previous prediction.
- Held-out metrics remain constant when the selected scenario changes. They
  describe the evaluation before the final full-data refit.

Each push to the deployed branch can update the app. To roll back, revert the
offending commit on that branch and verify the two examples again.
