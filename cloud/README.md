# Asset Allocation Predictive Signal

This standalone Streamlit demo presents independent research for the QRT
Challenge Data competition. It uses synthetic inputs and calls the same
QRTModelService as the local FastAPI application. The committed Joblib artifact
is checked against its manifest before loading and cached for inference. Raw
challenge data and a separate backend are unnecessary for this demo.

## Streamlit Community Cloud

Use the following settings after the streamlit-cloud branch has been reviewed
and merged into main.

| Setting | Value |
|---|---|
| Repository | phillipe-BAGUEKA/QRT-Asset-Allocation-Forecasting |
| Production branch after merge | main |
| Main file | cloud/streamlit_app.py |
| Python version | 3.13 |
| Secrets | None required |
| Desired app URL | asset-allocation-predictive-signal.streamlit.app |

The desired URL is proposed. Its availability and the hosted deployment remain
unverified. Community Cloud resolves dependencies from cloud/requirements.txt
next to the entrypoint. The scikit-learn, Joblib, NumPy and pandas pins correspond
to the fitted artifact's manifest. Keep the checked-in model and manifest
together and load only the trusted repository artifact.
[Streamlit dependency documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

## Local review

From the repository root in an activated Python 3.13 virtual environment, run

    python -m pip install -r cloud/requirements.txt
    python -m streamlit run cloud/streamlit_app.py

The demo opens with a real prediction for Mixed Returns. Choose another preset
or edit the 20 fields in Custom Returns. A decimal input of 0.01 means 1%.
Reset to example restores the original synthetic values. Invalid input
suppresses the prediction until corrected.

To run the regression tests against both serving paths, install the local
application and development extras in the same environment.

    python -m pip install -e ".[app,dev]"
    python -m pytest -q tests/test_cloud_app.py

The held-out results describe the assessment before the full-data refit.
These results stay fixed as simulated inputs change.
