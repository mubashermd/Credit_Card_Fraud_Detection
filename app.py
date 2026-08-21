"""Streamlit frontend for the credit-card fraud ANN."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="Fraud Detector", page_icon="💳", layout="wide")


@st.cache_resource
def load_artifacts():
    metadata_path = ARTIFACTS / "metadata.json"
    if not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(ARTIFACTS / "fraud_detector.keras")
    scaler = joblib.load(ARTIFACTS / "scaler.joblib")
    return model, scaler, metadata


def predict(frame: pd.DataFrame, model, scaler, metadata: dict) -> pd.DataFrame:
    features = metadata["feature_columns"]
    missing = set(features) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    values = frame[features].apply(pd.to_numeric, errors="raise")
    probabilities = model.predict(scaler.transform(values), verbose=0).ravel()
    threshold = metadata["metrics"]["decision_threshold"]
    result = frame[features].copy()
    result["Fraud probability"] = probabilities
    result["Prediction"] = np.where(probabilities >= threshold, "Potential fraud", "Legitimate")
    return result


st.title("💳 Credit Card Fraud Detector")
st.caption("ANN-based predictions for the anonymized credit-card transaction dataset.")

loaded = load_artifacts()
if loaded is None:
    st.warning("No trained model found. Train it once before using the dashboard.")
    st.code(".\\env\\Scripts\\python.exe train_model.py\n.\\env\\Scripts\\streamlit.exe run app.py", language="powershell")
    st.stop()

model, scaler, metadata = loaded
metrics = metadata["metrics"]
summary = st.columns(4)
summary[0].metric("Recall", f"{metrics['recall']:.1%}")
summary[1].metric("Precision", f"{metrics['precision']:.1%}")
summary[2].metric("F1 score", f"{metrics['f1_score']:.3f}")
summary[3].metric("Fraud threshold", f"{metrics['decision_threshold']:.2f}")

single_tab, batch_tab = st.tabs(["Single transaction", "Batch CSV"])
with single_tab:
    st.write("Enter values for one transaction. `V1`–`V28` are the dataset's anonymized PCA features.")
    defaults = metadata["feature_defaults"]
    with st.form("single_prediction"):
        columns = st.columns(3)
        entered = {}
        for index, feature in enumerate(metadata["feature_columns"]):
            with columns[index % 3]:
                entered[feature] = st.number_input(feature, value=float(defaults[feature]), format="%.8f")
        submitted = st.form_submit_button("Analyse transaction", type="primary")
    if submitted:
        result = predict(pd.DataFrame([entered]), model, scaler, metadata)
        probability = float(result.loc[0, "Fraud probability"])
        if result.loc[0, "Prediction"] == "Potential fraud":
            st.error(f"Potential fraud detected — probability: {probability:.2%}")
        else:
            st.success(f"Likely legitimate — fraud probability: {probability:.2%}")
        st.dataframe(result[["Fraud probability", "Prediction"]], hide_index=True)

with batch_tab:
    st.write("Upload a CSV with `Time`, `V1`–`V28`, and `Amount`. The `Class` column is optional and ignored.")
    uploaded = st.file_uploader("Transaction CSV", type="csv")
    if uploaded is not None:
        try:
            input_frame = pd.read_csv(uploaded)
            output = predict(input_frame, model, scaler, metadata)
            st.dataframe(output, use_container_width=True)
            st.download_button(
                "Download predictions",
                output.to_csv(index=False).encode("utf-8"),
                file_name="fraud_predictions.csv",
                mime="text/csv",
            )
        except (ValueError, pd.errors.ParserError) as error:
            st.error(f"Could not process the file: {error}")

st.divider()
st.caption("This tool is for model demonstration and should not be the sole basis for financial decisions.")
