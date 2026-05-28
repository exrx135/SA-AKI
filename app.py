import json
import gzip
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier

# =====================================================
# Configuration
# =====================================================

MODEL_CONFIG = {
    "NGR": {
        "label": "NGR (glucose metabolic state = 0)",
        "caption": "Normal glucose regulation subgroup",
        "path": "models/NGR",
    },
    "Pre-DM": {
        "label": "Pre-DM (glucose metabolic state = 1)",
        "caption": "Prediabetes subgroup",
        "path": "models/Pre-DM",
    },
    "DM": {
        "label": "DM (glucose metabolic state = 2)",
        "caption": "Diabetes mellitus subgroup",
        "path": "models/DM",
    },
}

FEATURE_LABELS = {
    "gv": "GV, glucose variability",
    "shr": "SHR, stress hyperglycemia ratio",
    "avg_creatinine": "Average creatinine",
    "avg_bicarbonate": "Average bicarbonate",
    "avg_hematocrit": "Average hematocrit",
    "avg_ptt": "Average PTT",
    "avg_wbc": "Average WBC",
    "avg_spo2": "Average SpO₂",
    "avg_resp_rate": "Average respiratory rate",
    "avg_rdw": "Average RDW",
    "avg_sbp": "Average systolic blood pressure",
    "avg_dbp": "Average diastolic blood pressure",
    "avg_bun": "Average BUN",
    "avg_mchc": "Average MCHC",
    "avg_platelet": "Average platelet count",
    "avg_glucose": "Average glucose",
}


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_catboost_model(model_dir_str: str):
    """Load a gzip-compressed CatBoost model from a model directory."""
    model_dir = Path(model_dir_str)
    gz_path = model_dir / "simplified_catboost.cbm.gz"
    part_paths = sorted(model_dir.glob("simplified_catboost.cbm.gz.part*"))

    tmp_dir = Path(tempfile.mkdtemp())
    merged_gz_path = tmp_dir / "simplified_catboost.cbm.gz"
    cbm_path = tmp_dir / "simplified_catboost.cbm"

    if gz_path.exists():
        shutil.copyfile(gz_path, merged_gz_path)
    elif part_paths:
        with open(merged_gz_path, "wb") as merged:
            for part in part_paths:
                with open(part, "rb") as pf:
                    shutil.copyfileobj(pf, merged)
    else:
        raise FileNotFoundError(
            f"No model file found in {model_dir}. Expected simplified_catboost.cbm.gz or split part files."
        )

    with gzip.open(merged_gz_path, "rb") as f_in:
        with open(cbm_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)

    model = CatBoostClassifier()
    model.load_model(str(cbm_path))
    return model


@st.cache_data(show_spinner=False)
def load_model_metadata(model_dir_str: str):
    model_dir = Path(model_dir_str)
    selected_features = _load_json(model_dir / "selected_features.json")
    feature_defaults = _load_json(model_dir / "feature_defaults.json")
    return selected_features, feature_defaults


def classify_risk(probability: float):
    if probability < 0.2:
        return "Low risk", "success"
    if probability < 0.5:
        return "Intermediate risk", "warning"
    return "High risk", "error"


def make_input_dataframe(input_data: dict, selected_features: list[str]) -> pd.DataFrame:
    df = pd.DataFrame([input_data], columns=selected_features)
    for col in selected_features:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# =====================================================
# Page
# =====================================================

st.set_page_config(
    page_title="GV-SHR-SA-AKI Mortality Prediction",
    layout="wide",
)

st.title("GV-SHR-SA-AKI Mortality Prediction")
st.markdown(
    "A multi-model online calculator based on SHAP-simplified CatBoost models stratified by glucose metabolic state."
)

with st.sidebar:
    st.header("Model selection")
    selected_group = st.radio(
        "Glucose metabolic state",
        options=list(MODEL_CONFIG.keys()),
        format_func=lambda x: MODEL_CONFIG[x]["label"],
        index=0,
    )
    st.caption(MODEL_CONFIG[selected_group]["caption"])
    st.divider()
    st.caption("Research use only. Not intended for standalone clinical decision-making.")

model_dir = MODEL_CONFIG[selected_group]["path"]
selected_features, feature_defaults = load_model_metadata(model_dir)
model = load_catboost_model(model_dir)

st.subheader(f"Selected model: {MODEL_CONFIG[selected_group]['label']}")
st.info(f"This model uses {len(selected_features)} SHAP-selected predictors.")

# =====================================================
# Single-patient prediction
# =====================================================

tab_single, tab_batch, tab_features = st.tabs([
    "Single-patient prediction",
    "Batch prediction",
    "Model predictors",
])

with tab_single:
    st.markdown("Enter predictor values below. Default values are derived from the corresponding training subgroup.")

    input_data = {}
    col1, col2 = st.columns(2)

    for i, feature in enumerate(selected_features):
        default_value = float(feature_defaults.get(feature, 0.0))
        label = f"{FEATURE_LABELS.get(feature, feature)} ({feature})"
        container = col1 if i % 2 == 0 else col2
        with container:
            input_data[feature] = st.number_input(
                label=label,
                value=default_value,
                format="%.6f",
                key=f"{selected_group}_{feature}",
            )

    input_df = make_input_dataframe(input_data, selected_features)

    if input_df.isna().any().any():
        st.error("Some input values are invalid or missing. Please check all predictors.")
    else:
        pred_proba = float(model.predict_proba(input_df)[0, 1])
        threshold = 0.5
        pred_class = int(pred_proba >= threshold)
        risk_level, alert_type = classify_risk(pred_proba)

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted probability", f"{pred_proba:.3f}")
        c2.metric("Predicted class", pred_class)
        c3.metric("Risk category", risk_level)

        message = f"Predicted risk category: {risk_level}"
        if alert_type == "success":
            st.success(message)
        elif alert_type == "warning":
            st.warning(message)
        else:
            st.error(message)

# =====================================================
# Batch prediction
# =====================================================

with tab_batch:
    st.markdown(
        "Upload a CSV file containing the required predictors for the selected glucose metabolic subgroup."
    )

    template_df = pd.DataFrame([{f: feature_defaults.get(f, 0.0) for f in selected_features}])
    st.download_button(
        label="Download input template CSV",
        data=template_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"template_{selected_group}.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "Upload CSV for batch prediction",
        type=["csv"],
        key=f"batch_{selected_group}",
    )

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in selected_features if c not in batch_df.columns]

        if missing_cols:
            st.error("Missing required columns: " + ", ".join(missing_cols))
        else:
            X_batch = batch_df[selected_features].copy()
            for col in selected_features:
                X_batch[col] = pd.to_numeric(X_batch[col], errors="coerce")

            if X_batch.isna().any().any():
                st.error("The uploaded file contains missing or non-numeric values in required predictors.")
            else:
                probabilities = model.predict_proba(X_batch)[:, 1]
                result_df = batch_df.copy()
                result_df["predicted_probability"] = probabilities
                result_df["predicted_class"] = (probabilities >= 0.5).astype(int)
                result_df["risk_category"] = [classify_risk(float(p))[0] for p in probabilities]

                st.success("Batch prediction completed.")
                st.dataframe(result_df, use_container_width=True)
                st.download_button(
                    label="Download prediction results",
                    data=result_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"prediction_results_{selected_group}.csv",
                    mime="text/csv",
                )

# =====================================================
# Feature list
# =====================================================

with tab_features:
    feature_table = pd.DataFrame({
        "Order": list(range(1, len(selected_features) + 1)),
        "Feature": selected_features,
        "Display label": [FEATURE_LABELS.get(f, f) for f in selected_features],
        "Default value": [feature_defaults.get(f, None) for f in selected_features],
    })
    st.dataframe(feature_table, use_container_width=True, hide_index=True)

st.divider()
st.caption("This tool is intended for research use only.")
