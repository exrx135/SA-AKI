# GV-SHR-SA-AKI Mortality Prediction

A Streamlit online prediction tool using three SHAP-simplified CatBoost models stratified by glucose metabolic state:

- NGR: glucose metabolic state = 0
- Pre-DM: glucose metabolic state = 1
- DM: glucose metabolic state = 2

## Repository structure

```text
app.py
requirements.txt
models/
  NGR/
    simplified_catboost.cbm.gz
    selected_features.json
    feature_defaults.json
  Pre-DM/
    simplified_catboost.cbm.gz
    selected_features.json
    feature_defaults.json
  DM/
    simplified_catboost.cbm.gz
    selected_features.json
    feature_defaults.json
data/
  example_input_NGR.csv
  example_input_Pre_DM.csv
  example_input_DM.csv
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Use `app.py` as the main file path.

## Disclaimer

This tool is intended for research use only and is not intended for standalone clinical decision-making.
