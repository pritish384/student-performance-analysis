import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

st.set_page_config(page_title="Student Performance Predictor", layout="centered")
st.title("Student Performance Predictor")
st.write("Enter the student's features and click Predict to get an estimated Exam Score.")

CSV_PATH = Path('StudentPerformanceFactors.csv')
MODEL_PATH = Path('model.joblib')

@st.cache_data
def load_data():
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        df.columns = [c.strip() for c in df.columns]
        return df
    return pd.DataFrame()

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


df = load_data()
model = load_model()

if df.empty:
    st.warning("Dataset not found in workspace. Place StudentPerformanceFactors.csv in the same folder.")

# define numeric columns expected by the training script
expected_numeric = ['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Scores', 'Tutoring_Sessions', 'Physical_Activity']
numeric_cols = [c for c in expected_numeric if c in df.columns]
all_input_cols = [c for c in df.columns if c != 'Exam_Score'] if not df.empty else numeric_cols
categorical_cols = [c for c in all_input_cols if c not in numeric_cols]

# Build input form
with st.form('input_form'):
    inputs = {}
    for col in numeric_cols:
        col_series = df[col] if col in df.columns else None
        if col_series is not None and pd.api.types.is_numeric_dtype(col_series):
            vmin = int(np.nanmin(col_series)) if not np.isnan(np.nanmin(col_series)) else 0
            vmax = int(np.nanmax(col_series)) if not np.isnan(np.nanmax(col_series)) else 100
            default = float(np.nanmedian(col_series)) if not np.isnan(np.nanmedian(col_series)) else 0.0
            inputs[col] = st.number_input(col, value=default, min_value=float(vmin), max_value=float(vmax))
        else:
            inputs[col] = st.number_input(col, value=0.0)

    for col in categorical_cols:
        options = df[col].dropna().unique().tolist() if col in df.columns else []
        options = [str(x) for x in options]
        if 'Missing' not in options:
            options.append('Missing')
        default_index = 0
        inputs[col] = st.selectbox(col, options=options, index=default_index)

    submitted = st.form_submit_button('Predict')

if submitted:
    if model is None:
        st.error('Model not found. Run the training script first to create model.joblib')
    else:
        # create a single-row DataFrame with same columns order
        row = {c: inputs.get(c, None) for c in all_input_cols}
        input_df = pd.DataFrame([row])
        # Predict
        pred = model.predict(input_df)[0]
        st.metric('Predicted Exam Score', f"{pred:.1f}")
        if pred >= 75:
            perf = 'High'
        elif pred >= 60:
            perf = 'Medium'
        else:
            perf = 'Low'
        st.write('Estimated performance level:', perf)
        st.write('Input summary:')
        st.json(row)

st.markdown('---')
st.write('Model & data files:')
st.write(f'- Dataset: {CSV_PATH.name} (should be in same folder)')
st.write(f'- Trained model: {MODEL_PATH.name} (created by `train_model.py`)')
