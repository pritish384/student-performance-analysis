Student Performance Predictor

This repository contains a simple ML pipeline and a Streamlit UI to predict student exam scores using `StudentPerformanceFactors.csv`.

Files added:

- `train_model.py` : training script — reads the CSV, trains a RandomForest regression pipeline, evaluates on a test split, and writes `model.joblib`.
- `app.py` : Streamlit app — collects user inputs and returns a predicted `Exam_Score` using `model.joblib`.
- `requirements.txt` : Python package requirements.

Quickstart (local):

1. Create a virtual environment and activate it.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

2. Train the model:

```powershell
python train_model.py
```

This will create `model.joblib` in the same folder.

3. Run the UI:

```powershell
streamlit run app.py
```

Open the URL printed by Streamlit in your browser, fill in the student features, and click `Predict`.

Notes & next steps:

- The training uses a RandomForestRegressor with simple preprocessing. We can switch to classification (Low/Medium/High) or try other models (XGBoost/LightGBM) if you prefer.
- I can also package this behind a small FastAPI endpoint if you want a REST API instead of Streamlit.
