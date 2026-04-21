"""
Train a regression model to predict `Exam_Score` from StudentPerformanceFactors.csv
Saves a scikit-learn Pipeline (preprocessing + RandomForestRegressor) to `model.joblib`.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib


def main(csv_path='StudentPerformanceFactors.csv', model_path='model.joblib'):
    p = Path(csv_path)
    if not p.exists():
        print(f"CSV file not found at {csv_path}")
        return

    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    df = df.replace({'': np.nan})

    target = 'Exam_Score'
    if target not in df.columns:
        print(f"Target column '{target}' not found in CSV")
        return

    df = df.dropna(subset=[target])
    X = df.drop(columns=[target])
    y = pd.to_numeric(df[target], errors='coerce')
    y = y.fillna(0)

    expected_numeric = ['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Scores', 'Tutoring_Sessions', 'Physical_Activity']
    numeric_cols = [c for c in expected_numeric if c in X.columns]

    # coerce numeric columns
    for c in numeric_cols:
        X[c] = pd.to_numeric(X[c], errors='coerce')

    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='drop'
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds)**0.5
    r2 = r2_score(y_test, preds)
    print(f"Evaluation on test set -> MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")

    joblib.dump(pipeline, model_path)
    print(f"Saved model pipeline to {model_path}")

    # print a sample prediction for sanity
    try:
        sample = X_test.iloc[[0]]
        print("Sample input (first test row):")
        print(sample.to_dict(orient='records')[0])
        print("Sample prediction:", float(pipeline.predict(sample)[0]))
    except Exception as e:
        print("Could not run sample prediction:", e)


if __name__ == '__main__':
    main()
