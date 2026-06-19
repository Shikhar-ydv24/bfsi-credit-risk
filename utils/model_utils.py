"""
Model persistence utilities.
Save trained XGBoost model and encoders to disk for fast reload.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from utils.data_gen import generate_loan_portfolio

MODEL_PATH = "models/xgb_credit_model.pkl"
ENCODER_PATH = "models/label_encoders.pkl"
FEATURE_PATH = "models/feature_cols.pkl"

FEATURE_COLS = [
    'age', 'annual_income_lakhs', 'loan_amount_lakhs', 'loan_tenure_months',
    'interest_rate_pct', 'cibil_score', 'foir', 'ltv_ratio',
    'existing_loans_count', 'existing_emi_lakhs', 'vintage_months',
    'num_enquiries_6m', 'dpd_30_count', 'dpd_60_count', 'dpd_90_count',
    'prev_writeoff', 'years_employed', 'debt_to_income',
    'loan_type', 'employment_type', 'collateral_type', 'education'
]

CAT_COLS = ['loan_type', 'employment_type', 'collateral_type', 'education']


def train_and_save(n_samples=2000):
    """Train model and save to disk."""
    print("Generating dataset...")
    df = generate_loan_portfolio(n_samples)

    df_model = df[FEATURE_COLS + ['default']].copy()

    encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col])
        encoders[col] = le

    X = df_model[FEATURE_COLS]
    y = df_model['default']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training XGBoost...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        random_state=42,
        eval_metric='auc',
        use_label_encoder=False
    )
    model.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump(encoders, f)
    with open(FEATURE_PATH, 'wb') as f:
        pickle.dump(FEATURE_COLS, f)

    print(f"Model saved to {MODEL_PATH}")
    return model, encoders, FEATURE_COLS


def load_model():
    """Load model from disk, train if not found."""
    if all(os.path.exists(p) for p in [MODEL_PATH, ENCODER_PATH, FEATURE_PATH]):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(ENCODER_PATH, 'rb') as f:
            encoders = pickle.load(f)
        with open(FEATURE_PATH, 'rb') as f:
            feature_cols = pickle.load(f)
        return model, encoders, feature_cols
    else:
        return train_and_save()


if __name__ == "__main__":
    train_and_save()
    print("Model training complete.")
