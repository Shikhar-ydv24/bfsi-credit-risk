"""
SHAP-based model explainability.
Provides per-prediction feature attribution using SHAP TreeExplainer.
"""
import numpy as np
import pandas as pd


def get_shap_values(model, X_sample, feature_cols):
    """
    Compute SHAP values for a sample.
    Returns DataFrame with feature, shap_value, abs_shap.
    Falls back gracefully if shap not available.
    """
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_sample)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        if shap_vals.ndim == 1:
            sv = shap_vals
        else:
            sv = shap_vals[0]

        df_shap = pd.DataFrame({
            'Feature': feature_cols,
            'SHAP Value': sv,
            'Abs SHAP': np.abs(sv)
        }).sort_values('Abs SHAP', ascending=False)

        return df_shap

    except Exception as e:
        # Fallback: use feature importances
        fi = model.feature_importances_
        df_shap = pd.DataFrame({
            'Feature': feature_cols,
            'SHAP Value': fi,
            'Abs SHAP': fi
        }).sort_values('Abs SHAP', ascending=False)
        return df_shap


def risk_narrative(pd_score, cibil, foir, dpd90, income, loan_amt):
    """Generate plain-English credit narrative from model inputs."""
    lines = []

    if pd_score < 0.15:
        lines.append("✅ **Low Credit Risk** — Strong repayment probability.")
    elif pd_score < 0.35:
        lines.append("⚠️ **Moderate Credit Risk** — Monitor key parameters.")
    else:
        lines.append("🚨 **High Credit Risk** — Detailed underwriting required.")

    if cibil >= 750:
        lines.append(f"• CIBIL {cibil}: Excellent — reflects strong credit history.")
    elif cibil >= 650:
        lines.append(f"• CIBIL {cibil}: Average — some past irregularities possible.")
    else:
        lines.append(f"• CIBIL {cibil}: Below acceptable threshold — high default risk.")

    if foir <= 0.40:
        lines.append(f"• FOIR {foir:.1%}: Within RBI comfort zone (≤40%).")
    elif foir <= 0.55:
        lines.append(f"• FOIR {foir:.1%}: Elevated — borrower is moderately stretched.")
    else:
        lines.append(f"• FOIR {foir:.1%}: Exceeds safe limit — high repayment burden.")

    if dpd90 == 0:
        lines.append("• No 90-day delinquency history — clean track record.")
    else:
        lines.append(f"• {dpd90} DPD-90 occurrence(s) — significant NPA risk signal.")

    dti = loan_amt / income if income > 0 else 0
    if dti <= 3:
        lines.append(f"• Debt-to-Income: {dti:.1f}x — manageable leverage.")
    elif dti <= 6:
        lines.append(f"• Debt-to-Income: {dti:.1f}x — moderately leveraged.")
    else:
        lines.append(f"• Debt-to-Income: {dti:.1f}x — over-leveraged, concern area.")

    return "\n".join(lines)
