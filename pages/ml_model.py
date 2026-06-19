import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, precision_recall_curve)
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

from utils.data_gen import generate_loan_portfolio


@st.cache_data
def load_and_train():
    df = generate_loan_portfolio(2000)

    feature_cols = [
        'age', 'annual_income_lakhs', 'loan_amount_lakhs', 'loan_tenure_months',
        'interest_rate_pct', 'cibil_score', 'foir', 'ltv_ratio',
        'existing_loans_count', 'existing_emi_lakhs', 'vintage_months',
        'num_enquiries_6m', 'dpd_30_count', 'dpd_60_count', 'dpd_90_count',
        'prev_writeoff', 'years_employed', 'debt_to_income',
        'loan_type', 'employment_type', 'collateral_type', 'education'
    ]

    df_model = df[feature_cols + ['default']].copy()

    # Encode categoricals
    cat_cols = ['loan_type', 'employment_type', 'collateral_type', 'education']
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col])
        encoders[col] = le

    X = df_model[feature_cols]
    y = df_model['default']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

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

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    # Cross-val AUC
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)

    return (model, X_test, y_test, y_prob, y_pred,
            fpr, tpr, auc, precision, recall, cm,
            report, feature_importance, cv_scores, feature_cols)


def show():
    st.header("🤖 ML Credit Scoring Model")
    st.markdown("""
    XGBoost-based credit scoring model trained on the loan portfolio.
    Produces **Probability of Default (PD)** aligned with **Basel II/III IRB approach**.
    """)

    with st.spinner("Training XGBoost model..."):
        (model, X_test, y_test, y_prob, y_pred,
         fpr, tpr, auc, precision, recall, cm,
         report, feature_importance, cv_scores, feature_cols) = load_and_train()

    # Performance KPIs
    st.subheader("📊 Model Performance")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("ROC-AUC", f"{auc:.4f}")
    col2.metric("5-Fold CV AUC", f"{cv_scores.mean():.4f} ± {cv_scores.std():.3f}")
    col3.metric("Precision (Default)", f"{report['1']['precision']:.3f}")
    col4.metric("Recall (Default)", f"{report['1']['recall']:.3f}")
    col5.metric("F1-Score (Default)", f"{report['1']['f1-score']:.3f}")

    tab1, tab2, tab3 = st.tabs(["📈 ROC & PR Curves", "📉 Confusion Matrix", "🔍 Feature Importance"])

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
                                          name=f'XGBoost (AUC={auc:.3f})',
                                          line=dict(color='#1565c0', width=2.5)))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                          name='Random Baseline',
                                          line=dict(dash='dot', color='gray')))
            fig_roc.update_layout(
                title='ROC Curve', xaxis_title='FPR', yaxis_title='TPR', height=380
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with col_b:
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(x=recall, y=precision, mode='lines',
                                         name='Precision-Recall',
                                         line=dict(color='#d32f2f', width=2.5)))
            fig_pr.update_layout(
                title='Precision-Recall Curve',
                xaxis_title='Recall', yaxis_title='Precision', height=380
            )
            st.plotly_chart(fig_pr, use_container_width=True)

        # Score distribution
        score_df = pd.DataFrame({'PD Score': y_prob, 'Actual': y_test.values})
        fig_dist = px.histogram(
            score_df, x='PD Score', color=score_df['Actual'].map({0: 'Performing', 1: 'Default'}),
            nbins=40, barmode='overlay', opacity=0.7,
            color_discrete_map={'Performing': '#388e3c', 'Default': '#d32f2f'},
            title="PD Score Distribution by Actual Outcome"
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with tab2:
        fig_cm = px.imshow(
            cm, text_auto=True,
            labels=dict(x='Predicted', y='Actual'),
            x=['Performing', 'Default'], y=['Performing', 'Default'],
            color_continuous_scale='Blues',
            title='Confusion Matrix'
        )
        fig_cm.update_layout(height=380)
        col_cm, col_rep = st.columns([1, 1])
        with col_cm:
            st.plotly_chart(fig_cm, use_container_width=True)
        with col_rep:
            st.subheader("Classification Report")
            report_df = pd.DataFrame(report).T.round(3)
            st.dataframe(report_df.style.background_gradient(cmap='Blues', subset=['f1-score']),
                         use_container_width=True)

    with tab3:
        fig_fi = px.bar(
            feature_importance.head(15),
            x='Importance', y='Feature',
            orientation='h',
            color='Importance',
            color_continuous_scale='Blues',
            title='Top 15 Feature Importances (XGBoost Gain)'
        )
        fig_fi.update_layout(height=450, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_fi, use_container_width=True)

        st.markdown("""
        **Key Insight:** CIBIL score, DPD counts (30/60/90 days), FOIR, and loan type
        are the dominant predictors — consistent with Indian banking credit underwriting practices.
        """)
