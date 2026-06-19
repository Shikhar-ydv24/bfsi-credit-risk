"""
Batch Scoring — Upload a CSV of loan applications,
score all with XGBoost, download results with risk flags.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io
from utils.data_gen import generate_loan_portfolio
from utils.model_utils import FEATURE_COLS, CAT_COLS

@st.cache_resource
def get_model():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from xgboost import XGBClassifier
    import warnings
    warnings.filterwarnings('ignore')

    df = generate_loan_portfolio(2000)
    df_model = df[FEATURE_COLS + ['default']].copy()
    encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col])
        encoders[col] = le

    X = df_model[FEATURE_COLS]
    y = df_model['default']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        scale_pos_weight=(y_train==0).sum()/(y_train==1).sum(),
        use_label_encoder=False, eval_metric='auc'
    )
    model.fit(X_train, y_train)
    return model, encoders


def assign_grade(row):
    c, f, d = row['cibil_score'], row['foir'], row['dpd_90_count']
    if c >= 800 and f < 0.35 and d == 0: return 'AAA'
    elif c >= 750 and f < 0.40: return 'AA'
    elif c >= 700 and f < 0.50: return 'A'
    elif c >= 650 and f < 0.55: return 'BBB'
    elif c >= 600: return 'BB'
    elif c >= 550: return 'B'
    else: return 'CCC'


def decision(row):
    if (row['cibil_score'] < 550 or row['foir'] > 0.65 or
            row['prev_writeoff'] == 1 or row['dpd_90_count'] >= 2 or row['pd_score'] > 0.55):
        return 'DECLINE'
    elif row['pd_score'] > 0.30 or row['foir'] > 0.50 or row['cibil_score'] < 650:
        return 'REFER'
    else:
        return 'APPROVE'


def show():
    st.header("📂 Batch Loan Application Scoring")
    st.markdown("""
    Upload a CSV of loan applications to score all records in one shot.
    The model assigns **PD scores, risk grades, and decisions** — ready to download.
    """)

    # Template download
    st.subheader("1️⃣  Download Template")
    sample = generate_loan_portfolio(10)
    template_cols = [
        'age', 'annual_income_lakhs', 'loan_amount_lakhs', 'loan_tenure_months',
        'interest_rate_pct', 'cibil_score', 'foir', 'ltv_ratio',
        'existing_loans_count', 'existing_emi_lakhs', 'vintage_months',
        'num_enquiries_6m', 'dpd_30_count', 'dpd_60_count', 'dpd_90_count',
        'prev_writeoff', 'years_employed', 'debt_to_income',
        'loan_type', 'employment_type', 'collateral_type', 'education'
    ]
    template_df = sample[template_cols].copy()
    csv_bytes = template_df.to_csv(index=False).encode()
    st.download_button(
        "⬇️  Download Sample CSV Template",
        data=csv_bytes,
        file_name="loan_applications_template.csv",
        mime="text/csv"
    )
    st.caption(f"Template has {len(template_df)} sample rows with all required columns.")

    st.markdown("---")
    st.subheader("2️⃣  Upload Your Applications")
    uploaded = st.file_uploader("Upload CSV file", type=['csv'])

    # If no file, use sample data for demo
    use_sample = st.checkbox("Use sample data for demo (if no file uploaded)", value=True)

    if uploaded is not None:
        input_df = pd.read_csv(uploaded)
        st.success(f"✅ Loaded {len(input_df):,} applications from uploaded file.")
    elif use_sample:
        input_df = generate_loan_portfolio(50)[template_cols].copy()
        st.info("📋 Using 50-row sample dataset for demonstration.")
    else:
        st.warning("Please upload a CSV file or enable the sample data checkbox.")
        return

    # Validate columns
    missing = [c for c in template_cols if c not in input_df.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        return

    st.dataframe(input_df.head(5), use_container_width=True)

    if st.button("🚀 Run Batch Scoring", type="primary", use_container_width=True):
        with st.spinner("Scoring all applications..."):
            model, encoders = get_model()
            score_df = input_df[template_cols].copy()

            for col in CAT_COLS:
                try:
                    score_df[col] = encoders[col].transform(score_df[col].astype(str))
                except ValueError as e:
                    # Handle unseen categories
                    score_df[col] = score_df[col].apply(
                        lambda x: encoders[col].transform([x])[0]
                        if x in encoders[col].classes_ else 0
                    )

            probs = model.predict_proba(score_df[FEATURE_COLS])[:, 1]

        result_df = input_df.copy()
        result_df['pd_score'] = probs.round(4)
        result_df['pd_pct'] = (probs * 100).round(2)
        result_df['risk_grade'] = result_df.apply(assign_grade, axis=1)
        result_df['decision'] = result_df.apply(decision, axis=1)

        st.markdown("---")
        st.subheader("3️⃣  Batch Scoring Results")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Applications", len(result_df))
        c2.metric("APPROVE", (result_df['decision']=='APPROVE').sum(),
                  delta=f"{(result_df['decision']=='APPROVE').mean()*100:.1f}%")
        c3.metric("REFER", (result_df['decision']=='REFER').sum(),
                  delta=f"{(result_df['decision']=='REFER').mean()*100:.1f}%")
        c4.metric("DECLINE", (result_df['decision']=='DECLINE').sum(),
                  delta=f"{(result_df['decision']=='DECLINE').mean()*100:.1f}%",
                  delta_color="inverse")

        col_a, col_b = st.columns(2)
        with col_a:
            decision_counts = result_df['decision'].value_counts().reset_index()
            decision_counts.columns = ['Decision', 'Count']
            fig1 = px.pie(
                decision_counts, names='Decision', values='Count', hole=0.4,
                color='Decision',
                color_discrete_map={'APPROVE':'#388e3c','REFER':'#f57c00','DECLINE':'#d32f2f'},
                title="Decision Distribution"
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col_b:
            fig2 = px.histogram(
                result_df, x='pd_pct', color='decision',
                color_discrete_map={'APPROVE':'#388e3c','REFER':'#f57c00','DECLINE':'#d32f2f'},
                nbins=30, barmode='stack', opacity=0.85,
                title="PD Score Distribution by Decision",
                labels={'pd_pct': 'PD Score (%)'}
            )
            st.plotly_chart(fig2, use_container_width=True)

        # Grade distribution
        grade_order = ['AAA','AA','A','BBB','BB','B','CCC']
        grade_counts = result_df['risk_grade'].value_counts().reindex(grade_order).fillna(0).reset_index()
        grade_counts.columns = ['Grade', 'Count']
        fig3 = px.bar(
            grade_counts, x='Grade', y='Count',
            color='Count', color_continuous_scale='RdYlGn_r',
            title="Risk Grade Distribution of Batch"
        )
        st.plotly_chart(fig3, use_container_width=True)

        # Display result table
        display_cols = ['cibil_score', 'annual_income_lakhs', 'loan_amount_lakhs',
                        'loan_type', 'foir', 'pd_pct', 'risk_grade', 'decision']
        st.dataframe(
            result_df[display_cols].style
                .background_gradient(cmap='RdYlGn_r', subset=['pd_pct'])
                .applymap(lambda v: 'background: #c8e6c9' if v == 'APPROVE'
                          else ('background: #fff9c4' if v == 'REFER'
                          else 'background: #ffcdd2') if v in ['APPROVE','REFER','DECLINE'] else '',
                          subset=['decision']),
            use_container_width=True
        )

        # Download results
        result_csv = result_df.to_csv(index=False).encode()
        st.download_button(
            "⬇️  Download Scored Results CSV",
            data=result_csv,
            file_name="batch_scoring_results.csv",
            mime="text/csv",
            use_container_width=True
        )
