import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

from utils.data_gen import generate_loan_portfolio


@st.cache_resource
def get_model():
    df = generate_loan_portfolio(2000)
    feature_cols = [
        'age', 'annual_income_lakhs', 'loan_amount_lakhs', 'loan_tenure_months',
        'interest_rate_pct', 'cibil_score', 'foir', 'ltv_ratio',
        'existing_loans_count', 'existing_emi_lakhs', 'vintage_months',
        'num_enquiries_6m', 'dpd_30_count', 'dpd_60_count', 'dpd_90_count',
        'prev_writeoff', 'years_employed', 'debt_to_income',
        'loan_type', 'employment_type', 'collateral_type', 'education'
    ]
    cat_cols = ['loan_type', 'employment_type', 'collateral_type', 'education']
    encoders = {}
    df_model = df[feature_cols + ['default']].copy()
    for col in cat_cols:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col])
        encoders[col] = le

    X = df_model[feature_cols]
    y = df_model['default']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.08,
                           subsample=0.8, colsample_bytree=0.8, random_state=42,
                           scale_pos_weight=(y_train==0).sum()/(y_train==1).sum(),
                           use_label_encoder=False, eval_metric='auc')
    model.fit(X_train, y_train)
    return model, encoders, feature_cols


def show():
    st.header("📋 Real-Time Loan Application Screener")
    st.markdown("""
    Enter applicant details below to get an **instant credit risk assessment**
    powered by the XGBoost model — mimicking a bank's **loan origination system (LOS)**.
    """)

    model, encoders, feature_cols = get_model()

    with st.expander("ℹ️ How this screener works", expanded=False):
        st.markdown("""
        This screener uses the trained XGBoost model to compute:
        - **Probability of Default (PD)** — likelihood the borrower will not repay
        - **Internal Risk Grade** — AAA to CCC, based on credit parameters
        - **FOIR Check** — RBI mandated fixed obligation ratio
        - **Go / No-Go Recommendation** — rule-based + ML hybrid
        """)

    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("👤 Applicant Details")
        age = st.slider("Age", 18, 70, 35)
        gender = st.selectbox("Gender", ['Male', 'Female'])
        education = st.selectbox("Education",
            ['Below 10th', '10th Pass', '12th Pass', 'Graduate', 'Post Graduate'])
        marital_status = st.selectbox("Marital Status", ['Single', 'Married', 'Divorced'])
        employment_type = st.selectbox("Employment Type",
            ['Salaried-Private', 'Salaried-PSU', 'Self-Employed', 'Business Owner', 'Retired'])
        years_employed = st.slider("Years in Current Job", 0.5, 35.0, 5.0, 0.5)
        annual_income = st.number_input("Annual Income (₹ Lakhs)", 1.0, 200.0, 8.0, 0.5)

    with col_r:
        st.subheader("💳 Loan & Credit Details")
        loan_type = st.selectbox("Loan Type",
            ['Home Loan', 'Personal Loan', 'Vehicle Loan', 'Education Loan',
             'MSME Loan', 'Agricultural Loan', 'Gold Loan'])
        loan_amount = st.number_input("Loan Amount (₹ Lakhs)", 0.5, 200.0, 10.0, 0.5)
        loan_tenure = st.selectbox("Loan Tenure (Months)", [12, 24, 36, 48, 60, 84, 120, 180, 240, 300])
        interest_rate = st.slider("Interest Rate (%)", 7.0, 22.0, 12.0, 0.25)
        cibil_score = st.slider("CIBIL Score", 300, 900, 700)
        existing_loans = st.number_input("Existing Active Loans", 0, 10, 1)
        existing_emi = st.number_input("Total Existing EMI (₹ Lakhs/month)", 0.0, 10.0, 0.5, 0.1)
        vintage = st.slider("Bank Relationship (Months)", 0, 120, 24)
        enquiries = st.slider("Credit Enquiries (Last 6 Months)", 0, 10, 1)
        dpd30 = st.slider("DPD 30 Occurrences (Past 12 Months)", 0, 5, 0)
        dpd60 = st.slider("DPD 60 Occurrences", 0, 5, 0)
        dpd90 = st.slider("DPD 90 Occurrences", 0, 5, 0)
        prev_writeoff = st.selectbox("Previous Write-Off?", [0, 1],
                                     format_func=lambda x: 'Yes' if x else 'No')

    # Derived
    monthly_rate = interest_rate / (12 * 100)
    emi = (loan_amount * monthly_rate * (1 + monthly_rate) ** loan_tenure /
           ((1 + monthly_rate) ** loan_tenure - 1))
    monthly_income = annual_income / 12
    proposed_foir = (emi + existing_emi) / monthly_income
    ltv = min(loan_amount / (loan_amount * 1.2), 0.95)
    debt_to_income = loan_amount / annual_income

    # Encode
    collateral = 'Secured' if loan_type in ['Home Loan', 'Vehicle Loan', 'Gold Loan', 'Agricultural Loan'] else 'Unsecured'

    input_dict = {
        'age': age, 'annual_income_lakhs': annual_income,
        'loan_amount_lakhs': loan_amount, 'loan_tenure_months': loan_tenure,
        'interest_rate_pct': interest_rate, 'cibil_score': cibil_score,
        'foir': proposed_foir, 'ltv_ratio': ltv,
        'existing_loans_count': existing_loans, 'existing_emi_lakhs': existing_emi,
        'vintage_months': vintage, 'num_enquiries_6m': enquiries,
        'dpd_30_count': dpd30, 'dpd_60_count': dpd60, 'dpd_90_count': dpd90,
        'prev_writeoff': prev_writeoff, 'years_employed': years_employed,
        'debt_to_income': debt_to_income,
        'loan_type': loan_type, 'employment_type': employment_type,
        'collateral_type': collateral, 'education': education
    }

    cat_cols = ['loan_type', 'employment_type', 'collateral_type', 'education']
    for col in cat_cols:
        try:
            input_dict[col] = encoders[col].transform([input_dict[col]])[0]
        except ValueError:
            input_dict[col] = 0

    input_df = pd.DataFrame([input_dict])[feature_cols]

    if st.button("🔍 Run Credit Assessment", type="primary", use_container_width=True):
        pd_score = model.predict_proba(input_df)[0][1]

        # Risk grade
        if cibil_score >= 800 and proposed_foir < 0.35 and dpd90 == 0:
            grade = 'AAA'
        elif cibil_score >= 750 and proposed_foir < 0.40:
            grade = 'AA'
        elif cibil_score >= 700 and proposed_foir < 0.50:
            grade = 'A'
        elif cibil_score >= 650 and proposed_foir < 0.55:
            grade = 'BBB'
        elif cibil_score >= 600:
            grade = 'BB'
        elif cibil_score >= 550:
            grade = 'B'
        else:
            grade = 'CCC'

        # Decision
        hard_decline = (
            cibil_score < 550 or
            proposed_foir > 0.65 or
            prev_writeoff == 1 or
            dpd90 >= 2 or
            pd_score > 0.55
        )
        conditional = (
            0.30 < pd_score <= 0.55 or
            proposed_foir > 0.50 or
            cibil_score < 650
        )

        st.markdown("---")
        st.subheader("📋 Credit Assessment Result")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("PD Score", f"{pd_score:.1%}")
        c2.metric("Risk Grade", grade)
        c3.metric("FOIR", f"{proposed_foir:.1%}", delta="↑ High" if proposed_foir > 0.5 else "✓ OK")
        c4.metric("Proposed EMI", f"₹{emi*100000:,.0f}/mo")

        if hard_decline:
            st.error("🚫 **DECLINE** — Application does not meet minimum credit criteria")
        elif conditional:
            st.warning("⚠️ **CONDITIONAL APPROVAL** — Refer to credit committee for manual review")
        else:
            st.success("✅ **APPROVE** — Application meets credit underwriting standards")

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=pd_score * 100,
            title={'text': "Probability of Default (%)"},
            delta={'reference': 15, 'increasing': {'color': "red"}, 'decreasing': {'color': "green"}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': '#1565c0'},
                'steps': [
                    {'range': [0, 20], 'color': '#c8e6c9'},
                    {'range': [20, 40], 'color': '#fff9c4'},
                    {'range': [40, 60], 'color': '#ffe0b2'},
                    {'range': [60, 100], 'color': '#ffcdd2'},
                ],
                'threshold': {'line': {'color': 'red', 'width': 4}, 'value': 40}
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

        # Risk flags
        st.subheader("🚩 Risk Flag Summary")
        flags = []
        if cibil_score < 650: flags.append(("⚠️", "Low CIBIL Score", f"{cibil_score}", "High Risk"))
        if proposed_foir > 0.5: flags.append(("⚠️", "High FOIR", f"{proposed_foir:.1%}", "Exceeds 50% limit"))
        if dpd90 > 0: flags.append(("🔴", "DPD 90 History", f"{dpd90} occurrence(s)", "NPA Risk"))
        if prev_writeoff: flags.append(("🔴", "Previous Write-Off", "Yes", "Regulatory Concern"))
        if enquiries > 4: flags.append(("⚠️", "Multiple Enquiries", f"{enquiries}", "Credit Hunger"))
        if debt_to_income > 5: flags.append(("⚠️", "High Debt-to-Income", f"{debt_to_income:.1f}x", "Over-leveraged"))

        if not flags:
            st.success("✅ No critical risk flags identified")
        else:
            for icon, flag, value, reason in flags:
                st.markdown(f"{icon} **{flag}**: `{value}` — {reason}")
