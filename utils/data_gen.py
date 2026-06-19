"""
Synthetic BFSI Credit Risk Dataset Generator
Mimics real-world Indian banking loan portfolio data
aligned with RBI guidelines and Basel III frameworks.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

np.random.seed(42)


def generate_loan_portfolio(n=2000):
    """Generate a realistic Indian bank loan portfolio dataset."""

    # Demographics
    age = np.random.randint(22, 65, n)
    gender = np.random.choice(['Male', 'Female'], n, p=[0.65, 0.35])
    education = np.random.choice(
        ['Below 10th', '10th Pass', '12th Pass', 'Graduate', 'Post Graduate'],
        n, p=[0.05, 0.10, 0.20, 0.45, 0.20]
    )
    marital_status = np.random.choice(['Single', 'Married', 'Divorced'], n, p=[0.30, 0.65, 0.05])

    # Employment
    employment_type = np.random.choice(
        ['Salaried-Private', 'Salaried-PSU', 'Self-Employed', 'Business Owner', 'Retired'],
        n, p=[0.40, 0.15, 0.25, 0.15, 0.05]
    )
    years_employed = np.clip(np.random.exponential(5, n), 0.5, 35).round(1)

    # Income (in INR Lakhs per annum)
    base_income = np.where(
        employment_type == 'Salaried-PSU', np.random.normal(8, 3, n),
        np.where(employment_type == 'Business Owner', np.random.normal(18, 8, n),
        np.where(employment_type == 'Retired', np.random.normal(4, 1.5, n),
        np.random.normal(10, 5, n)))
    )
    annual_income = np.clip(base_income, 1.5, 100).round(2)

    # Loan details
    loan_type = np.random.choice(
        ['Home Loan', 'Personal Loan', 'Vehicle Loan', 'Education Loan',
         'MSME Loan', 'Agricultural Loan', 'Gold Loan'],
        n, p=[0.25, 0.20, 0.15, 0.10, 0.15, 0.08, 0.07]
    )

    loan_amount = np.where(
        loan_type == 'Home Loan', np.random.uniform(15, 150, n),
        np.where(loan_type == 'MSME Loan', np.random.uniform(5, 50, n),
        np.where(loan_type == 'Personal Loan', np.random.uniform(0.5, 15, n),
        np.where(loan_type == 'Vehicle Loan', np.random.uniform(3, 20, n),
        np.where(loan_type == 'Education Loan', np.random.uniform(2, 25, n),
        np.where(loan_type == 'Agricultural Loan', np.random.uniform(0.5, 10, n),
        np.random.uniform(0.5, 5, n))))))  # Gold Loan
    ).round(2)

    loan_tenure_months = np.where(
        loan_type == 'Home Loan', np.random.choice([120, 180, 240, 300], n),
        np.where(loan_type == 'Personal Loan', np.random.choice([12, 24, 36, 48, 60], n),
        np.where(loan_type == 'Vehicle Loan', np.random.choice([36, 48, 60, 84], n),
        np.random.choice([24, 36, 48, 60, 84, 120], n)))
    )

    interest_rate = np.where(
        loan_type == 'Home Loan', np.random.uniform(7.5, 9.5, n),
        np.where(loan_type == 'Agricultural Loan', np.random.uniform(7.0, 9.0, n),
        np.where(loan_type == 'Gold Loan', np.random.uniform(8.0, 11.0, n),
        np.where(loan_type == 'MSME Loan', np.random.uniform(9.0, 14.0, n),
        np.random.uniform(10.0, 18.0, n))))
    ).round(2)

    # Credit metrics
    cibil_score = np.clip(
        np.random.normal(700, 80, n).round(0).astype(int), 300, 900
    )

    existing_loans = np.random.poisson(1.2, n)
    existing_emi = (annual_income * np.random.uniform(0.05, 0.35, n) / 12).round(2)

    # Calculate EMI
    monthly_rate = interest_rate / (12 * 100)
    emi = (loan_amount * monthly_rate * (1 + monthly_rate) ** loan_tenure_months /
           ((1 + monthly_rate) ** loan_tenure_months - 1)).round(2)

    # FOIR (Fixed Obligation to Income Ratio)
    monthly_income = (annual_income * 100000 / 12).round(0)  # in INR
    foir = ((emi * 100 + existing_emi * 100000 / 12) / monthly_income).round(3)
    foir = np.clip(foir, 0.05, 0.95)

    # LTV (Loan to Value)
    ltv = np.where(
        loan_type == 'Home Loan', np.random.uniform(0.50, 0.90, n),
        np.random.uniform(0.60, 1.0, n)
    ).round(3)

    # Collateral
    collateral = np.where(
        loan_type.isin(['Home Loan', 'Vehicle Loan', 'Gold Loan', 'Agricultural Loan'])
        if hasattr(loan_type, 'isin') else
        np.isin(loan_type, ['Home Loan', 'Vehicle Loan', 'Gold Loan', 'Agricultural Loan']),
        'Secured', 'Unsecured'
    )

    # State / Geography
    states = ['Maharashtra', 'Tamil Nadu', 'Karnataka', 'Gujarat', 'Rajasthan',
              'Uttar Pradesh', 'West Bengal', 'Telangana', 'Kerala', 'Delhi NCR',
              'Punjab', 'Haryana', 'Bihar', 'Madhya Pradesh', 'Odisha']
    state = np.random.choice(states, n)

    # Banking behavior
    vintage_months = np.random.randint(6, 120, n)  # relationship with bank
    num_enquiries_6m = np.random.poisson(1.5, n)
    dpd_30_count = np.random.poisson(0.5, n)  # days past due 30
    dpd_60_count = np.clip(dpd_30_count - np.random.poisson(0.3, n), 0, None)
    dpd_90_count = np.clip(dpd_60_count - np.random.poisson(0.2, n), 0, None)

    # Write-offs history
    prev_writeoff = np.random.choice([0, 1], n, p=[0.92, 0.08])

    # TARGET: Default (NPA)
    # Logistic model based on risk factors
    risk_score = (
        -0.005 * cibil_score
        + 0.8 * foir
        + 0.3 * num_enquiries_6m
        + 0.5 * dpd_30_count
        + 0.8 * dpd_60_count
        + 1.2 * dpd_90_count
        + 1.5 * prev_writeoff
        - 0.02 * years_employed
        + 0.3 * (loan_type == 'Personal Loan').astype(int)
        + 0.2 * (loan_type == 'MSME Loan').astype(int)
        + np.random.normal(0, 0.3, n)
    )

    prob_default = 1 / (1 + np.exp(-risk_score + 1))
    default = (np.random.uniform(0, 1, n) < prob_default).astype(int)

    # Risk grade (internal rating)
    def assign_grade(cibil, foir, dpd):
        if cibil >= 800 and foir < 0.35 and dpd == 0:
            return 'AAA'
        elif cibil >= 750 and foir < 0.40:
            return 'AA'
        elif cibil >= 700 and foir < 0.50:
            return 'A'
        elif cibil >= 650 and foir < 0.55:
            return 'BBB'
        elif cibil >= 600:
            return 'BB'
        elif cibil >= 550:
            return 'B'
        else:
            return 'CCC'

    risk_grade = [assign_grade(c, f, d) for c, f, d in zip(cibil_score, foir, dpd_90_count)]

    df = pd.DataFrame({
        'loan_id': [f'LOAN{str(i).zfill(6)}' for i in range(1, n+1)],
        'age': age,
        'gender': gender,
        'education': education,
        'marital_status': marital_status,
        'state': state,
        'employment_type': employment_type,
        'years_employed': years_employed,
        'annual_income_lakhs': annual_income,
        'loan_type': loan_type,
        'loan_amount_lakhs': loan_amount,
        'loan_tenure_months': loan_tenure_months,
        'interest_rate_pct': interest_rate,
        'emi_lakhs': emi,
        'cibil_score': cibil_score,
        'foir': foir,
        'ltv_ratio': ltv,
        'collateral_type': collateral,
        'existing_loans_count': existing_loans,
        'existing_emi_lakhs': existing_emi,
        'vintage_months': vintage_months,
        'num_enquiries_6m': num_enquiries_6m,
        'dpd_30_count': dpd_30_count,
        'dpd_60_count': dpd_60_count,
        'dpd_90_count': dpd_90_count,
        'prev_writeoff': prev_writeoff,
        'internal_risk_grade': risk_grade,
        'default': default,
    })

    # Compute derived fields
    df['debt_to_income'] = (df['loan_amount_lakhs'] / df['annual_income_lakhs']).round(3)
    df['monthly_income_lakhs'] = (df['annual_income_lakhs'] / 12).round(3)
    df['npa_flag'] = df['default'].map({0: 'Performing', 1: 'NPA'})

    return df


def get_sector_npa_data():
    """Sectoral NPA data based on RBI reports (approximate public data)."""
    return pd.DataFrame({
        'Sector': ['Agriculture', 'MSME', 'Corporate', 'Retail-Home', 'Retail-Personal',
                   'Retail-Vehicle', 'Education', 'Infrastructure'],
        'NPA_Rate_Pct': [10.2, 8.9, 5.1, 2.3, 3.8, 2.9, 7.2, 4.6],
        'Outstanding_Crore': [18200, 24500, 38000, 32000, 15000, 12000, 4500, 22000],
        'YoY_Change': [-0.8, -1.2, -2.1, 0.2, 0.5, -0.3, 1.1, -0.9]
    })


def get_rbi_npa_trend():
    """RBI Gross NPA trend data (public)."""
    return pd.DataFrame({
        'Year': ['FY18', 'FY19', 'FY20', 'FY21', 'FY22', 'FY23', 'FY24'],
        'GNPA_Pct': [11.2, 9.3, 8.2, 7.4, 5.8, 3.9, 3.2],
        'NNPA_Pct': [6.0, 4.6, 3.8, 2.7, 1.7, 1.0, 0.8],
        'PCR_Pct': [47.0, 53.0, 62.0, 74.0, 75.0, 76.0, 76.0],
    })
