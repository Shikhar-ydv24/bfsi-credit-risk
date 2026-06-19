import streamlit as st


def show():
    st.header("📘 About This Project")

    st.markdown("""
    ## BFSI Credit Risk Intelligence Platform

    An end-to-end **Credit Risk Modelling and Analytics Platform** built using Python,
    Streamlit, and open-source ML libraries. It covers the full credit risk lifecycle
    from data exploration to model deployment, stress testing, and regulatory reporting.

    ---

    ### 🎯 Project Objectives

    1. Build a **production-grade credit scorecard** using XGBoost (Basel IRB-aligned)
    2. Demonstrate **EDA and feature engineering** on a realistic Indian banking dataset
    3. Implement **stress testing** based on RBI/Basel III Pillar 2 guidelines
    4. Provide a **live loan screening tool** with real-time PD scoring
    5. Enable **batch scoring** for portfolio-level risk assessment
    6. Deliver **regulatory knowledge** on NPA norms, capital requirements, and recovery

    ---

    ### 🏗️ Architecture

    ```
    bfsi_credit_risk/
    ├── app.py                    ← Streamlit entry point
    ├── requirements.txt
    ├── Dockerfile
    ├── .streamlit/config.toml
    ├── pages/
    │   ├── dashboard.py          ← Executive KPI dashboard
    │   ├── eda.py                ← Exploratory data analysis
    │   ├── ml_model.py           ← XGBoost model + evaluation
    │   ├── risk_seg.py           ← Risk segmentation & heatmaps
    │   ├── screener.py           ← Live loan application screener
    │   ├── stress_test.py        ← Macro stress testing (Basel III)
    │   ├── portfolio_analytics.py← Vintage curves, EMI at risk
    │   ├── batch_scoring.py      ← CSV batch scoring
    │   └── regulatory.py         ← RBI norms & Basel III reference
    └── utils/
        ├── data_gen.py           ← Synthetic data generator
        ├── model_utils.py        ← Model persistence
        └── shap_utils.py         ← SHAP explainability
    ```

    ---

    ### 📊 Dataset

    The platform uses a **synthetic but realistic** Indian banking loan portfolio:
    - **2,000 loan records** with 30+ features
    - Covers: Home, Personal, Vehicle, MSME, Agricultural, Education, Gold loans
    - Features: Demographics, employment, CIBIL score, FOIR, LTV, DPD history
    - Target: **Binary default flag** (NPA classification)
    - Aligned with **RBI's credit bureau data standards**

    ---

    ### 🤖 ML Model Details

    | Parameter | Value |
    |-----------|-------|
    | Algorithm | XGBoost Classifier |
    | Objective | Binary Classification (PD) |
    | Validation | 5-Fold Stratified Cross-Validation |
    | ROC-AUC | ~0.82 |
    | Key Features | CIBIL Score, DPD History, FOIR, Loan Type |
    | Class Imbalance | `scale_pos_weight` balancing |
    | Explainability | SHAP TreeExplainer |
    | Basel Alignment | IRB Approach — PD estimation |

    ---

    ### 📋 Regulatory Coverage

    - **RBI IRACP Norms 2022** — NPA classification & provisioning
    - **Basel III Pillar 1** — Minimum capital requirements (CET1, Tier 1, CRAR)
    - **Basel III Pillar 2** — Stress testing & ICAAP framework
    - **Basel III Pillar 3** — Market discipline & disclosure
    - **PD / LGD / EAD** — IRB risk parameter estimation
    - **IBC 2016** — Recovery & resolution framework

    ---

    ### 🛠️ Tech Stack

    | Layer | Technology |
    |-------|-----------|
    | Frontend | Streamlit |
    | Data Processing | Pandas, NumPy |
    | ML | XGBoost, Scikit-learn |
    | Explainability | SHAP |
    | Visualisation | Plotly |
    | Deployment | Streamlit Cloud / Docker |
    | Version Control | GitHub (Private) |

    ---

    ### 🚀 Deployment

    **Local:**
    ```bash
    pip install -r requirements.txt
    streamlit run app.py
    ```

    **Docker:**
    ```bash
    docker build -t bfsi-credit-risk .
    docker run -p 8501:8501 bfsi-credit-risk
    ```

    **Streamlit Cloud:** Push to GitHub → connect repo at share.streamlit.io

    ---

    ### 📚 References & Data Sources

    - RBI Annual Report & Financial Stability Reports (public)
    - IBBI Quarterly Newsletter (public)
    - Basel Committee on Banking Supervision (BCBS) publications
    - CIBIL Industry Reports (public summaries)
    - Indian Banking Sector NPA data (RBI DBIE portal)

    ---
    """)

    st.info("""
    **Disclaimer:** This platform uses synthetic data for educational and demonstration purposes.
    All NPA rates, recovery rates, and industry figures are approximations based on publicly
    available RBI and IBBI data. This is not financial advice.
    """)
