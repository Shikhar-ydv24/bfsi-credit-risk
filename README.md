# 🏦 BFSI Credit Risk Intelligence Platform

An end-to-end **Credit Risk Modelling & Analytics Platform** for Indian banking,
built with Streamlit, XGBoost, and Plotly. Covers EDA, ML scoring, stress testing,
batch scoring, regulatory reference (RBI / Basel III), and live loan screening.

---

## 📸 Platform Modules

| Module | Description |
|--------|-------------|
| 🏠 Executive Dashboard | KPI cards, portfolio treemap, RBI NPA trend, sectoral breakdown |
| 📊 EDA & Data Insights | Distributions, correlations, CIBIL bands, FOIR analysis |
| 🤖 ML Credit Scoring | XGBoost PD model, ROC-AUC, SHAP feature importance |
| ⚠️ Risk Segmentation | Green/Amber/Red buckets, migration matrix, HHI concentration |
| 📋 Loan Application Screener | Real-time PD scoring, risk grade, go/no-go decision |
| 📂 Batch Scoring | Upload CSV → score all → download results |
| 📈 Portfolio Analytics | Vintage curves, EMI at Risk, recovery modelling, cohort heatmap |
| 🌪️ Stress Testing | Macro scenario engine, Basel III capital buffer checks |
| 📜 Regulatory Reference | Basel III pillars, PD/LGD/EAD calculator, RBI NPA norms |

---

## 🚀 Quick Start (Local)

### Prerequisites
- Python 3.9+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/bfsi-credit-risk.git
cd bfsi-credit-risk

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## ☁️ Deploy on Streamlit Cloud (Free)

### Step-by-step

1. **Push your code to GitHub** (see GitHub Setup below)

2. Go to **[share.streamlit.io](https://share.streamlit.io)**

3. Click **"New app"**

4. Fill in:
   - **Repository:** `YOUR_USERNAME/bfsi-credit-risk`
   - **Branch:** `main`
   - **Main file path:** `app.py`

5. Click **"Deploy!"**

Your app will be live at:
`https://YOUR_USERNAME-bfsi-credit-risk-app-XXXX.streamlit.app`

> ⚠️ **Streamlit Cloud free tier:** 1 GB RAM. The app is optimised for this limit.

---

## 🐳 Docker Deployment

```bash
# Build image
docker build -t bfsi-credit-risk .

# Run container
docker run -p 8501:8501 bfsi-credit-risk

# Open in browser
# http://localhost:8501
```

---

## 📁 Project Structure

```
bfsi_credit_risk/
├── app.py                        # Main Streamlit entry point
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Container config
├── README.md                     # This file
├── .gitignore
├── .streamlit/
│   └── config.toml               # Theme & server settings
├── pages/
│   ├── __init__.py
│   ├── dashboard.py              # Executive dashboard
│   ├── eda.py                    # Exploratory data analysis
│   ├── ml_model.py               # ML model training & evaluation
│   ├── risk_seg.py               # Risk segmentation
│   ├── screener.py               # Live loan screener
│   ├── batch_scoring.py          # Batch CSV scoring
│   ├── portfolio_analytics.py    # Vintage, EMI at Risk, recovery
│   ├── stress_test.py            # Macro stress testing
│   ├── regulatory.py             # Basel III / RBI norms reference
│   └── about.py                  # Project documentation
├── utils/
│   ├── __init__.py
│   ├── data_gen.py               # Synthetic data generator
│   ├── model_utils.py            # Model persistence (save/load)
│   └── shap_utils.py             # SHAP explainability helpers
├── data/                         # (ignored by git — for local CSVs)
│   └── .gitkeep
└── models/                       # (ignored by git — for saved models)
    └── .gitkeep
```

---

## 🤖 Model Details

- **Algorithm:** XGBoost Classifier
- **Task:** Binary classification — Probability of Default (PD)
- **Validation:** 5-fold Stratified Cross-Validation
- **ROC-AUC:** ~0.82
- **Key features:** CIBIL Score, DPD-30/60/90, FOIR, Loan Type, Employment Type
- **Class imbalance handling:** `scale_pos_weight` (ratio of negatives to positives)
- **Basel alignment:** IRB approach — PD estimation for capital calculation

---

## 📚 Data

Synthetic dataset of **2,000 loan records** mimicking an Indian retail banking portfolio:

| Feature Category | Examples |
|-----------------|---------|
| Demographics | Age, Gender, Education, State |
| Employment | Type (Salaried/Self-Employed), Tenure, Annual Income |
| Loan | Type, Amount, Tenure, Interest Rate, EMI |
| Credit Bureau | CIBIL Score, DPD history, No. of enquiries |
| Derived | FOIR, LTV, Debt-to-Income, Internal Risk Grade |
| Target | Default (0 = Performing, 1 = NPA) |

---

## 📋 GitHub Setup Guide

See `GITHUB_SETUP.md` for step-by-step git commands.

---

## ⚖️ Disclaimer

This platform uses **synthetic data** for educational purposes. All NPA rates,
recovery rates, and industry benchmarks are approximations from publicly available
RBI and IBBI data. **Not financial advice.**

---

## 🙏 References

- RBI Annual Report & Financial Stability Reports
- IBBI Quarterly Newsletter
- Basel Committee on Banking Supervision (BCBS)
- CIBIL Industry Insights
- RBI DBIE Data Portal
