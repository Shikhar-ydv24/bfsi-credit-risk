import streamlit as st

st.set_page_config(
    page_title="BFSI Credit Risk Intelligence Platform",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a237e 0%, #0d47a1 50%, #1565c0 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-left: 4px solid #1565c0;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .risk-high { color: #d32f2f; font-weight: bold; }
    .risk-medium { color: #f57c00; font-weight: bold; }
    .risk-low { color: #388e3c; font-weight: bold; }
    div[data-testid="stSidebarNav"] { display: none; }
    section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>🏦 BFSI Credit Risk Intelligence Platform</h1>
    <p style="font-size:1.1rem; margin:0">
        End-to-End Credit Risk Modelling &nbsp;|&nbsp; RBI Basel III Aligned &nbsp;|&nbsp; ML-Powered Insights
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("🏦 Navigation")
st.sidebar.markdown("---")

pages = {
    "🏠 Executive Dashboard":        "dashboard",
    "📊 EDA & Data Insights":         "eda",
    "🤖 ML Credit Scoring":           "ml_model",
    "⚠️  Risk Segmentation":          "risk_seg",
    "📋 Loan Application Screener":   "screener",
    "📂 Batch Scoring":               "batch_scoring",
    "📈 Portfolio Analytics":         "portfolio_analytics",
    "🌪️  Portfolio Stress Testing":   "stress_test",
    "📜 Regulatory & Basel III":      "regulatory",
    "📘 About":                       "about",
}

selection = st.sidebar.radio("Go to", list(pages.keys()))
st.sidebar.markdown("---")
st.sidebar.markdown("""
**Model:** XGBoost + SHAP  
**Data:** Synthetic Indian Banking Portfolio (2,000 loans)  
**Framework:** RBI / Basel III Aligned  
""")
st.sidebar.caption("© BFSI Credit Risk Platform")

page_key = pages[selection]

if page_key == "dashboard":
    from pages import dashboard; dashboard.show()
elif page_key == "eda":
    from pages import eda; eda.show()
elif page_key == "ml_model":
    from pages import ml_model; ml_model.show()
elif page_key == "risk_seg":
    from pages import risk_seg; risk_seg.show()
elif page_key == "screener":
    from pages import screener; screener.show()
elif page_key == "batch_scoring":
    from pages import batch_scoring; batch_scoring.show()
elif page_key == "portfolio_analytics":
    from pages import portfolio_analytics; portfolio_analytics.show()
elif page_key == "stress_test":
    from pages import stress_test; stress_test.show()
elif page_key == "regulatory":
    from pages import regulatory; regulatory.show()
elif page_key == "about":
    from pages import about; about.show()
