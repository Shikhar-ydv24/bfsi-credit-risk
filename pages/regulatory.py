import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np


def show():
    st.header("📜 Regulatory Framework & Basel III")
    st.markdown("""
    Reference guide on **RBI prudential norms**, **Basel III capital requirements**,
    and **IFRS 9 provisioning** relevant to credit risk management in Indian banking.
    """)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🏛️ Basel III Overview", "📊 Capital Requirements", "🔢 PD / LGD / EAD", "📋 RBI NPA Norms"
    ])

    with tab1:
        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.subheader("Basel III — Three Pillars")
            pillar_data = {
                'Pillar': ['Pillar 1', 'Pillar 2', 'Pillar 3'],
                'Name': ['Minimum Capital Requirements', 'Supervisory Review Process', 'Market Discipline'],
                'Description': [
                    'Defines minimum capital for credit, market, and operational risk. Includes Standardised and IRB approaches.',
                    'Requires banks to have robust internal capital assessment processes (ICAAP). Supervisors assess adequacy.',
                    'Mandates public disclosure of risk exposures, capital adequacy, and risk management practices.'
                ]
            }
            for p in pillar_data['Pillar']:
                idx = pillar_data['Pillar'].index(p)
                with st.expander(f"**{p}: {pillar_data['Name'][idx]}**"):
                    st.write(pillar_data['Description'][idx])

        with col2:
            st.subheader("Capital Adequacy Ratios (RBI)")
            ratios = pd.DataFrame({
                'Ratio': ['CET1', 'Additional Tier 1', 'Tier 1 Total', 'Tier 2', 'CRAR Total',
                           'Capital Conservation Buffer', 'Countercyclical Buffer', 'D-SIB Surcharge'],
                'Minimum %': [5.5, 1.5, 7.0, 2.0, 9.0, 2.5, '0–2.5', '0.2–0.8'],
                'RBI Required %': [5.5, 1.5, 7.0, 2.0, 11.5, 2.5, '0–2.5', 'As notified']
            })
            st.dataframe(ratios, use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("Risk-Weighted Asset (RWA) Calculation")
        st.markdown("""
        **Risk Weight = f(Asset Class, Rating, Collateral, LTV)**

        | Asset Class | Risk Weight |
        |---|---|
        | Sovereign (G-Sec) | 0% |
        | PSU Bonds | 20% |
        | Retail Residential Mortgage (LTV < 75%) | 35% |
        | Retail Residential Mortgage (LTV 75-90%) | 75% |
        | Corporate Loans (rated AA and above) | 20% |
        | Corporate Loans (BBB) | 100% |
        | Personal Loans / Credit Cards | 125–150% |
        | MSME (Retail exposure) | 75% |
        | NPA accounts | 100–150% |
        """)

        # RWA calculator
        st.subheader("🧮 Interactive RWA Calculator")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            asset_class = st.selectbox("Asset Class", [
                "Retail Residential Mortgage", "Corporate Loan", "Personal Loan",
                "MSME Retail", "Agricultural", "NPA"
            ])
        with col_b:
            exposure_amt = st.number_input("Exposure Amount (₹ Crore)", 1.0, 10000.0, 100.0, 10.0)
        with col_c:
            collateral_cover = st.slider("Collateral Cover (%)", 0, 150, 80)

        rw_map = {
            "Retail Residential Mortgage": 35,
            "Corporate Loan": 100,
            "Personal Loan": 125,
            "MSME Retail": 75,
            "Agricultural": 100,
            "NPA": 150
        }
        base_rw = rw_map[asset_class]
        adjusted_rw = max(base_rw - collateral_cover * 0.2, 10)
        rwa = exposure_amt * adjusted_rw / 100
        capital_required = rwa * 0.115  # 11.5% CRAR

        st.metric("Risk Weight Applied", f"{adjusted_rw:.0f}%")
        st.metric("Risk-Weighted Asset", f"₹{rwa:.2f} Cr")
        st.metric("Capital Required (@ 11.5% CRAR)", f"₹{capital_required:.2f} Cr")

    with tab3:
        st.subheader("Credit Risk Parameters: PD, LGD, EAD")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            **PD — Probability of Default**
            - Probability a borrower will default within 12 months
            - Estimated via scorecard / logistic / ML models
            - CIBIL, DPD history, FOIR are key drivers
            - Basel IRB requires 5-year historical data minimum
            """)
        with col2:
            st.markdown("""
            **LGD — Loss Given Default**
            - % of EAD lost if default occurs
            - Function of collateral quality, seniority, recovery rates
            - Typical Indian bank LGD ranges:
              - Secured (Home): 15–30%
              - Unsecured (Personal): 55–75%
              - Gold: 10–20%
            """)
        with col3:
            st.markdown("""
            **EAD — Exposure at Default**
            - Outstanding exposure at time of default
            - For term loans: Outstanding principal
            - For revolving credit: Principal + accrued interest + fees
            - For off-balance sheet: Notional × CCF (Credit Conversion Factor)
            """)

        st.subheader("Expected Loss Formula")
        st.latex(r"EL = PD \times LGD \times EAD")
        st.latex(r"Unexpected\ Loss = EAD \times \sqrt{PD \times (1-PD)} \times LGD")
        st.markdown("Capital requirement covers **Unexpected Loss (UL)** — EL is covered by provisions.")

        # EL calculator
        st.subheader("🧮 Expected Loss Calculator")
        col_x, col_y, col_z = st.columns(3)
        with col_x:
            pd_input = st.slider("PD (%)", 0.1, 50.0, 5.0, 0.1) / 100
        with col_y:
            lgd_input = st.slider("LGD (%)", 10.0, 80.0, 45.0, 1.0) / 100
        with col_z:
            ead_input = st.number_input("EAD (₹ Lakhs)", 1.0, 500.0, 50.0, 1.0)

        el = pd_input * lgd_input * ead_input
        ul = ead_input * np.sqrt(pd_input * (1 - pd_input)) * lgd_input
        st.metric("Expected Loss (₹ Lakhs)", f"₹{el:.3f}")
        st.metric("Unexpected Loss (₹ Lakhs)", f"₹{ul:.3f}")
        st.metric("EL / EAD", f"{pd_input*lgd_input*100:.2f}%")

    with tab4:
        st.subheader("RBI NPA Classification Norms")
        npa_norms = pd.DataFrame({
            'Classification': ['Standard Asset', 'SMA-0', 'SMA-1', 'SMA-2',
                                'Sub-Standard NPA', 'Doubtful-1', 'Doubtful-2', 'Doubtful-3', 'Loss Asset'],
            'Overdue Period': ['Current / <30 days', '<30 days (interest/principal)',
                               '31–60 days', '61–90 days', '90 days–12 months',
                               '12–24 months', '24–36 months', '>36 months', 'Identified loss'],
            'Min Provisioning %': [0.4, 0.4, 0.4, 0.4, 15, 25, 40, 100, 100],
            'Secured Provision %': [0.4, 0.4, 0.4, 0.4, 15, 25, 40, 100, 100],
            'Unsecured Provision %': [0.4, 0.4, 0.4, 0.4, 25, 40, 100, 100, 100],
        })
        st.dataframe(
            npa_norms.style.background_gradient(cmap='RdYlGn_r', subset=['Min Provisioning %']),
            use_container_width=True, hide_index=True
        )

        st.markdown("""
        **Key Notes:**
        - **IRACP Norms (2022)**: RBI tightened classification — all overdue recognized from due date
        - **PCR (Provision Coverage Ratio)**: Industry target >75%
        - **GNPA = Gross NPA**: Before provisions | **NNPA = Net NPA**: After provisions
        - **IBC 2016** introduced time-bound resolution process, improved recovery rates
        """)
