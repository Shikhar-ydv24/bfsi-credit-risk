"""
Portfolio Analytics — Vintage analysis, cohort default curves,
EMI at Risk, provision waterfall, and recovery modelling.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.data_gen import generate_loan_portfolio

@st.cache_data
def load_data():
    return generate_loan_portfolio(2000)


def build_vintage_data():
    """Simulate monthly vintage cohort default curves."""
    np.random.seed(7)
    months_on_book = list(range(1, 37))
    cohorts = ['Jan-23', 'Apr-23', 'Jul-23', 'Oct-23', 'Jan-24', 'Apr-24']
    base_curves = {
        'Jan-23': [0.0, 0.2, 0.5, 0.9, 1.4, 1.9, 2.5, 3.0, 3.4, 3.7, 3.9, 4.1,
                   4.3, 4.5, 4.6, 4.7, 4.8, 4.9, 5.0, 5.0, 5.1, 5.1, 5.2, 5.2,
                   5.3, 5.3, 5.3, 5.4, 5.4, 5.4, 5.5, 5.5, 5.5, 5.5, 5.6, 5.6],
        'Apr-23': [0.0, 0.3, 0.6, 1.0, 1.6, 2.1, 2.8, 3.3, 3.8, 4.1, 4.3, 4.5,
                   4.7, 4.9, 5.0, 5.1, 5.2, 5.3, 5.4, 5.4, 5.5, 5.5, 5.6, 5.6,
                   5.6, 5.7, 5.7, 5.7, 5.8, 5.8, 5.8, 5.8, 5.9, 5.9, 5.9, 5.9],
        'Jul-23': [0.0, 0.2, 0.4, 0.8, 1.2, 1.7, 2.2, 2.7, 3.1, 3.4, 3.6, 3.8,
                   4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.6, None, None, None, None,
                   None, None, None, None, None, None, None, None, None, None, None, None],
        'Oct-23': [0.0, 0.3, 0.7, 1.1, 1.7, 2.3, 2.9, 3.5, 3.9, 4.2, 4.5, 4.7,
                   4.9, 5.0, 5.1, 5.2, None, None, None, None, None, None, None, None,
                   None, None, None, None, None, None, None, None, None, None, None, None],
        'Jan-24': [0.0, 0.2, 0.5, 0.9, 1.3, 1.8, 2.4, 3.0, 3.4, 3.7, 3.9, None,
                   None, None, None, None, None, None, None, None, None, None, None, None,
                   None, None, None, None, None, None, None, None, None, None, None, None],
        'Apr-24': [0.0, 0.3, 0.6, 1.0, 1.5, 1.9, 2.5, None, None, None, None, None,
                   None, None, None, None, None, None, None, None, None, None, None, None,
                   None, None, None, None, None, None, None, None, None, None, None, None],
    }
    rows = []
    for cohort, curve in base_curves.items():
        for i, val in enumerate(curve):
            if val is not None:
                noise = np.random.normal(0, 0.05)
                rows.append({'Cohort': cohort, 'Month on Book': i+1, 'Cum Default %': round(val+noise, 2)})
    return pd.DataFrame(rows)


def show():
    st.header("📈 Portfolio Analytics")
    st.markdown("Vintage curves, EMI at risk, cohort analysis, and recovery modelling.")

    df = load_data()

    tab1, tab2, tab3, tab4 = st.tabs([
        "📅 Vintage Analysis", "💸 EMI at Risk", "🔄 Recovery Model", "📊 Cohort Heatmap"
    ])

    # ── TAB 1: VINTAGE CURVES ──────────────────────────────────────────────
    with tab1:
        st.subheader("Vintage Default Curves — Cumulative Default % by Months on Book")
        st.markdown("""
        Vintage analysis tracks each **loan origination cohort** and plots how default
        rates accumulate over the life of the book. Essential for pricing, provisioning,
        and portfolio quality benchmarking.
        """)
        vintage_df = build_vintage_data()

        fig = px.line(
            vintage_df, x='Month on Book', y='Cum Default %', color='Cohort',
            markers=True,
            title="Cumulative Default Rate by Origination Cohort",
            labels={'Cum Default %': 'Cumulative Default %', 'Month on Book': 'Months on Book'},
            line_shape='spline'
        )
        fig.update_layout(height=450, hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("""
            **Key Observations:**
            - Jan-23 cohort shows the longest track record, reaching ~5.6% at 36 months
            - All cohorts follow a typical J-curve: rapid early default, flattening later
            - Apr-24 cohort still young — only 7 months of performance data
            - Recent cohorts show slightly higher early-month defaults (macro headwinds)
            """)
        with col_b:
            # Cohort summary table
            summary = vintage_df.groupby('Cohort')['Cum Default %'].agg(['max', 'count'])
            summary.columns = ['Peak Default %', 'Months Observed']
            st.dataframe(summary.style.background_gradient(cmap='RdYlGn_r', subset=['Peak Default %']),
                         use_container_width=True)

    # ── TAB 2: EMI AT RISK ─────────────────────────────────────────────────
    with tab2:
        st.subheader("EMI at Risk (EaR) — Interest Rate Sensitivity")
        st.markdown("""
        EMI at Risk measures how much borrowers' monthly obligations increase under
        rising interest rates — critical for floating-rate portfolios.
        """)

        col1, col2 = st.columns(2)
        with col1:
            rate_hike = st.slider("Repo Rate Hike Scenario (basis points)", 0, 300, 100, 25)
            float_pct = st.slider("% of Portfolio on Floating Rate", 30, 90, 65, 5)

        # Subset floating rate borrowers
        df_float = df.sample(frac=float_pct/100, random_state=42).copy()
        rate_delta = rate_hike / 10000

        monthly_rate_base = df_float['interest_rate_pct'] / (12 * 100)
        monthly_rate_new = (df_float['interest_rate_pct'] + rate_hike/100) / (12 * 100)
        n = df_float['loan_tenure_months']

        emi_base = (df_float['loan_amount_lakhs'] * monthly_rate_base *
                    (1 + monthly_rate_base)**n / ((1 + monthly_rate_base)**n - 1))
        emi_new  = (df_float['loan_amount_lakhs'] * monthly_rate_new  *
                    (1 + monthly_rate_new )**n / ((1 + monthly_rate_new )**n - 1))

        df_float['EMI_Base'] = emi_base
        df_float['EMI_New']  = emi_new
        df_float['EMI_Increase'] = emi_new - emi_base
        df_float['EMI_Increase_Pct'] = (df_float['EMI_Increase'] / df_float['EMI_Base'] * 100).round(2)
        df_float['FOIR_New'] = df_float['foir'] + (df_float['EMI_Increase'] / df_float['monthly_income_lakhs'])
        df_float['FOIR_Breach'] = df_float['FOIR_New'] > 0.55

        total_ear = df_float['EMI_Increase'].sum()
        pct_breach = df_float['FOIR_Breach'].mean() * 100

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rate Hike", f"+{rate_hike} bps")
        c2.metric("Floating Portfolio", f"{float_pct}%")
        c3.metric("Total EMI Increase/Month", f"₹{total_ear:.2f}L")
        c4.metric("Borrowers Breaching 55% FOIR", f"{pct_breach:.1f}%",
                  delta_color="inverse")

        # Distribution of EMI increase
        fig_ear = px.histogram(
            df_float, x='EMI_Increase_Pct',
            color='FOIR_Breach',
            color_discrete_map={True: '#d32f2f', False: '#388e3c'},
            nbins=40, barmode='overlay', opacity=0.75,
            labels={'EMI_Increase_Pct': 'EMI Increase (%)', 'FOIR_Breach': 'FOIR > 55%'},
            title=f"EMI Increase Distribution under +{rate_hike}bps Rate Hike"
        )
        st.plotly_chart(fig_ear, use_container_width=True)

        # By loan type
        ear_by_type = df_float.groupby('loan_type').agg(
            Avg_EMI_Increase_Pct=('EMI_Increase_Pct', 'mean'),
            Pct_FOIR_Breach=('FOIR_Breach', 'mean')
        ).reset_index()
        ear_by_type['Pct_FOIR_Breach'] = (ear_by_type['Pct_FOIR_Breach'] * 100).round(1)

        fig2 = px.bar(
            ear_by_type, x='loan_type', y='Avg_EMI_Increase_Pct',
            color='Pct_FOIR_Breach', color_continuous_scale='RdYlGn_r',
            title="Average EMI Increase % by Loan Type (color = FOIR breach %)",
            labels={'loan_type': 'Loan Type', 'Avg_EMI_Increase_Pct': 'Avg EMI Increase %'}
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── TAB 3: RECOVERY MODEL ──────────────────────────────────────────────
    with tab3:
        st.subheader("Recovery Rate Modelling & LGD Estimation")
        st.markdown("""
        Recovery rates drive **Loss Given Default (LGD)** — a key Basel IRB parameter.
        Model recovery based on collateral type, time since default, and IBC resolution stage.
        """)

        col1, col2 = st.columns(2)
        with col1:
            collateral_type = st.selectbox(
                "Collateral Type",
                ['Home / Immovable Property', 'Vehicle', 'Gold / Jewellery',
                 'Financial Securities', 'MSME Assets', 'Unsecured']
            )
            months_since_default = st.slider("Months Since NPA Classification", 1, 60, 18)
            resolution_stage = st.selectbox(
                "Resolution Stage",
                ['Pre-Legal', 'SARFAESI Notice', 'DRT Filing', 'IBC Admitted', 'Resolution Plan Approved']
            )

        base_recovery = {
            'Home / Immovable Property': 72, 'Vehicle': 55, 'Gold / Jewellery': 85,
            'Financial Securities': 80, 'MSME Assets': 40, 'Unsecured': 25
        }
        stage_factor = {
            'Pre-Legal': 0.85, 'SARFAESI Notice': 0.90, 'DRT Filing': 0.80,
            'IBC Admitted': 0.70, 'Resolution Plan Approved': 0.95
        }
        time_decay = max(1 - months_since_default * 0.005, 0.50)

        estimated_recovery = base_recovery[collateral_type] * stage_factor[resolution_stage] * time_decay
        lgd = 100 - estimated_recovery

        with col2:
            st.metric("Estimated Recovery Rate", f"{estimated_recovery:.1f}%")
            st.metric("Loss Given Default (LGD)", f"{lgd:.1f}%",
                      delta_color="inverse")
            st.markdown(f"""
            **Recovery Breakdown:**
            - Base Recovery (collateral): `{base_recovery[collateral_type]}%`
            - Stage Adjustment: `×{stage_factor[resolution_stage]}`
            - Time Decay Factor: `×{time_decay:.2f}`
            - **Final LGD: `{lgd:.1f}%`**
            """)

        # Recovery timeline
        months = list(range(1, 61))
        timelines = {}
        for col_type, base in base_recovery.items():
            timelines[col_type] = [
                base * stage_factor['IBC Admitted'] * max(1 - m*0.005, 0.50)
                for m in months
            ]

        fig3 = go.Figure()
        colors = ['#1565c0','#388e3c','#d32f2f','#f57c00','#7b1fa2','#795548']
        for i, (col_type, curve) in enumerate(timelines.items()):
            fig3.add_trace(go.Scatter(
                x=months, y=curve, name=col_type,
                line=dict(color=colors[i], width=2),
                mode='lines'
            ))
        fig3.update_layout(
            title="Recovery Rate Decay by Collateral Type (IBC Stage)",
            xaxis_title="Months Since NPA", yaxis_title="Expected Recovery %",
            height=400, hovermode='x unified'
        )
        st.plotly_chart(fig3, use_container_width=True)

        # IBC resolution stats (public data)
        st.subheader("🏛️ IBC Resolution Statistics (Based on IBBI Public Data)")
        ibc_data = pd.DataFrame({
            'Metric': ['Cases Admitted', 'Cases Closed', 'Resolution Plans Approved',
                       'Liquidation Ordered', 'Avg Resolution Time (Days)',
                       'Recovery as % of Claims', 'Recovery vs Liquidation Value'],
            'Value': ['7,000+', '5,800+', '950+', '2,400+', '650', '32%', '160%']
        })
        st.dataframe(ibc_data, use_container_width=True, hide_index=True)
        st.caption("Source: IBBI Quarterly Newsletter (approximate public data as of FY24)")

    # ── TAB 4: COHORT HEATMAP ──────────────────────────────────────────────
    with tab4:
        st.subheader("Cohort Default Heatmap")
        st.markdown("NPA rate for each origination cohort (rows) × months on book (columns).")

        vintage_df = build_vintage_data()
        pivot = vintage_df.pivot(index='Cohort', columns='Month on Book', values='Cum Default %')
        cohort_order = ['Jan-23', 'Apr-23', 'Jul-23', 'Oct-23', 'Jan-24', 'Apr-24']
        pivot = pivot.reindex(cohort_order)

        fig_hm = px.imshow(
            pivot,
            color_continuous_scale='RdYlGn_r',
            aspect='auto',
            title="Cohort Default Heatmap — Cum Default % by Month on Book",
            labels={'color': 'Cum Default %', 'x': 'Months on Book', 'y': 'Cohort'},
            text_auto='.1f'
        )
        fig_hm.update_layout(height=400)
        st.plotly_chart(fig_hm, use_container_width=True)

        st.markdown("""
        **Reading the heatmap:**
        - Darker red = higher cumulative default rate
        - Grey/white cells = data not yet available (cohort too young)
        - Diagonal pattern is expected — older cohorts have more months of data
        - Compare same month-on-book across cohorts to detect portfolio quality shifts
        """)
