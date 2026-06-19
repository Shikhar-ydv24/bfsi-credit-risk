import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.data_gen import generate_loan_portfolio


@st.cache_data
def load_data():
    return generate_loan_portfolio(2000)


def show():
    st.header("📈 Portfolio Stress Testing")
    st.markdown("""
    Simulate macroeconomic stress scenarios to assess portfolio resilience —
    aligned with **RBI's annual stress testing framework** and **Basel III Pillar 2**.
    """)

    df = load_data()
    base_npa = df['default'].mean() * 100
    total_exposure = df['loan_amount_lakhs'].sum()

    st.subheader("🎛️ Scenario Configuration")

    col1, col2, col3 = st.columns(3)
    with col1:
        gdp_shock = st.slider("GDP Growth Shock (pp decline)", 0.0, 8.0, 3.0, 0.5,
                               help="Percentage point fall in GDP growth rate")
        rate_shock = st.slider("Interest Rate Shock (pp rise)", 0.0, 5.0, 2.0, 0.25)
    with col2:
        unemployment_shock = st.slider("Unemployment Rate Rise (pp)", 0.0, 6.0, 2.0, 0.5)
        inflation_shock = st.slider("Inflation Spike (pp above target)", 0.0, 8.0, 3.0, 0.5)
    with col3:
        property_price_fall = st.slider("Property Price Fall (%)", 0, 40, 15)
        scenario_name = st.selectbox("Load Preset Scenario", [
            "Custom", "Mild Recession", "COVID-19 Like", "GFC 2008 Analog", "Severe Stagflation"
        ])

    # Preset scenarios
    presets = {
        "Mild Recession":       (2.0, 1.0, 1.5, 2.0, 10),
        "COVID-19 Like":        (6.0, 0.5, 4.0, 3.0, 20),
        "GFC 2008 Analog":      (5.0, 3.0, 5.0, 4.0, 35),
        "Severe Stagflation":   (3.0, 5.0, 3.0, 8.0, 15),
    }
    if scenario_name != "Custom":
        gdp_shock, rate_shock, unemployment_shock, inflation_shock, property_price_fall = presets[scenario_name]
        st.info(f"📌 Preset loaded: **{scenario_name}** — modify sliders above to customize.")

    # Stress NPA multiplier (simplified macro model)
    stress_multiplier = (
        1.0
        + 0.08 * gdp_shock
        + 0.04 * rate_shock
        + 0.06 * unemployment_shock
        + 0.03 * inflation_shock
        + 0.02 * (property_price_fall / 5)
    )

    stressed_npa = min(base_npa * stress_multiplier, 35.0)
    incremental_npa = stressed_npa - base_npa
    additional_provisions = (incremental_npa / 100) * total_exposure * 0.4  # 40% LGD approx

    # Capital Impact (simplified)
    crar_base = 16.5  # Industry average approx
    rwa_increase = stressed_npa * 0.8
    crar_stressed = max(crar_base - rwa_increase * 0.15, 6.0)

    st.markdown("---")
    st.subheader("📊 Stress Test Results")

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Baseline GNPA %", f"{base_npa:.2f}%")
    col_b.metric("Stressed GNPA %", f"{stressed_npa:.2f}%",
                 delta=f"+{incremental_npa:.2f} pp", delta_color="inverse")
    col_c.metric("Additional Provisions Required", f"₹{additional_provisions:.1f}L",
                 delta_color="inverse")
    col_d.metric("CRAR (Stressed)", f"{crar_stressed:.1f}%",
                 delta=f"{crar_stressed - crar_base:.1f} pp", delta_color="normal")

    # Waterfall chart
    fig_wf = go.Figure(go.Waterfall(
        name="NPA Decomposition",
        orientation="v",
        measure=["absolute", "relative", "relative", "relative", "relative", "relative", "total"],
        x=["Baseline NPA", "GDP Shock", "Rate Shock", "Unemployment", "Inflation", "Property Fall", "Stressed NPA"],
        y=[
            base_npa,
            gdp_shock * 0.08 * base_npa,
            rate_shock * 0.04 * base_npa,
            unemployment_shock * 0.06 * base_npa,
            inflation_shock * 0.03 * base_npa,
            property_price_fall / 5 * 0.02 * base_npa,
            0
        ],
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        increasing={"marker": {"color": "#ef5350"}},
        decreasing={"marker": {"color": "#66bb6a"}},
        totals={"marker": {"color": "#1565c0"}}
    ))
    fig_wf.update_layout(title="NPA Impact Attribution by Stress Factor", height=400)
    st.plotly_chart(fig_wf, use_container_width=True)

    # Sensitivity heatmap
    st.subheader("🔥 Sensitivity Heatmap: GNPA vs GDP × Interest Rate Shocks")
    gdp_range = np.arange(0, 8.5, 0.5)
    rate_range = np.arange(0, 5.5, 0.5)
    z = []
    for g in gdp_range:
        row = []
        for r in rate_range:
            m = 1 + 0.08*g + 0.04*r + 0.06*unemployment_shock + 0.03*inflation_shock
            row.append(min(base_npa * m, 35))
        z.append(row)

    fig_heat = px.imshow(
        z, x=[f"{r:.1f}%" for r in rate_range],
        y=[f"{g:.1f} pp" for g in gdp_range],
        labels={'x': 'Interest Rate Shock', 'y': 'GDP Shock', 'color': 'Stressed GNPA %'},
        color_continuous_scale='RdYlGn_r',
        title="Stressed GNPA % Sensitivity (Unemployment & Inflation fixed at current)",
        aspect='auto'
    )
    fig_heat.update_layout(height=420)
    st.plotly_chart(fig_heat, use_container_width=True)

    # Sector-wise stress
    st.subheader("Sector-wise Stress Impact")
    sector_stress = pd.DataFrame({
        'Sector': ['Home Loan', 'Personal Loan', 'MSME Loan', 'Vehicle Loan',
                   'Education Loan', 'Agricultural Loan', 'Gold Loan'],
        'Beta': [0.6, 1.4, 1.3, 0.9, 1.0, 1.1, 0.5],
    })
    sector_df = df.groupby('loan_type')['default'].mean().reset_index()
    sector_df.columns = ['Sector', 'Base_NPA']
    sector_df['Base_NPA'] = sector_df['Base_NPA'] * 100
    sector_df = sector_df.merge(sector_stress, on='Sector', how='left')
    sector_df['Stressed_NPA'] = np.minimum(
        sector_df['Base_NPA'] * (1 + (stress_multiplier - 1) * sector_df['Beta']), 40
    ).round(2)

    fig_sec = go.Figure()
    fig_sec.add_trace(go.Bar(name='Baseline NPA %', x=sector_df['Sector'],
                              y=sector_df['Base_NPA'].round(2), marker_color='#90caf9'))
    fig_sec.add_trace(go.Bar(name='Stressed NPA %', x=sector_df['Sector'],
                              y=sector_df['Stressed_NPA'], marker_color='#ef5350'))
    fig_sec.update_layout(barmode='group', title='Baseline vs Stressed NPA by Sector', height=380)
    st.plotly_chart(fig_sec, use_container_width=True)

    # Capital buffer check
    st.markdown("---")
    st.subheader("🏛️ Regulatory Capital Buffer Check (Basel III)")
    buffer_data = {
        'Metric': ['CET1 Ratio', 'Tier-1 Capital Ratio', 'CRAR', 'Capital Conservation Buffer'],
        'Minimum Requirement %': [5.5, 7.0, 11.5, 2.5],
        'Estimated Stressed %': [
            max(5.5 - rwa_increase * 0.08, 2.0),
            max(7.0 - rwa_increase * 0.10, 3.0),
            crar_stressed,
            max(2.5 - rwa_increase * 0.05, 0)
        ]
    }
    buf_df = pd.DataFrame(buffer_data)
    buf_df['Breach'] = buf_df['Estimated Stressed %'] < buf_df['Minimum Requirement %']
    buf_df['Status'] = buf_df['Breach'].map({True: '🔴 BREACH', False: '✅ OK'})
    st.dataframe(buf_df.style.apply(
        lambda row: ['background: #ffcdd2' if row['Breach'] else 'background: #c8e6c9'] * len(row),
        axis=1
    ), use_container_width=True)
