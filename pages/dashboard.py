import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils.data_gen import generate_loan_portfolio, get_rbi_npa_trend, get_sector_npa_data


@st.cache_data
def load_data():
    return generate_loan_portfolio(2000)


def show():
    st.header("📊 Executive Risk Dashboard")
    st.markdown("Real-time portfolio overview aligned with **RBI Supervisory Framework** and **Basel III** standards.")

    df = load_data()

    # KPI Row
    col1, col2, col3, col4, col5 = st.columns(5)
    total_loans = len(df)
    total_exposure = df['loan_amount_lakhs'].sum()
    npa_count = df['default'].sum()
    gnpa_pct = (npa_count / total_loans) * 100
    avg_cibil = df['cibil_score'].mean()

    with col1:
        st.metric("Total Loan Accounts", f"{total_loans:,}", "+127 this month")
    with col2:
        st.metric("Total Exposure (₹ Lakhs)", f"₹{total_exposure:,.0f}", "+2.3%")
    with col3:
        st.metric("NPA Accounts", f"{npa_count:,}", delta=f"-{12}", delta_color="normal")
    with col4:
        st.metric("Gross NPA %", f"{gnpa_pct:.2f}%",
                  delta="-0.4% MoM", delta_color="normal")
    with col5:
        st.metric("Avg. CIBIL Score", f"{avg_cibil:.0f}", "+8 pts")

    st.markdown("---")

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("Portfolio Composition by Loan Type")
        loan_summary = df.groupby('loan_type').agg(
            Count=('loan_id', 'count'),
            Exposure=('loan_amount_lakhs', 'sum'),
            NPA_Rate=('default', 'mean')
        ).reset_index()
        loan_summary['NPA_Rate'] = (loan_summary['NPA_Rate'] * 100).round(2)

        fig = px.treemap(
            loan_summary,
            path=['loan_type'],
            values='Exposure',
            color='NPA_Rate',
            color_continuous_scale='RdYlGn_r',
            title="Exposure by Loan Type (color = NPA%)",
            color_continuous_midpoint=loan_summary['NPA_Rate'].mean()
        )
        fig.update_traces(texttemplate='<b>%{label}</b><br>₹%{value:.0f}L<br>NPA: %{color:.1f}%')
        fig.update_layout(height=380, margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Internal Risk Grade Distribution")
        grade_order = ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC']
        grade_colors = {
            'AAA': '#1b5e20', 'AA': '#2e7d32', 'A': '#388e3c',
            'BBB': '#f9a825', 'BB': '#f57c00',
            'B': '#d32f2f', 'CCC': '#7b1fa2'
        }
        grade_df = df['internal_risk_grade'].value_counts().reindex(grade_order).fillna(0).reset_index()
        grade_df.columns = ['Grade', 'Count']

        fig2 = px.bar(
            grade_df, x='Grade', y='Count',
            color='Grade',
            color_discrete_map=grade_colors,
            title="Accounts by Internal Rating",
        )
        fig2.update_layout(showlegend=False, height=380, margin=dict(t=40, b=0))
        st.plotly_chart(fig2, use_container_width=True)

    # RBI Trend + Sectoral
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("🏛️ Industry GNPA Trend (RBI Data)")
        rbi_df = get_rbi_npa_trend()
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(x=rbi_df['Year'], y=rbi_df['GNPA_Pct'],
                              name='Gross NPA %', marker_color='#ef5350'))
        fig3.add_trace(go.Bar(x=rbi_df['Year'], y=rbi_df['NNPA_Pct'],
                              name='Net NPA %', marker_color='#ef9a9a'))
        fig3.add_trace(go.Scatter(x=rbi_df['Year'], y=rbi_df['PCR_Pct'],
                                  name='Provision Coverage %', yaxis='y2',
                                  line=dict(color='#1565c0', width=2.5),
                                  mode='lines+markers'))
        fig3.update_layout(
            yaxis=dict(title='NPA %'),
            yaxis2=dict(title='PCR %', overlaying='y', side='right'),
            barmode='group', height=340,
            legend=dict(orientation='h', yanchor='bottom', y=1.02),
            margin=dict(t=10, b=0)
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        st.subheader("📌 Sectoral NPA Breakdown")
        sec_df = get_sector_npa_data()
        fig4 = px.scatter(
            sec_df, x='NPA_Rate_Pct', y='Outstanding_Crore',
            size='Outstanding_Crore', color='NPA_Rate_Pct',
            text='Sector',
            color_continuous_scale='RdYlGn_r',
            title="Sector: Outstanding vs NPA Rate"
        )
        fig4.update_traces(textposition='top center')
        fig4.update_layout(height=340, margin=dict(t=10, b=0), showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

    # Geographic heatmap
    st.subheader("🗺️ State-wise NPA Concentration")
    state_npa = df.groupby('state').agg(
        NPA_Rate=('default', 'mean'),
        Count=('loan_id', 'count'),
        Exposure=('loan_amount_lakhs', 'sum')
    ).reset_index()
    state_npa['NPA_Rate'] = (state_npa['NPA_Rate'] * 100).round(2)

    fig5 = px.bar(
        state_npa.sort_values('NPA_Rate', ascending=True),
        x='NPA_Rate', y='state',
        color='NPA_Rate',
        color_continuous_scale='RdYlGn_r',
        orientation='h',
        title="NPA Rate by State (%)",
        labels={'NPA_Rate': 'NPA %', 'state': 'State'}
    )
    fig5.update_layout(height=420, margin=dict(t=30, b=0))
    st.plotly_chart(fig5, use_container_width=True)
