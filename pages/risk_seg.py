import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from utils.data_gen import generate_loan_portfolio


@st.cache_data
def load_data():
    return generate_loan_portfolio(2000)


def show():
    st.header("⚠️ Risk Segmentation & Portfolio Heatmaps")
    st.markdown("Segment the portfolio by risk grade, delinquency stage, and concentration risk.")

    df = load_data()

    # Risk bucket assignment
    def pd_to_risk_bucket(cibil, foir, dpd90):
        if cibil >= 750 and foir < 0.4 and dpd90 == 0:
            return 'Green (Low Risk)'
        elif cibil >= 650 and foir < 0.55 and dpd90 <= 1:
            return 'Amber (Medium Risk)'
        else:
            return 'Red (High Risk)'

    df['risk_bucket'] = df.apply(
        lambda r: pd_to_risk_bucket(r['cibil_score'], r['foir'], r['dpd_90_count']), axis=1
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Portfolio Risk Bucket Split")
        bucket_counts = df['risk_bucket'].value_counts().reset_index()
        bucket_counts.columns = ['Risk Bucket', 'Count']
        color_map = {
            'Green (Low Risk)': '#388e3c',
            'Amber (Medium Risk)': '#f57c00',
            'Red (High Risk)': '#d32f2f'
        }
        fig = px.pie(
            bucket_counts, names='Risk Bucket', values='Count',
            color='Risk Bucket', color_discrete_map=color_map,
            hole=0.4, title="Risk Bucket Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("NPA Rate by Risk Grade")
        grade_npa = df.groupby('internal_risk_grade').agg(
            Count=('loan_id', 'count'),
            Default_Rate=('default', 'mean'),
            Exposure=('loan_amount_lakhs', 'sum')
        ).reset_index()
        grade_npa['Default_Rate_Pct'] = (grade_npa['Default_Rate'] * 100).round(2)
        grade_order = ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC']
        grade_npa['internal_risk_grade'] = pd.Categorical(
            grade_npa['internal_risk_grade'], categories=grade_order, ordered=True
        )
        grade_npa = grade_npa.sort_values('internal_risk_grade')

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=grade_npa['internal_risk_grade'], y=grade_npa['Default_Rate_Pct'],
            name='Default Rate %',
            marker_color=['#1b5e20','#2e7d32','#388e3c','#f9a825','#f57c00','#d32f2f','#7b1fa2']
        ))
        fig2.add_trace(go.Scatter(
            x=grade_npa['internal_risk_grade'], y=grade_npa['Exposure'],
            name='Exposure (₹L)', yaxis='y2', mode='lines+markers',
            line=dict(color='#1565c0', width=2)
        ))
        fig2.update_layout(
            yaxis=dict(title='Default Rate %'),
            yaxis2=dict(title='Exposure ₹L', overlaying='y', side='right'),
            height=350, margin=dict(t=10)
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Migration matrix concept
    st.subheader("📉 Delinquency Bucket Migration Snapshot")
    st.markdown("""
    A **migration matrix** shows how accounts move between DPD buckets month over month.
    This synthetic snapshot illustrates the concept:
    """)

    migration = pd.DataFrame({
        'From \\ To': ['Standard', 'SMA-0', 'SMA-1', 'SMA-2', 'NPA'],
        'Standard': ['88%', '7%', '2%', '1%', '0.3%'],
        'SMA-0': ['5%', '70%', '10%', '5%', '2%'],
        'SMA-1': ['3%', '12%', '60%', '15%', '5%'],
        'SMA-2': ['1%', '5%', '15%', '55%', '20%'],
        'NPA': ['0.5%', '2%', '5%', '10%', '75%'],
    })
    migration = migration.set_index('From \\ To')
    st.dataframe(migration.style.background_gradient(cmap='RdYlGn_r', axis=None),
                 use_container_width=True)

    st.markdown("""
    **SMA (Special Mention Account)**: RBI classification for early-warning accounts.
    - **SMA-0**: Overdue < 30 days | **SMA-1**: 31–60 days | **SMA-2**: 61–90 days | **NPA**: >90 days
    """)

    # Concentration risk
    st.subheader("🎯 Concentration Risk Analysis")
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        lt_exp = df.groupby('loan_type')['loan_amount_lakhs'].sum().reset_index()
        lt_exp.columns = ['Loan Type', 'Exposure']
        lt_exp['Share %'] = (lt_exp['Exposure'] / lt_exp['Exposure'].sum() * 100).round(1)
        fig3 = px.pie(lt_exp, values='Exposure', names='Loan Type',
                      title='By Loan Type', hole=0.3)
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        et_exp = df.groupby('employment_type')['loan_amount_lakhs'].sum().reset_index()
        et_exp.columns = ['Employment', 'Exposure']
        fig4 = px.pie(et_exp, values='Exposure', names='Employment',
                      title='By Employment', hole=0.3)
        st.plotly_chart(fig4, use_container_width=True)

    with col_c:
        st_exp = df.groupby('state')['loan_amount_lakhs'].sum().nlargest(8).reset_index()
        st_exp.columns = ['State', 'Exposure']
        fig5 = px.pie(st_exp, values='Exposure', names='State',
                      title='By State (Top 8)', hole=0.3)
        st.plotly_chart(fig5, use_container_width=True)

    # HHI Index
    total = df['loan_amount_lakhs'].sum()
    shares = (df.groupby('loan_type')['loan_amount_lakhs'].sum() / total * 100)
    hhi = (shares ** 2).sum()
    st.metric(
        "Herfindahl–Hirschman Index (HHI) — Loan Type Concentration",
        f"{hhi:.0f}",
        help="HHI < 1500: Low Concentration | 1500–2500: Moderate | >2500: High"
    )
