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
    st.header("📊 Exploratory Data Analysis")
    st.markdown("Deep dive into the loan portfolio — distributions, correlations, and risk drivers.")

    df = load_data()

    tab1, tab2, tab3, tab4 = st.tabs([
        "📁 Dataset Overview", "📈 Distributions", "🔗 Correlations", "🎯 Target Analysis"
    ])

    with tab1:
        st.subheader("Dataset Summary")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Records", f"{len(df):,}")
            st.metric("Features", f"{len(df.columns)}")
        with col2:
            st.metric("Default Rate", f"{df['default'].mean()*100:.2f}%")
            st.metric("Avg Loan Size", f"₹{df['loan_amount_lakhs'].mean():.2f}L")
        with col3:
            st.metric("Avg CIBIL", f"{df['cibil_score'].mean():.0f}")
            st.metric("Avg Income", f"₹{df['annual_income_lakhs'].mean():.2f}L p.a.")

        st.dataframe(
            df.drop(columns=['loan_id']).describe().T.style.format("{:.2f}"),
            use_container_width=True
        )
        st.markdown("**Sample Records:**")
        st.dataframe(df.head(10), use_container_width=True)

    with tab2:
        col_feat = st.selectbox(
            "Select feature to explore",
            ['cibil_score', 'annual_income_lakhs', 'loan_amount_lakhs',
             'foir', 'interest_rate_pct', 'ltv_ratio', 'debt_to_income',
             'num_enquiries_6m', 'dpd_30_count', 'vintage_months']
        )

        col_a, col_b = st.columns(2)
        with col_a:
            fig = px.histogram(
                df, x=col_feat, color='npa_flag',
                nbins=40, barmode='overlay',
                opacity=0.75,
                color_discrete_map={'Performing': '#388e3c', 'NPA': '#d32f2f'},
                title=f"Distribution of {col_feat} by NPA Status"
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            fig2 = px.box(
                df, x='loan_type', y=col_feat, color='npa_flag',
                color_discrete_map={'Performing': '#388e3c', 'NPA': '#d32f2f'},
                title=f"{col_feat} by Loan Type"
            )
            fig2.update_xaxes(tickangle=30)
            st.plotly_chart(fig2, use_container_width=True)

        # Employment type breakdown
        emp_npa = df.groupby('employment_type')['default'].mean().reset_index()
        emp_npa.columns = ['Employment Type', 'Default Rate']
        emp_npa['Default Rate'] = (emp_npa['Default Rate'] * 100).round(2)

        fig3 = px.bar(
            emp_npa.sort_values('Default Rate'),
            x='Default Rate', y='Employment Type',
            orientation='h',
            color='Default Rate',
            color_continuous_scale='RdYlGn_r',
            title="Default Rate by Employment Type"
        )
        st.plotly_chart(fig3, use_container_width=True)

    with tab3:
        numeric_cols = ['cibil_score', 'annual_income_lakhs', 'loan_amount_lakhs',
                        'foir', 'ltv_ratio', 'debt_to_income', 'interest_rate_pct',
                        'num_enquiries_6m', 'dpd_30_count', 'dpd_60_count',
                        'dpd_90_count', 'vintage_months', 'years_employed', 'default']

        corr = df[numeric_cols].corr()

        fig_corr = px.imshow(
            corr, text_auto='.2f',
            color_continuous_scale='RdBu_r',
            aspect='auto',
            title="Feature Correlation Heatmap",
            zmin=-1, zmax=1
        )
        fig_corr.update_layout(height=550)
        st.plotly_chart(fig_corr, use_container_width=True)

        st.subheader("Top Correlates with Default")
        default_corr = corr['default'].drop('default').sort_values(key=abs, ascending=False)
        fig_dc = px.bar(
            x=default_corr.index, y=default_corr.values,
            color=default_corr.values,
            color_continuous_scale='RdBu_r',
            labels={'x': 'Feature', 'y': 'Correlation with Default'},
            title="Feature Correlation with Default (NPA)"
        )
        fig_dc.add_hline(y=0, line_dash='dot', line_color='black')
        st.plotly_chart(fig_dc, use_container_width=True)

    with tab4:
        st.subheader("Risk Driver Deep-Dive")

        # CIBIL bands
        df['cibil_band'] = pd.cut(
            df['cibil_score'],
            bins=[300, 550, 600, 650, 700, 750, 800, 900],
            labels=['300-550', '550-600', '600-650', '650-700', '700-750', '750-800', '800+']
        )
        cibil_npa = df.groupby('cibil_band', observed=True)['default'].mean().reset_index()
        cibil_npa['NPA Rate %'] = (cibil_npa['default'] * 100).round(2)

        col_x, col_y = st.columns(2)
        with col_x:
            fig5 = px.bar(
                cibil_npa, x='cibil_band', y='NPA Rate %',
                color='NPA Rate %',
                color_continuous_scale='RdYlGn_r',
                title="NPA Rate by CIBIL Score Band"
            )
            st.plotly_chart(fig5, use_container_width=True)

        with col_y:
            foir_bins = pd.cut(df['foir'], bins=[0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0],
                                labels=['<30%', '30-40%', '40-50%', '50-60%', '60-70%', '>70%'])
            foir_npa = df.groupby(foir_bins, observed=True)['default'].mean().reset_index()
            foir_npa.columns = ['FOIR Band', 'Default Rate']
            foir_npa['Default Rate'] = (foir_npa['Default Rate'] * 100).round(2)

            fig6 = px.bar(
                foir_npa, x='FOIR Band', y='Default Rate',
                color='Default Rate',
                color_continuous_scale='RdYlGn_r',
                title="NPA Rate by FOIR Band"
            )
            st.plotly_chart(fig6, use_container_width=True)

        # DPD impact
        dpd_npa = df.groupby('dpd_90_count')['default'].mean().reset_index()
        dpd_npa = dpd_npa[dpd_npa['dpd_90_count'] <= 5]
        dpd_npa['NPA Rate %'] = (dpd_npa['default'] * 100).round(1)

        fig7 = px.line(
            dpd_npa, x='dpd_90_count', y='NPA Rate %',
            markers=True, title="NPA Rate vs 90-Day Delinquency Count",
            labels={'dpd_90_count': 'DPD 90 Occurrences'}
        )
        fig7.update_traces(line_color='#d32f2f', marker_size=10)
        st.plotly_chart(fig7, use_container_width=True)
