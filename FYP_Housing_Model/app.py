import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import streamlit_shadcn_ui as ui
from streamlit_echarts import st_echarts
import plotly.express as px
from streamlit_echarts import st_echarts

from data_config import load_market_data
from optimize_data import run_mukim_optimization, run_monte_carlo_simulation, calculate_overhang_probability

# --- 1. CONFIGURATION & STATE ---
st.set_page_config(page_title="Johor Housing Simulator", layout="wide", page_icon="🏢")

st.markdown("""
    <style>
    .stApp { background-color: #f4f7f6; }
    div[data-testid="stMetricValue"] { font-size: 24px; color: #1e293b; }
    </style>
""", unsafe_allow_html=True)

st.title("🏢 Johor Housing Simulator")
st.markdown("### The Development of Mathematical Optimization Model of Housing Supply in Urban Areas")

df_loc_base, df_prod_base = load_market_data()

if 'df_res' not in st.session_state:
    st.session_state.df_res = pd.DataFrame()
    st.session_state.opt_status = "Pending"

# --- 2. SIDEBAR: DYNAMIC CONTROLS ---
with st.sidebar:
    st.header("⚙️ Policy Controls")
    budget_cap = st.number_input("State Subsidy Budget (RM)", 10_000_000, 1_000_000_000, 500_000_000, 50_000_000)
    bumi_quota = st.slider("Bumiputera Quota (%)", 40, 50, 40, 1) / 100.0
    acc_weight = st.slider("Accessibility Importance Weight", 0.0, 1.0, 0.3, 0.1, help="0 = Maximize pure yield. 1 = Heavily favor locations near transit/amenities.")
    
    with st.expander("📈 Macroeconomic Assumptions"):
        inf_mean = st.number_input("Mean Cost Inflation (%)", 0.0, 15.0, 4.0, 0.5) / 100.0
        wage_growth = st.number_input("Mean Wage Growth (%)", 0.0, 10.0, 3.0, 0.5) / 100.0
        discount_rate = st.number_input("Discount Rate (%)", 1.0, 10.0, 4.0, 0.5) / 100.0

    st.markdown("---")
    if st.button("🚀 Run Optimization", type="primary", use_container_width=True):
        with st.spinner("Calculating Mathematical Equilibrium..."):
            res_df, status = run_mukim_optimization(df_loc_base, df_prod_base, budget_cap, bumi_quota, acc_weight)
            st.session_state.df_res = res_df
            st.session_state.opt_status = status

# --- 3. MAIN DASHBOARD ARCHITECTURE ---
if not st.session_state.df_res.empty and st.session_state.opt_status == 'Optimal':
    
    # Auto-patch ghost session state
    if 'Selling_Price' not in st.session_state.df_res.columns:
        st.session_state.df_res = st.session_state.df_res.merge(df_prod_base[['Product_ID', 'Selling_Price']], on='Product_ID')

    # Data Pipeline Preparation
    df_analysis = st.session_state.df_res.merge(df_prod_base[['Product_ID', 'Target_Income']], on='Product_ID')
    
    # GUI TAB LAYOUT
    tab_exec, tab_demand, tab_risk, tab_data = st.tabs([
        "📊 Executive Summary", "💰 Demand & Overhang", "🏗️ Supply Risk (Monte Carlo)", "⚙️ System Configuration"
    ])

    # ==========================================
    # TAB 1: EXECUTIVE SUMMARY
    # ==========================================
    with tab_exec:
        m1, m2, m3, m4 = st.columns(4)
        total_spent = df_analysis["State_Spend"].sum()
        total_units = df_analysis["Units"].sum()
        bumi_yield = df_analysis["Bumi_Units"].sum()
        
        m1.metric("Total Yield", f"{total_units:,.0f} Units")
        m2.metric("State Subsidy Expended", f"RM {total_spent:,.0f}")
        m3.metric("Bumiputera Allocation", f"{(bumi_yield/total_units)*100:.1f}%")
        m4.metric("Optimizer Status", "Optimal Equilibrium")
        
        st.markdown("---")
        col_map, col_radar = st.columns([1.2, 1])

        with col_map:
            st.subheader("Spatial Allocation Map")
            map_agg = df_analysis.groupby('Mukim').agg({'Units': 'sum'}).reset_index()
            map_data = map_agg.merge(df_loc_base[['Mukim', 'Lat', 'Lon']], on='Mukim')
            m = folium.Map(location=[1.55, 103.7], zoom_start=9, tiles="CartoDB positron")
            for _, row in map_data.iterrows():
                folium.CircleMarker(
                    [row['Lat'], row['Lon']], radius=max(8, row['Units']/50),
                    popup=f"{row['Mukim']}: {row['Units']} Total Units",
                    color="#0f172a", fill=True, fill_color="#3b82f6"
                ).add_to(m)
            st_folium(m, use_container_width=True, height=450)

        with col_radar:
            st.subheader("Mukim Resource Profile")
            st.caption("Visualizing the spread of units vs capital spent per zone.")
            radar_agg = df_analysis.groupby('Mukim').agg({'Units': 'sum', 'State_Spend': 'sum'}).reset_index()
            
            # 🌟 ECHARTS RADAR CHART
            indicators = [{"name": m, "max": int(radar_agg['Units'].max() * 1.2)} for m in radar_agg['Mukim']]
            radar_options = {
                "tooltip": {},
                "radar": {"indicator": indicators, "shape": "circle"},
                "series": [{
                    "type": "radar",
                    "data": [
                        {"value": radar_agg['Units'].tolist(), "name": "Total Units Allocated", "itemStyle": {"color": "#3b82f6"}},
                    ]
                }]
            }
            st_echarts(options=radar_options, height="400px")

    # ==========================================
    # TAB 2: DEMAND & OVERHANG RISK
    # ==========================================
    with tab_demand:
        st.subheader("Stochastic Lifetime Earnings Simulation")
        
        with st.spinner("Simulating individual buyer lifetime paths..."):
            df_analysis['Overhang_Probability_%'] = df_analysis.apply(
                lambda row: calculate_overhang_probability(
                    house_price=row['Selling_Price'],
                    initial_income=row['Target_Income'] if row['Target_Income'] > 0 else 15000, 
                    outgoings=(row['Target_Income'] * 0.5) if row['Target_Income'] > 0 else 7500,
                    wage_growth=wage_growth, discount_rate=discount_rate
                ), axis=1
            )
            
        col_bar, col_table = st.columns([1, 1])
        with col_bar:
            # 🌟 ECHARTS HORIZONTAL BAR CHART
            overhang_data = df_analysis.drop_duplicates(subset=['Product_ID'])
            bar_options = {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "xAxis": {"type": "value", "name": "Overhang Prob (%)"},
                "yAxis": {"type": "category", "data": overhang_data['Product_ID'].tolist()},
                "series": [{"data": overhang_data['Overhang_Probability_%'].round(1).tolist(), "type": "bar", "itemStyle": {"color": "#ef4444"}}]
            }
            st_echarts(options=bar_options, height="350px")
            
        with col_table:
            st.dataframe(df_analysis[['Mukim', 'Product_ID', 'Selling_Price', 'Units', 'Overhang_Probability_%']], use_container_width=True, height=350)

    # ==========================================
    # TAB 3: SUPPLY RISK (MONTE CARLO)
    # ==========================================
    with tab_risk:
        st.subheader("Macroeconomic Supply-Side Stress Testing")
        st.markdown("Runs 100 simulations adjusting base construction costs by the selected normal distribution to test if the developer can remain solvent under the state budget cap.")
        
        if st.button("Run Construction Cost Simulation", use_container_width=True):
            with st.spinner("Simulating supply chain shocks..."):
                feasibility_rate, df_sim = run_monte_carlo_simulation(df_loc_base, df_prod_base, budget_cap, bumi_quota=bumi_quota, inf_mean=inf_mean)

                col_gauge, col_scatter = st.columns([1, 2])
                
                with col_gauge:
                    # 🌟 ECHARTS GAUGE
                    gauge_color = "#22c55e" if feasibility_rate > 80 else "#f59e0b" if feasibility_rate > 50 else "#ef4444"
                    gauge_options = {
                        "series": [{
                            "type": "gauge",
                            "progress": {"show": True, "itemStyle": {"color": gauge_color}},
                            "detail": {"valueAnimation": True, "formatter": "{value}%"},
                            "data": [{"value": feasibility_rate, "name": "System Resilience"}],
                            "axisLine": {"lineStyle": {"color": [[1, "#e2e8f0"]]}}
                        }]
                    }
                    st_echarts(options=gauge_options, height="350px")
                    
                    if not df_sim[df_sim["Status"] == "Optimal"].empty:
                        var_95 = df_sim[df_sim["Status"] == "Optimal"]["State_Cost"].quantile(0.95)
                        st.warning(f"**Value at Risk (95th Percentile):** Expected state subsidy peaks at **RM {var_95:,.0f}** under extreme simulated inflation.")

                with col_scatter:
                    fig_mc = px.scatter(
                        df_sim, x="Inflation", y="Total_Units_Built", color="Status",
                        title="System Solvency against Material Cost Inflation",
                        color_discrete_map={"Optimal": "#22c55e", "Infeasible": "#ef4444"}
                    )
                    st.plotly_chart(fig_mc, use_container_width=True)

    # ==========================================
    # TAB 4: DATA MANAGEMENT
    # ==========================================
    with tab_data:
        st.info("Adjust the core database tables here. Changes require re-running the optimization from the sidebar.")
        col1, col2 = st.columns(2)
        with col1:
            st.caption("Mukim Baseline Constraints")
            edited_df_loc = st.data_editor(df_loc_base, use_container_width=True)
        with col2:
            st.caption("Product Tier Economics")
            edited_df_prod = st.data_editor(df_prod_base, use_container_width=True)

else:
    st.info("👈 Please use the Sidebar to configure your policy parameters and initialize the model.")