"""
frontend/app.py

Interactive Operations Research Web Dashboard for Texas Electric Power Dispatch,
Spatial Transmission Allocation, and Multi-Objective Goal Programming.

Run via:
  streamlit run frontend/app.py
  or
  streamlit run app.py
"""

import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

# Add root directory to sys.path so backend imports succeed
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.data_loader import (
    load_tx_fleet,
    get_optimization_set,
    DEMAND_D_MWH,
    RENEWABLE_CODES
)
from backend.model1_dispatch import (
    solve_model1,
    compute_emission_frontier
)
from backend.model2_transmission import (
    solve_model2_transmission,
    TEXAS_DEMAND_CENTERS,
    DEFAULT_WHEELING_RATE_USD_PER_MWH_KM
)
from backend.model3_goal_programming import (
    solve_model3_goal_programming
)
from backend.analytics import (
    get_fleet_kpis,
    plot_installed_capacity_by_source,
    plot_unit_size_distribution,
    plot_merit_order_curve,
    plot_cost_vs_emissions,
    plot_cost_source_breakdown
)
from frontend.components import (
    render_header,
    render_kpi_card,
    render_shadow_price_box,
    plot_fuel_mix_donut
)

# Page configuration
st.set_page_config(
    page_title="Texas Power Dispatch & Transmission OR Framework",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS
css_path = os.path.join(os.path.dirname(__file__), "styles.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# Cache dataset loading
@st.cache_data(show_spinner=False)
def get_cached_data():
    df = load_tx_fleet()
    eligible = get_optimization_set(df)
    kpis = get_fleet_kpis(df)
    return df, eligible, kpis


df, eligible, kpis = get_cached_data()

# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/electrical.png", width=64)
    st.title("OR Power Suite")
    st.caption("Operations Research Framework (23MNG336)")
    
    st.markdown("---")
    st.markdown("### 👥 Group 13 Team")
    st.markdown(
        """
        - **K S Venkatram** (`CB.SC.U4AIE23236`)
        - **Sanggit Saaran K C S** (`CB.SC.U4AIE23247`)
        - **Vishal Seshadri B** (`CB.SC.U4AIE23260`)
        - **Surya HA** (`CB.SC.U4AIE23267`)
        """
    )
    st.caption("Batch: AIE-C · Course: 23MNG336")
    st.markdown("---")
    
    st.markdown("### 📁 Data Pipeline Status")
    st.success(f"✓ {kpis['total_units']:,} Texas Generators Loaded")
    st.info(f"✓ {kpis['total_mw']/1000:,.1f} GW Nameplate Capacity")
    st.info(f"✓ {len(eligible):,} Units in Optimization Set")
    
    if st.button("🔄 Clear Cache & Reload Data"):
        st.cache_data.clear()
        st.rerun()

# --------------------------------------------------------------------------
# MAIN APP
# --------------------------------------------------------------------------
render_header()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Fleet Analytics & Profiling",
    "⚡ Model 1: Economic Dispatch (LP)",
    "🌐 Model 2: Spatial Transmission",
    "🎯 Model 3: Goal Programming",
    "📑 Policy Scenarios & Exports"
])

# ==========================================================================
# TAB 1: FLEET PROFILING
# ==========================================================================
with tab1:
    st.subheader("Texas Generating Fleet Profile (2024)")
    st.markdown(
        "Descriptive statistics and merit-order supply characteristics joining **EIA-860**, **EIA-923**, and **EPA eGRID**."
    )
    
    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Generators", f"{kpis['total_units']:,}", "Operable Texas units", "neutral")
    with c2:
        render_kpi_card("Total Capacity", f"{kpis['total_mw']/1000:,.1f} GW", "178,542 MW nameplate", "positive")
    with c3:
        render_kpi_card("Renewable Share", f"{kpis['renewable_share_pct']:.1f}%", f"{kpis['renewable_mw']/1000:,.1f} GW wind/solar/hydro", "positive")
    with c4:
        render_kpi_card("Fossil Fleet", f"{kpis['fossil_share_pct']:.1f}%", f"{kpis['fossil_mw']/1000:,.1f} GW gas & coal", "neutral")
    with c5:
        render_kpi_card("Annual Retail Demand", f"{DEMAND_D_MWH/1e6:,.1f} TWh", "Texas 2024 (EIA Profile)", "neutral")
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Visualizations Row 1
    r1_col1, r1_col2 = st.columns(2)
    with r1_col1:
        fig1 = plot_installed_capacity_by_source(df)
        st.pyplot(fig1, use_container_width=True)
    with r1_col2:
        fig2 = plot_unit_size_distribution(df)
        st.pyplot(fig2, use_container_width=True)
        
    # Visualizations Row 2
    r2_col1, r2_col2 = st.columns(2)
    with r2_col1:
        fig3 = plot_merit_order_curve(eligible)
        st.pyplot(fig3, use_container_width=True)
    with r2_col2:
        fig4 = plot_cost_vs_emissions(eligible)
        st.pyplot(fig4, use_container_width=True)
        
    # Cost Fill Provenance
    st.markdown("---")
    st.subheader("Data Coverage & Fuel-Cost Imputation Provenance")
    fig5 = plot_cost_source_breakdown(df)
    st.pyplot(fig5, use_container_width=True)
    
    with st.expander("🔍 View Filterable Fleet Master Table (First 100 rows)"):
        fuel_filter = st.multiselect("Filter by Energy Source", options=sorted(df["Energy Source 1"].dropna().unique()), default=["NG", "WND", "SUN", "NUC", "SUB"])
        filtered_view = df[df["Energy Source 1"].isin(fuel_filter)]
        st.dataframe(
            filtered_view[[
                "Plant Code", "Generator ID", "Energy Source 1", "Prime Mover",
                "Nameplate Capacity (MW)", "cost_per_mwh_filled", "emission_rate_t_per_mwh",
                "capacity_factor_clipped", "cost_source", "Latitude", "Longitude"
            ]].head(100),
            use_container_width=True
        )

# ==========================================================================
# TAB 2: MODEL 1 - LP ECONOMIC DISPATCH
# ==========================================================================
with tab2:
    st.subheader("Model 1 — Emission-Constrained Economic Dispatch (LP)")
    st.markdown(
        """
        Solves least-cost generation dispatch subject to statewide demand, individual generator nameplate capacities and capacity factors,
        a renewable portfolio quota ($\rho$), and a carbon emission ceiling ($E$).
        """
    )
    
    col_ctrl, col_res = st.columns([1, 2.5])
    
    with col_ctrl:
        st.markdown("#### ⚙️ Policy Parameters")
        m1_demand = st.slider(
            "Statewide Demand (TWh / year)",
            min_value=300.0,
            max_value=600.0,
            value=float(DEMAND_D_MWH / 1e6),
            step=5.0,
            help="Annual electricity demand required by the Texas grid (in Terawatt-hours)."
        ) * 1e6
        
        m1_cap_pct = st.slider(
            "Carbon Emission Cap (E as % of Uncapped Baseline)",
            min_value=60,
            max_value=100,
            value=90,
            step=2,
            help="Ceiling on total statewide fleet CO2 emissions relative to uncapped least-cost dispatch."
        ) / 100.0
        
        m1_rho = st.slider(
            "Renewable Generation Floor (ρ)",
            min_value=0.0,
            max_value=0.50,
            value=0.20,
            step=0.05,
            help="Minimum fraction of total dispatched generation that must come from wind, solar, or hydro."
        )
        
        m1_ranging = st.checkbox("Compute Cost-Coefficient Ranging Sensitivity", value=True)
        run_m1 = st.button("🚀 Solve Model 1 Dispatch", type="primary", use_container_width=True)

    # Solve Model 1
    m1_res = solve_model1(
        df=eligible,
        demand_mwh=m1_demand,
        emission_cap_fraction=m1_cap_pct,
        rho_floor=m1_rho,
        compute_ranging=m1_ranging
    )
    
    with col_res:
        if m1_res["status"] == "Optimal":
            # KPIs
            m_c1, m_c2, m_c3, m_c4 = st.columns(4)
            with m_c1:
                render_kpi_card(
                    "Total System Cost",
                    f"${m1_res['total_cost']/1e9:.2f} B",
                    f"+${m1_res['cost_increase_usd']/1e6:,.1f} M (+{m1_res['cost_increase_pct']:.1%})",
                    "negative" if m1_res['cost_increase_usd'] > 0 else "neutral"
                )
            with m_c2:
                render_kpi_card(
                    "Fleet CO₂ Emissions",
                    f"{m1_res['total_emissions_tonnes']/1e6:.2f} Mt",
                    f"-{m1_res['emission_reduction_tonnes']/1e6:,.2f} Mt (-{m1_res['emission_reduction_pct']:.1%})",
                    "positive"
                )
            with m_c3:
                render_kpi_card(
                    "Renewable Penetration",
                    f"{m1_res['renewable_share']:.2%}",
                    f"Floor target: {m1_rho:.0%}",
                    "positive"
                )
            with m_c4:
                render_kpi_card(
                    "Implicit Carbon Price",
                    f"${m1_res['implicit_carbon_price']:.2f} / t",
                    f"Marginal cap cost (−π_E)",
                    "positive" if m1_res['implicit_carbon_price'] > 0 else "neutral"
                )
                
            # Dual variable badge
            render_shadow_price_box(
                m1_res['implicit_carbon_price'],
                m1_res['system_marginal_cost'],
                m1_res['renewable_shadow_price']
            )
            
            # Mix & Top Dispatched
            p_c1, p_c2 = st.columns([1.2, 1.8])
            with p_c1:
                donut_fig = plot_fuel_mix_donut(m1_res["fuel_mix"])
                st.pyplot(donut_fig, use_container_width=True)
            with p_c2:
                st.markdown("##### ⚡ Generation Mix by Fuel Type")
                disp_mix = m1_res["fuel_mix"].copy()
                disp_mix["dispatched_gwh"] = disp_mix["dispatched_mwh"] / 1000.0
                disp_mix["generation_share_pct"] = disp_mix["generation_share"] * 100.0
                st.dataframe(
                    disp_mix[["Energy Source 1", "dispatched_gwh", "generation_share_pct", "avg_cost_per_mwh", "emissions_tonnes"]].rename(
                        columns={
                            "Energy Source 1": "Fuel",
                            "dispatched_gwh": "Dispatched (GWh)",
                            "generation_share_pct": "Share (%)",
                            "avg_cost_per_mwh": "Avg $/MWh",
                            "emissions_tonnes": "Emissions (t CO2)"
                        }
                    ),
                    use_container_width=True
                )
                
            # Generator dispatch state
            st.markdown(
                f"**Generator Status:** 🟢 **{m1_res['binding_generators']:,}** Binding at Max Capacity | "
                f"⚪ **{m1_res['idle_generators']:,}** Idle (0 MWh) | "
                f"🔵 **{max(0, m1_res['interior_generators']):,}** Marginal / Interior Units"
            )
            
            # Ranging Table
            if m1_ranging and m1_res["ranging"]:
                st.markdown("---")
                st.subheader("🎯 Cost Coefficient Ranging (Allowable Perturbations)")
                st.caption(
                    "Allowable decrease and increase in unit generation cost ($/MWh) before optimal dispatch basis alters."
                )
                ranging_df = pd.DataFrame(m1_res["ranging"])
                st.dataframe(ranging_df, use_container_width=True)
        else:
            st.error(f"❌ Optimization Infeasible: {m1_res.get('message')}")
            if "min_feasible_emissions" in m1_res:
                st.warning(
                    f"Minimum feasible emissions achievable by this fleet is {m1_res['min_feasible_emissions']/1e6:,.2f} Mt CO₂. "
                    f"Selected cap ({m1_res.get('emission_cap', 0)/1e6:,.2f} Mt CO₂) is below physical fleet limits."
                )

# ==========================================================================
# TAB 3: MODEL 2 - SPATIAL TRANSMISSION & TRANSPORTATION PROBLEM
# ==========================================================================
with tab3:
    st.subheader("Model 2 — Power Transmission & Spatial Allocation (Transportation LP)")
    st.markdown(
        """
        Solves power wheeling and transmission delivery from 2,169 generators to major Texas demand centers
        (Houston, DFW, San Antonio, Austin, El Paso, Corpus Christi, Lubbock) based on **Great-Circle Haversine distances**.
        """
    )
    
    t_c1, t_c2 = st.columns([1, 2.5])
    with t_c1:
        st.markdown("#### ⚙️ Transmission Settings")
        tau_val = st.slider(
            "Transmission Wheeling Rate (τ in $/MWh/km)",
            min_value=0.005,
            max_value=0.050,
            value=float(DEFAULT_WHEELING_RATE_USD_PER_MWH_KM),
            step=0.002,
            format="$%.3f"
        )
        co_opt = st.radio(
            "Optimization Mode",
            options=["Co-Optimized (Generation + Transmission)", "Pure Wheeling Minimization (τ · d_ij)"],
            index=0
        )
        run_m2 = st.button("🚀 Solve Model 2 Transmission", type="primary", use_container_width=True)
        
    m2_res = solve_model2_transmission(
        df=eligible,
        total_demand_mwh=DEMAND_D_MWH,
        tau_wheeling_rate=tau_val,
        co_optimize=("Co-Optimized" in co_opt)
    )
    
    with t_c2:
        if m2_res["status"] == "Optimal":
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Total Delivered Cost", f"${m2_res['total_delivered_cost']/1e9:.2f} B", f"${m2_res['avg_delivered_cost_per_mwh']:.2f} / MWh delivered", "neutral")
            with k2:
                render_kpi_card("Generation Cost", f"${m2_res['total_generation_cost']/1e9:.2f} B", "Energy production cost", "neutral")
            with k3:
                render_kpi_card("Transmission Wheeling", f"${m2_res['total_transmission_cost']/1e6:.1f} M", f"{tau_val*1000:.1f} $/MWh per 1,000 km", "neutral")
            with k4:
                render_kpi_card("Avg Wheeling Distance", f"{m2_res['weighted_avg_distance_km']:.1f} km", "Fleet-to-demand center", "positive")
                
            st.markdown("##### 🏙️ Regional Demand Center Deliveries & Locational Marginal Prices (LMP)")
            city_df = m2_res["city_summary"].copy()
            st.dataframe(
                city_df[[
                    "Demand Center", "Zone", "Delivered Share (%)", "Avg Delivery Distance (km)",
                    "Generation Cost ($M)", "Transmission Cost ($M)", "Locational Marginal Price ($/MWh)", "Renewable Share (%)"
                ]],
                use_container_width=True
            )
            
            st.markdown("##### 🛣️ Top Dispatched Plant-to-City Transmission Corridors")
            st.dataframe(m2_res["top_corridors"].head(15), use_container_width=True)
        else:
            st.error(f"❌ Model 2 Failed: {m2_res.get('message')}")

# ==========================================================================
# TAB 4: MODEL 3 - MULTI-OBJECTIVE GOAL PROGRAMMING
# ==========================================================================
with tab4:
    st.subheader("Model 3 — Multi-Objective Goal Programming")
    st.markdown(
        """
        Reconciles conflicting economic, carbon reduction, and renewable expansion targets when strict LP constraints cause infeasibility.
        Formulates weighted normalized deviational penalties:
        $$\\min P = w_1 \\frac{d_1^+}{T_C} + w_2 \\frac{d_2^+}{T_E} + w_3 \\frac{d_3^-}{T_R}$$
        """
    )
    
    g_c1, g_c2 = st.columns([1, 2.5])
    
    with g_c1:
        st.markdown("#### 🎯 Aspiration Targets")
        g_cost_pct = st.slider("Cost Target (T_C as % of baseline)", 80, 105, 95, 1) / 100.0
        g_emiss_pct = st.slider("Emissions Target (T_E as % of baseline)", 60, 100, 85, 1) / 100.0
        g_renew_pct = st.slider("Renewable Target (T_R % of demand)", 20, 50, 35, 1) / 100.0
        
        st.markdown("#### ⚖️ Priority Weights")
        w_cost = st.slider("Weight on Cost Overrun (w₁)", 0.1, 5.0, 1.0, 0.1)
        w_emiss = st.slider("Weight on Emission Overrun (w₂)", 0.1, 5.0, 1.0, 0.1)
        w_renew = st.slider("Weight on Renewable Under-target (w₃)", 0.1, 5.0, 1.0, 0.1)
        
        run_m3 = st.button("🚀 Solve Goal Program", type="primary", use_container_width=True)
        
    m3_res = solve_model3_goal_programming(
        df=eligible,
        cost_target_pct_of_baseline=g_cost_pct,
        emissions_target_pct_of_baseline=g_emiss_pct,
        renewable_target_share=g_renew_pct,
        weight_cost=w_cost,
        weight_emissions=w_emiss,
        weight_renewable=w_renew
    )
    
    with g_c2:
        if m3_res["status"] == "Optimal":
            gk1, gk2, gk3 = st.columns(3)
            with gk1:
                render_kpi_card(
                    "Total System Cost",
                    f"${m3_res['actual_cost']/1e9:.2f} B",
                    f"Target: ${m3_res['target_cost']/1e9:.2f} B ({'✓ Met' if m3_res['cost_achieved'] else '⚠️ Over'})",
                    "positive" if m3_res['cost_achieved'] else "negative"
                )
            with gk2:
                render_kpi_card(
                    "Carbon Emissions",
                    f"{m3_res['actual_emissions']/1e6:.2f} Mt",
                    f"Target: {m3_res['target_emissions']/1e6:.2f} Mt ({'✓ Met' if m3_res['emissions_achieved'] else '⚠️ Over'})",
                    "positive" if m3_res['emissions_achieved'] else "negative"
                )
            with gk3:
                render_kpi_card(
                    "Renewable Generation",
                    f"{m3_res['actual_renewable_share']:.1%}",
                    f"Target: {g_renew_pct:.1%} ({'✓ Met' if m3_res['renewable_achieved'] else '⚠️ Under'})",
                    "positive" if m3_res['renewable_achieved'] else "negative"
                )
                
            st.markdown("##### 📋 Goal Achievement & Deviation Analysis")
            st.dataframe(m3_res["goals_summary"], use_container_width=True)
            
            st.markdown("##### ⚡ Resulting Generation Mix Under Goal Programming")
            st.dataframe(m3_res["fuel_mix"][["Energy Source 1", "dispatched_mwh", "generation_share", "avg_cost_per_mwh", "emissions_tonnes"]], use_container_width=True)
        else:
            st.error(f"❌ Model 3 Failed: {m3_res.get('message')}")

# ==========================================================================
# TAB 5: POLICY SCENARIOS & EXPORTS
# ==========================================================================
with tab5:
    st.subheader("Policy Scenario Frontier & Multi-Model Comparative Synthesis")
    
    st.markdown("#### 📈 Cost-Emission Pareto Frontier Sweep")
    with st.spinner("Computing sensitivity frontier across emission caps..."):
        frontier_df = compute_emission_frontier(df=eligible)
        
    st.dataframe(frontier_df, use_container_width=True)
    
    # Frontier Chart
    fig_f, (ax_f1, ax_f2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
    
    valid_f = frontier_df[frontier_df["Status"] == "Optimal"]
    ax_f1.plot(valid_f["Total Emissions (Mt CO2)"], valid_f["Total Cost ($ Billion)"], marker="o", color="#1E293B", linewidth=2.0)
    ax_f1.set_title("Cost-Emission Pareto Frontier", fontsize=11, fontweight="bold")
    ax_f1.set_xlabel("Emissions (Mt CO2)", fontsize=10, fontweight="bold")
    ax_f1.set_ylabel("Total Cost ($ Billion)", fontsize=10, fontweight="bold")
    ax_f1.grid(True, linestyle="--", alpha=0.5)
    
    ax_f2.plot(valid_f["Cap Fraction"] * 100, valid_f["Implicit Carbon Tax ($/t CO2)"], marker="s", color="#047857", linewidth=2.0)
    ax_f2.set_title("Implicit Carbon Tax Trajectory", fontsize=11, fontweight="bold")
    ax_f2.set_xlabel("Emission Cap (% of Baseline)", fontsize=10, fontweight="bold")
    ax_f2.set_ylabel("Shadow Carbon Tax ($/t CO2)", fontsize=10, fontweight="bold")
    ax_f2.grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    st.pyplot(fig_f, use_container_width=True)
    
    st.markdown("---")
    st.subheader("📥 Export Data Artifacts")
    
    e_c1, e_c2, e_c3 = st.columns(3)
    with e_c1:
        st.download_button(
            "📥 Download Full Fleet CSV (2,169 Units)",
            data=df.to_csv(index=False),
            file_name="texas_power_fleet_master.csv",
            mime="text/csv",
            use_container_width=True
        )
    with e_c2:
        st.download_button(
            "📥 Download Model 1 Dispatch CSV",
            data=m1_res["solution_df"].to_csv(index=False),
            file_name="model1_dispatch_solution.csv",
            mime="text/csv",
            use_container_width=True
        )
    with e_c3:
        st.download_button(
            "📥 Download Emission Frontier CSV",
            data=frontier_df.to_csv(index=False),
            file_name="emission_frontier_scenarios.csv",
            mime="text/csv",
            use_container_width=True
        )
